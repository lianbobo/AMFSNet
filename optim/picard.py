"""Fixed-support Picard iteration for the Gaussian NPB initialization.

At each continuation level solve the *linear* weighted boundary/interface
and density problem with the ionic source frozen at the preceding field.
Only the accepted trial is committed. A level owns exactly one Cholesky
factor. The enrichment phase is handled by the original joint LM code.
"""
import math
import time
from types import SimpleNamespace
import torch

from optim import fields
from optim import joint
from utils import kernels
from optim import normal
from optim import residuals as eq

# Shared limits for all molecules and continuation levels.
RIDGE = 2e-7
MAX_STEPS = 15
MAX_TRIALS = 18
RTOL = 1e-7
BATCH = 448


def ionic(s, y):
    return s.kappa**2 * (torch.sinh(s.load * y) / s.load - y)


def trial(s, p, f, end, alpha):
    """The field and density are affine in coefficients. Recompute sinh exactly."""
    y = torch.lerp(f.v, end.v, alpha)
    w = torch.lerp(f.w, end.w, alpha)
    q = torch.lerp(f.q_surface, end.q_surface, alpha)
    g = torch.lerp(f.q_volume, end.q_volume, alpha)
    r = [torch.lerp(f.r[j], end.r[j], alpha) for j in range(3)]
    r.append(p.pde_weight * (g + ionic(s, w)))
    r.append(p.trace_mass * (q + ionic(s, y)))
    return SimpleNamespace(v=y, w=w, q_surface=q, q_volume=g, r=r)


def ionic_rhs(s, p, f, updated, sc):
    """Only Gaussian columns see the change of the nonlinear right hand side.

    Multiply by Q^T in bounded batches, using the same row weights twice
    (once for each side of the normal equation). No dense site cache.
    """
    rhs = torch.zeros_like(s.sigma)
    for j, x, new, old, weight in [
        (3, p.v, updated.w, f.w, p.pde_weight),
        (4, p.x, updated.v, f.v, p.trace_mass),
    ]:
        dr = (ionic(s, new) - ionic(s, old)) * weight.square() / (len(x) * sc[j] ** 2)
        for lo in range(0, len(x), BATCH):
            sl = slice(lo, lo + BATCH)
            q = kernels.values(x[sl], s.centers, s.sigma, s.kappa)[1]
            rhs.addmv_(q.T, dr[sl])
    return rhs


def solve(s, p, f, sc, stage):
    """Within a level both the centers and the residual scales stay fixed."""
    begin = time.perf_counter()
    A = fields.active(s, p)
    dev = s.coefficients.device
    H, g, _ = normal.assemble(s, p, f, A, sc, "picard", dev, BATCH)
    norm = H.diagonal().sqrt().clamp_min_(1e-15)
    H.div_(norm[:, None]).div_(norm[None, :])
    H.diagonal().add_(RIDGE)
    g.div_(norm)
    C = torch.linalg.cholesky(H)
    del H
    current = initial = joint.cost(f, sc)
    accepted = 0
    stop = "iteration_limit"
    for j in range(1, MAX_STEPS + 1):
        step = eq._triangular_pair(C, g[:, None]).flatten()
        if not torch.isfinite(step).all():
            raise ArithmeticError("Nonfinite Picard step")
        delta = step / norm
        saved = eq.snap(s)
        fields.apply(s, A, delta)
        end = fields.fields(s, p)
        eq.revert(s, saved)
        for b in range(MAX_TRIALS):
            alpha = 2.0 ** (-b)
            proposed = trial(s, p, f, end, alpha)
            after = joint.cost(proposed, sc)
            if math.isfinite(after) and after < current:
                break
        else:
            alpha, after, stop = 0.0, current, "no_descent"
        if alpha == 0.0:
            break
        accepted += 1
        fields.apply(s, A, delta * alpha)
        # g is -J^T r in column-normalized coordinates. The affine part of
        # the residual update equals alpha*(g - RIDGE*step) in these units.
        small = current - after <= RTOL * max(current, 1.0e-12)
        if j < MAX_STEPS and not small:
            g.mul_(1.0 - alpha).add_(step, alpha=alpha * RIDGE)
            rhs = ionic_rhs(s, p, f, proposed, sc)
            g[-len(rhs) :].sub_(rhs / norm[-len(rhs) :])
        f, current = proposed, after
        if small:
            stop = "small_objective_change"
            break
    fresh = fields.fields(s, p)
    check = joint.cost(fresh, sc)
    if not math.isclose(current, check, rel_tol=1.0e-6, abs_tol=1.0e-10):
        raise ArithmeticError(f"Picard residual check: {current} vs {check}")
    print(
        f"  Picard {stage} t={s.load:.6f} accepted={accepted}/{j} "
        f"loss={initial:.6g} -> {check:.6g} ({stop})",
        flush=True,
    )
    return (
        fresh,
        dict(
            method="frozen_source_picard",
            picard_steps=j,
            picard_accepted=accepted,
            picard_stop=stop,
            picard_seconds=time.perf_counter() - begin,
            picard_before=initial,
            gain=initial - check,
        ),
    )
