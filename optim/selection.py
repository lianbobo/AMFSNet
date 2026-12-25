"""Estimate the local Gaussian length from the predicted PB field.
Only training positions and the current approximation enter the proposal.
"""
import math
import numpy as np
from scipy.spatial import cKDTree
from optim import fields as h
import torch
from optim import residuals as eq


def dictionary(s, p, f, sc, count):
    x, n, v = map(h.as_numpy, (p.x, p.n, p.v))
    # Merge the strong residual at each surface location and at nearby volume samples.
    ev = np.abs(h.as_numpy(f.r[3])) / sc[3]
    ex = np.abs(h.as_numpy(f.r[4])) / sc[4]
    j = cKDTree(x).query(v)[1]
    np.maximum.at(ex, j, ev)
    atom = h.as_numpy(s.atom_coords)[h.as_numpy(s.atom_charges).ravel() != 0.0]
    tree = cKDTree(atom)
    mesh_h = float(np.median(s.mesh.edges_unique_length))
    # Equal candidate counts for volume-centered, surface-centered and buried sources.
    # The projection, not the candidate counts, fixes the final proportions.
    b = count // 3
    k = count - 2 * b
    ids = h.select(x, ex + 1.0e-16, k)
    X = x[ids]
    scale = tree.query(X)[0]
    u = h.as_numpy(f.v)[ids]
    un = h.as_numpy(f.vn)[ids]
    y = np.abs(s.load * u)
    # log derivative of |sinh(tu)/t - u|, using its Taylor limit near zero.
    gain = np.empty_like(y)
    small = y < 1.0e-3
    gain[small] = 3.0 + y[small] ** 2 / 10.0
    large = y[~small]
    gain[~small] = large * (np.cosh(large) - 1.0) / (np.sinh(large) - large)
    decay = np.maximum(3 * s.kappa, -gain * un * np.sign(u) / np.maximum(np.abs(u), 1.0e-12))
    # One center at a normal distance d. The Gaussian log-slope is d / sigma^2.
    deep = X - scale[:, None] * n[ids]
    broad = np.sqrt(scale / decay)
    # The other two families are nonsingular. Match the e^-1 length of the tail.
    face = np.sqrt(2.0) / decay[:b]
    iv = h.select(v, ev + 1.0e-16, b)
    length = tree.query(v[iv])[0]
    far = length / np.sqrt(3.0 * (1.0 + s.kappa * length))
    z = np.vstack([deep, X[:b], v[iv]])
    sig = np.r_[broad, face, far].clip(mesh_h / 4, 1.0 / s.kappa)
    return eq.tensor(z), eq.tensor(sig)


def rank(s, p, f, sc, count, nz):
    """Solve a new, independent dictionary problem for the current strong residual."""
    from optim.normal import lower_update

    z, w = dictionary(s, p, f, sc, count)
    H = z.new_zeros(len(z), len(z))
    b = z.new_zeros(len(z))
    # Use the Gaussian density directly. The support is orthogonalized internally.
    for x, weight, j in [(p.x, p.trace_mass, 4), (p.v, p.pde_weight, 3)]:
        norm = sc[j] * math.sqrt(len(x))
        for lo in range(0, len(x), 768):
            sl = slice(lo, lo + 768)
            d = torch.cdist(x[sl], z)
            # Peak-one RBF exp(-d_j² r²), d_j = 1/(sqrt(2)*w_j).
            d.div_(w).square_().mul_(-0.5).exp_()
            # Equilibrate the basis columns in the same coordinates as LM.
            d.div_((math.sqrt(2 * math.pi) * w) ** 3)
            d.mul_(weight[sl, None] / norm)
            lower_update(H, d)
            b.addmv_(d.T, f.r[j][sl], alpha=-1.0 / norm)
    E = sum((eq.rms(f.r[j]) / sc[j]) ** 2 for j in (3, 4))
    # Rank the entire budget. The validation gain rule decides if growth continues.
    pick, rem = pursue(H, b, E, nz)
    return (
        z[pick],
        w[pick],
        dict(candidate_pool=count, retained=len(pick), source_before=E, source_projected=rem),
    )


def pursue(H, b, energy, max_count=None):
    """Orthogonal least-squares selection on the normalized source Gram.
    Pick the largest one-column reduction after projecting out the current
    span. Stop at the interface discrepancy scale or the marginal cost floor.
    """
    n = len(b)
    norm = H.diagonal().sqrt().clamp_min(1e-15)
    H.tril_()
    H.add_(H.tril(-1).T)
    H.div_(norm[None, :]).div_(norm[:, None])
    b = b / norm
    H.diagonal().add_(math.sqrt(np.finfo(float).eps))
    p = b.clone()
    d = H.diagonal().clone()
    cols = []
    L = H.new_zeros((n, n))
    remaining = energy
    for k in range(n if max_count is None else min(n, max_count)):
        gain, j = (p.square() / d.clamp_min(1e-15)).max(dim=0)
        gain = float(gain)
        if max_count is None and k and (remaining <= 1.0 or gain <= remaining / n):
            break
        if gain <= 1e-28:
            break
        i = int(j)
        col = H[:, i].clone()
        if k:
            col.addmv_(L[:, :k], L[i, :k], alpha=-1)
        col /= d[i].sqrt()
        L[:, k] = col
        p.add_(col * (-p[i] / d[i].sqrt()))
        d.sub_(col.square())
        d[i] = float("inf")
        p[i] = 0.0
        cols.append(i)
        remaining = max(energy * 1e-15, remaining - gain)
    return cols or [0], remaining
