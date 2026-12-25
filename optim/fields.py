"""活动列、冻结的背景场和联合线性化的解析导数。"""
from types import SimpleNamespace as Obj
from math import pi
import numpy as np
import torch
from scipy.spatial import cKDTree
from utils.basis import as_numpy
from utils.cuda_field import evaluate_field
from optim import residuals as eq
from utils import kernels


def indices(s, a):
    return eq.idx(s, np.ascontiguousarray(a, dtype=int))


def select(p, w, count):
    # Max-min selection, thinning large pools in the same deterministic order.
    if len(p) > 12000:
        ids = np.argsort(-w, kind="stable")[:12000]
        return ids[eq._cover(p[ids], count, w[ids])]
    return eq._cover(p, count, w)


def box_sources(s, count):
    """Place exterior poles on a uniform grid on each face of the expanded cube."""
    n = round(np.sqrt(count / 6))
    a = (np.arange(n) + 0.5) * 2 / n - 1
    u, v = np.meshgrid(a, a)
    grid = np.stack([u.ravel(), v.ravel(), np.ones(n * n)], 1)
    unit = np.vstack([np.roll(grid * [1, 1, t], i, axis=1) for i in range(3) for t in [-1, 1]])
    return eq.tensor(s.cube.center + s.cube.half * (1 + 6 / n) * unit)


def grow(s, p, f, sc, n):
    """Joint jump residual proposes a pair of ordinary fundamental solutions.
    Only the singular poles are subject to clearance and sign constraints."""
    x, nrm = map(as_numpy, (p.x, p.n))
    score = np.hypot(as_numpy(f.r[0]) / sc[0], as_numpy(f.r[1]) / sc[1])
    ids = select(x, score + 1e-12, n * 2)
    h = s.predictor["source_distance"][0]
    depth = h * (0.68 + 0.65 * ((np.arange(len(ids)) * 0.61803398875) % 1))
    trial = x[ids] - depth[:, None] * nrm[ids]
    other = x[ids] + depth[:, None] * nrm[ids]
    keep = as_numpy(s.query.valid(eq.tensor(trial), True, s.sdf_min_dist)[0], bool)
    keep &= as_numpy(s.query.valid(eq.tensor(other), False, s.sdf_min_dist)[0], bool)
    keep &= cKDTree(as_numpy(s.src_in)).query(trial)[0] > 0.04
    keep &= cKDTree(as_numpy(s.src_out)).query(other)[0] > 0.04
    return eq.tensor(other[keep][:n]), eq.tensor(trial[keep][:n])


def base(x, n, z, k):
    r = torch.cdist(x, z).clamp_min_(1e-10)
    y = torch.exp(-k * r) / (4 * pi * r) if k else r.reciprocal() / (4 * pi)
    if n is None:
        return y, None
    return y, -y * (k + 1 / r) / r * ((x * n).sum(-1, keepdim=True) - n @ z.T)


def design(s, x, n, slope, A, stage):
    """Linearized rows of the same five residual blocks of the PB model.
    The initial projection uses only the source density."""
    k = s.kappa
    P, D, Q = kernels.features(x, s.centers, s.sigma, k, n)
    if stage == "rhs":
        return [(4 if n is not None else 3, Q)]
    # Picard freezes the ionic response. The only PDE columns are the Gaussian densities.
    if stage == "picard" and n is None and slope is not None:
        return [(3, Q)]
    if n is not None:
        L, F = base(x, n, s.src_out[A.l], 0.0)
    else:
        L = x.new_zeros(len(x), len(A.l))
    Y, H = base(x, n, s.src_in[A.r], k)
    B, E = base(x, n, s.sphere_sources, k)
    terms = [L * 0, Y, B]
    if n is not None:
        deriv = [F * s.e_m / s.e_s, -H, -E]
    terms.append(P)
    if n is not None:
        deriv.append(-D)
    V = torch.cat(terms, 1)
    if slope is None:
        return [(2, V)]
    rows = []
    if n is not None:
        U = -V
        U[:, : len(A.l)] = L
        rows.extend([(0, U), (1, torch.cat(deriv, 1))])
    if stage == "picard":
        rows.append((4, Q))
    if stage == "joint":
        V.mul_(slope[:, None])
        off = len(A.l) + len(A.r) + len(s.sphere_sources)
        V[:, off : off + len(s.centers)] += Q

        rows.append((4 if n is not None else 3, V))
    return rows


def prepare(s, p, limit):
    if hasattr(s, "columns"):
        return
    tree = cKDTree(as_numpy(p.x))

    def cols(Z, n):
        dist = tree.query(as_numpy(Z[:n]))[0]
        chosen = np.argsort(-dist)[:limit]
        use = np.sort(chosen[dist[chosen] >= s.screen_depth])
        return Obj(n=n, active=indices(s, use), fixed=indices(s, np.setdiff1d(np.arange(n), use)))

    s.columns = (cols(s.src_out, s.predictor["source_out"]), cols(s.src_in, s.predictor["source_in"]))


def active(s, p):
    prepare(s, p, s.limit)

    def current(B, n):
        return torch.cat([B.active, torch.arange(B.n, n, device=B.active.device)])

    return Obj(l=current(s.columns[0], len(s.src_out)), r=current(s.columns[1], len(s.src_in)))


def static_field(s, p):
    cm, cs, _ = eq.split(s)
    i, j = s.columns[0].fixed, s.columns[1].fixed
    u, d = evaluate_field(p.x, s.src_out[i], cm[i], p.n, 0.0)
    Z = s.src_in[j]
    b = cs[j]
    v, e = evaluate_field(p.x, Z, b, p.n, s.kappa)
    w, _ = evaluate_field(p.v, Z, b, None, s.kappa)
    a, _ = evaluate_field(p.b, Z, b, None, s.kappa)
    fixed = Obj(u=u, d=d, v=v, e=e, w=w, b=a)
    return fixed


def fields(s, p):
    A = active(s, p)
    if not hasattr(p, "frozen"):
        p.frozen = static_field(s, p)
    f = p.frozen
    cm, cs, a = eq.split(s)
    u, d = evaluate_field(p.x, s.src_out[A.l], cm[A.l], p.n, 0.0)
    u += f.u
    d += f.d
    Z = torch.cat([s.src_in[A.r], s.sphere_sources])
    c = torch.cat([cs[A.r], s.sphere_coefficients])

    def ext(x, n, background):
        v, e = evaluate_field(x, Z, c, n, s.kappa)
        v += background
        q = torch.zeros_like(v)
        if len(a):
            for lo in range(0, len(x), 768):
                sl = slice(lo, lo + 768)
                P, D, Q = kernels.features(x[sl], s.centers, s.sigma, s.kappa, None if n is None else n[sl])
                v[sl].addmv_(P, a)
                q[sl].addmv_(Q, a)
                if n is not None:
                    e[sl].addmv_(D, a)
                del P, D, Q
        return v, e, q

    v, e, q = ext(p.x, p.n, f.v)
    w, _, g = ext(p.v, None, f.w)
    b = ext(p.b, None, f.b)[0]
    mass = getattr(p, "mass", 1.0)
    pot = getattr(p, "potential_mass", mass)
    surf = getattr(p, "trace_mass", 1.0)
    vol = getattr(p, "pde_weight", 1.0)
    k2 = s.kappa**2
    t = s.load
    ia = k2 * torch.sinh(t * w) / t
    ib = k2 * torch.sinh(t * v) / t
    return Obj(
        r=[
            pot * (u + p.g - v),
            mass * (p.ratio * (d + p.dg) - e - f.e),
            b - p.gb,
            vol * (g + ia - k2 * w),
            surf * (q + ib - k2 * v),
        ],
        ref=[pot * p.g, mass * p.ratio * p.dg, p.gb, ia, surf * ib],
        v=v,
        w=w,
        vn=e + f.e,
        q_surface=q,
        q_volume=g,
    )


def apply(s, A, delta):
    # 线性化列顺序为溶质调和场、溶剂齐次场、盒外极点和高斯特解。
    cm, cs, a = eq.split(s)
    n = len(A.l)
    m = n + len(A.r)
    b = m + len(s.sphere_sources)
    cm[A.l] += delta[:n]
    cs[A.r] += delta[n:m]
    s.sphere_coefficients += delta[m:b]
    a += delta[b:]
