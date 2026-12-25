"""Full physical residual Jacobian for a block of Gaussian atoms and ordinary coefficients.
Displacement in units of current sigma. The fifth variable is log sigma. The
amplitude coordinate keeps the far-field amplitude a exp(k^2 sigma^2/2)
constant during a pure width change. No change to the approximation space.
"""
import numpy as np
import torch, cupy as cp
from types import SimpleNamespace as O
from utils import kernels
from optim import fields
from optim import residuals as eq
from optim.normal import lower_update

SRC = kernels.DEVICE + (kernels.CUDA / "gaussian_jacobian.cu").read_text(encoding="utf8")


def gauss(x, n, z, w, a, k, movable=True):
    shape = (5 if movable else 1, len(x), len(w))
    P = x.new_empty(shape)
    Q = torch.empty_like(P)
    D = torch.empty_like(P) if n is not None else P
    arr = [t.contiguous() for t in (x, n if n is not None else x, z, w, a)]
    size = len(x) * len(z)
    if size:
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            kernels.kernel(SRC, "jac")(
                ((size + 255) // 256,),
                (256,),
                (
                    *map(cp.asarray, arr),
                    np.float64(k),
                    *map(np.int32, [len(x), len(w), n is not None, movable]),
                    cp.asarray(P),
                    cp.asarray(D),
                    cp.asarray(Q),
                ),
            )
    return P, D if n is not None else None, Q


def allcols(s, p):
    if s.lm_all:
        return O(
            **{
                key: torch.arange(len(arr), device=arr.device)
                for key, arr in zip(
                    ("l", "r", "b", "g"), (s.src_out, s.src_in, s.sphere_sources, s.centers)
                )
            }
        )
    A = fields.active(s, p)
    return O(
        l=A.l,
        r=A.r,
        b=torch.arange(len(s.sphere_sources), device=A.l.device),
        g=torch.arange(len(s.centers), device=A.l.device),
    )


def variables(s, A):
    cm, cs, a = eq.split(s)
    v = O(
        y=torch.cat((s.src_in[A.r], s.sphere_sources[A.b])),
        l=s.src_out[A.l],
        c=torch.cat((cm[A.l], cs[A.r], s.sphere_coefficients[A.b])),
        a=a[A.g],
        z=s.centers[A.g],
        w=s.sigma[A.g],
        k=s.kappa,
        ratio=s.e_m / s.e_s,
    )

    v.radius = None
    if s.lm_all:
        # A step shorter than the distance to the forbidden region cannot cross it.
        points = torch.cat((v.l, s.src_in[A.r]))
        margin = s.query.distance_inside(points)[0].to(points) - s.sdf_min_dist
        box_margin = -s.cube.distance(s.sphere_sources[A.b])
        v.radius = torch.cat((margin, box_margin)).clamp_min(0.0)
    return v


def step(v, d, wmin):
    r, m = len(v.c), len(v.a)
    da = d[r : r + m]
    move = d[r + m : r + 5 * m].view(4, m)
    w = (v.w * move[3].exp()).clamp(wmin, 1 / v.k)
    z = v.z + v.w[:, None] * move[:3].T
    a = (v.a + da) * torch.exp(0.5 * v.k**2 * (v.w.square() - w.square()))
    l, y = v.l, v.y
    if v.radius is not None:
        # Coordinates use the available clearance as unit. Limit Euclidean motion.
        shift = d[r + 5 * m :].view(3, r).T
        shift = shift * (v.radius / (2 * shift.norm(dim=1)).clamp_min(1))[:, None]
        l = l + shift[: len(l)]
        y = y + shift[len(l) :]
    return O(y=y, l=l, c=v.c + d[:r], a=a, z=z, w=w, k=v.k, ratio=v.ratio)


def effective(v, u):
    parts = [u.c - v.c, u.a * torch.exp(0.5 * v.k**2 * (u.w.square() - v.w.square())) - v.a]
    parts.extend([((u.z - v.z) / v.w[:, None]).T.reshape(-1), torch.log(u.w / v.w)])
    if v.radius is not None:
        moved = torch.cat((u.l - v.l, u.y - v.y))
        parts.append((moved / v.radius.clamp_min(1e-25)[:, None]).T.reshape(-1))
    return torch.cat(parts)


def commit(s, A, u):
    cm, cs, a = eq.split(s)
    cm[A.l], cs[A.r], s.sphere_coefficients[A.b] = u.c.split([len(A.l), len(A.r), len(A.b)])
    a[A.g], s.centers[A.g], s.sigma[A.g] = u.a, u.z, u.w
    if s.lm_all:
        s.src_out[A.l] = u.l
        s.src_in[A.r] = u.y[: len(A.r)]
        s.sphere_sources[A.b] = u.y[len(A.r) :]


def pole_jacobian(x, n, z, k, value, amplitude):
    """d K / d center and d (normal derivative of K) / d center, axis first."""
    r = torch.cdist(x, z).clamp_min_(1e-10)
    radial = -(k + 1 / r) * value / r
    if n is not None:
        dot = (x * n).sum(1, keepdim=True) - n @ z.T
        second = (k * k * value - 3 * radial) / r.square()
    P, D = [], []
    for axis in range(3):
        dx = x[:, axis, None] - z[:, axis]
        P.append(-amplitude * radial * dx)
        if n is not None:
            D.append(-amplitude * (radial * n[:, axis, None] + second * dot * dx))
    return P, D


def pole_columns(v, x, n, data):
    m = len(v.l)
    a = v.radius * v.c
    Y, H = pole_jacobian(x, n, v.y, v.k, data[2], a[m:])
    # Molecular Laplace terms contribute only to the two interface jumps.
    empty = x.new_zeros(len(x), m)
    ext = torch.cat([torch.cat((empty, y), 1) for y in Y], 1)
    if n is None:
        return None, None, ext
    L, F = pole_jacobian(x, n, v.l, 0.0, data[0], a[:m])
    jump = torch.cat([torch.cat((l, -y), 1) for l, y in zip(L, Y)], 1)
    flux = torch.cat([torch.cat((v.ratio * f, -h), 1) for f, h in zip(F, H)], 1)
    return jump, flux, ext


def features(v, x, n, geo):
    P, D, Q = gauss(x, n, v.z, v.w, v.a, v.k, geo)
    Y, H = fields.base(x, n, v.y, v.k)
    L, F = fields.base(x, n, v.l, 0.0) if n is not None else (None, None)
    return L, F, Y, H, P, D, Q


def join(y, P):
    return torch.cat([y, *P.unbind(0)], dim=1)


def direction(v, data, slope, region):
    L, F, Y, H, P, D, Q = data
    if region == 0:
        yield 0, torch.cat([L, -Y, *(-D0 for D0 in P.unbind(0))], 1)
        yield 1, torch.cat([F * v.ratio, -H, *(-D0 for D0 in D.unbind(0))], 1)
    M = join(Y, P)
    if region == 2:
        yield 2, M
    else:
        M *= slope[:, None]
        if len(v.a):
            for part, q in zip(M[:, len(v.y) :].split(len(v.a), dim=1), Q.unbind(0)):
                part.add_(q)
        yield (4 if region == 0 else 3), M


def weights(p, sc):
    return [
        getattr(p, "potential_mass", p.mass) / sc[0],
        p.mass / sc[1],
        1 / sc[2],
        p.pde_weight / sc[3],
        p.trace_mass / sc[4],
    ]


# 8 GB 单卡。空间分块控制未知量平方项，行分块只控制临时核矩阵，所有点均参与。
GAUSSIANS_PER_BLOCK = 192
COLUMNS_PER_BLOCK = 4096


def rows(width, pairs, cap):
    return max(1, min(cap, pairs // max(1, width)))


def gram(v, p, f, sc, t):
    n = len(v.c) * (4 if v.radius is not None else 1) + 5 * len(v.a)
    H = v.a.new_zeros((n, n))
    b = v.a.new_zeros(n)
    W = weights(p, sc)
    bs = rows(n, 3_000_000, 4096)
    for region, x, y in ((0, p.x, f.v), (1, p.v, f.w), (2, p.b, None)):
        for lo in range(0, len(x), bs):
            sl = slice(lo, lo + bs)
            dat = features(v, x[sl], p.n[sl] if region == 0 else None, True)
            slope = v.k**2 * (torch.cosh(t * y[sl]) - 1) if y is not None else None
            poles = (
                pole_columns(v, x[sl], p.n[sl] if region == 0 else None, dat)
                if v.radius is not None
                else None
            )
            for j, M in direction(v, dat, slope, region):
                if poles is not None:
                    extra = poles[j] if j < 3 else poles[2] * slope[:, None]
                    M = torch.cat((M, extra), 1)
                start = 0 if j < 2 else len(v.l)
                if j != 2:
                    M.mul_(W[j][sl, None])
                else:
                    M.mul_(W[j])
                M.div_(len(x) ** 0.5)
                lower_update(H[start:, start:], M)
                b[start:].addmv_(M.T, f.r[j][sl], alpha=-1.0 / (sc[j] * len(x) ** 0.5))
                del M
            del dat
    H.tril_()
    H.add_(H.tril(-1).T)
    return H, b


def trial(v, u, p, f, t):
    # Re-evaluate the exact nonlinear residual at all points using only the
    # changing block's contribution. Rebase with the full solver after a sweep.
    r = list(f.r)
    result = O(ref=f.ref, r=r)
    k = v.k
    bs = rows(len(v.c) + len(v.a), 5_000_000, 16384)
    for region, x in enumerate([p.x, p.v, p.b]):
        accum = []
        for lo in range(0, len(x), bs):
            sl = slice(lo, lo + bs)
            y = x[sl]
            n = p.n[sl] if region == 0 else None
            L, F, Y, H, P, D, Q = features(v, y, n, False)
            if u.w is v.w:
                newP, newD, newQ = P, D, Q
            else:
                newP, newD, newQ = gauss(y, n, u.z, u.w, u.a, k, False)
            c = u.c - v.c
            m = len(v.l)
            dv = Y @ c[m:] + (newP[0] @ u.a - P[0] @ v.a)
            cols = [dv]
            if region != 2:
                cols.append(newQ[0] @ u.a - Q[0] @ v.a)
            if region == 0:
                cols.extend([L @ c[:m], v.ratio * (F @ c[:m]) - H @ c[m:] - (newD[0] @ u.a - D[0] @ v.a)])
            if v.radius is not None:
                # The amplitude-only difference above uses the old locations.
                # Add the translation at the NEW amplitude to get the exact trial field.
                Y1, H1 = fields.base(y, n, u.y, k)
                cols[0].addmv_(Y1 - Y, u.c[m:])
                if region == 0:
                    L1, F1 = fields.base(y, n, u.l, 0.0)
                    cols[2].addmv_(L1 - L, u.c[:m])
                    cols[3] += v.ratio * ((F1 - F) @ u.c[:m]) - (H1 - H) @ u.c[m:]
            accum.append(torch.stack(cols, 0))
        dif = torch.cat(accum, 1)
        if region == 2:
            r[2] = f.r[2] + dif[0]
            continue
        old = [f.v, f.w][region]
        y = old + dif[0]
        delta = dif[1] + k * k * ((torch.sinh(t * y) - torch.sinh(t * old)) / t - dif[0])
        if region == 0:
            result.v = y
            r[0] = f.r[0] + p.potential_mass * (dif[2] - dif[0])
            r[1] = f.r[1] + p.mass * dif[3]
            r[4] = f.r[4] + p.trace_mass * delta
        else:
            result.w = y
            r[3] = f.r[3] + p.pde_weight * delta
    return result


def cost(f, sc):
    return float(sum((x / y).square().mean() for x, y in zip(f.r, sc)))


def spatial(s, p, target):
    A = allcols(s, p)
    # Balanced k-d split on all Gaussian centers. Include nearby ordinary
    # coefficients in that same block. Assign each active variable once.
    from scipy.spatial import cKDTree

    pt = s.centers.cpu().numpy()
    groups = []

    def split(i):
        if len(i) <= target:
            groups.append(i)
            return
        axis = np.ptp(pt[i], axis=0).argmax()
        j = i[np.argsort(pt[i, axis], kind="stable")]
        k = len(i) // 2
        split(j[:k])
        split(j[k:])

    split(np.arange(len(pt)))
    labels = np.empty(len(pt), dtype=int)
    for i, ids in enumerate(groups):
        labels[ids] = i
    tree = cKDTree(pt)

    def assign(x):
        return torch.as_tensor(labels[tree.query(x.cpu().numpy())[1]], device=A.l.device)

    il, ir, ib = map(assign, [s.src_out[A.l], s.src_in[A.r], s.sphere_sources])
    result = []
    weights = (4, 4, 4, 5) if s.lm_all else (1, 1, 1, 5)
    for i, g in enumerate(groups):
        # 单独限制几何数不够。尤其当初始高斯很少时，一个块可吸附过多齐次列。
        # 超限时按列数再分，保持每个高斯的五个变量同属一个子块。
        parts = [A.l[il == i], A.r[ir == i], A.b[ib == i], torch.as_tensor(g, device=A.l.device)]
        splits = 1
        while (
            sum((len(q) + splits - 1) // splits * weight for q, weight in zip(parts, weights))
            > COLUMNS_PER_BLOCK
        ):
            splits += 1
        for l, r, b, z in zip(*(torch.tensor_split(q, splits) for q in parts)):
            if len(l) + len(r) + len(b) + len(z):
                result.append(O(l=l, r=r, b=b, g=z))
    return result


# 无量纲 LM 初值共用于对角阻尼及几何步的相对尺度。
INITIAL_DAMPING = 1.0e-6
MIN_DAMPING = np.finfo(np.float64).eps ** (2.0 / 3.0)
MIN_FACTOR = 0.3  # 保留原来单次减小阻尼的最大幅度
REJECT_FACTOR = 10.0


def next_damping(mu, rho):
    """只在接受后调用。rho 接近 1 时放宽步长，接近 0 时收紧。
    块雅可比按列缩放，mu=1 时对角惩罚已等于原对角元。
    """
    factor = max(MIN_FACTOR, 1 - (2 * min(rho, 1.0) - 1) ** 3)
    return min(1.0, max(MIN_DAMPING, mu * factor))


def block_lm(s, p, f, sc, sweep):
    damping = INITIAL_DAMPING
    blocks = spatial(s, p, GAUSSIANS_PER_BLOCK)
    if sweep % 2:
        blocks.reverse()
    wmin = np.median(s.mesh.edges_unique_length) / 4
    before = cur = cost(f, sc)
    accepted = 0
    dim = 0
    for i, A in enumerate(blocks):
        v = variables(s, A)
        H, b = gram(v, p, f, sc, s.load)
        dim = max(dim, len(b))
        g = len(v.c) + len(v.a)
        diag = H.diagonal().clone().clamp_min_(1.0e-25)
        old = cur
        while damping <= 1.0:
            R = H.clone()
            R.diagonal().add_(diag, alpha=damping)
            # Relative trust radius for (dz / sigma, d log sigma).
            R.diagonal()[g:] += cur / len(s.centers) * max(1.0, damping / INITIAL_DAMPING)
            L, flag = torch.linalg.cholesky_ex(R)
            del R
            if int(flag):
                del L
                damping *= REJECT_FACTOR
                continue
            d = eq._triangular_pair(L, b[:, None]).flatten()
            del L
            u = step(v, d, wmin)
            e = effective(v, u)
            pred = float(2 * torch.dot(e, b) - torch.dot(e, H @ e))
            if pred > 0 and np.isfinite(pred):
                new = trial(v, u, p, f, s.load)
                after = cost(new, sc)
                rho = (cur - after) / pred
                if np.isfinite(rho) and rho > 0:
                    commit(s, A, u)
                    f = new
                    cur = after
                    accepted += 1
                    damping = next_damping(damping, rho)
                    break
            damping *= REJECT_FACTOR
        if cur >= old:
            damping = INITIAL_DAMPING
        del H, b
        if len(blocks) > 4 and ((i + 1) % 4 == 0 or i == len(blocks) - 1):
            print(f"  LM blocks {i+1}/{len(blocks)} accepted={accepted} loss={cur:.7g}", flush=True)
    if s.lm_all:
        # The original inactive prefix changed. Never reuse its old field.
        vars(p).pop("frozen", None)
        s.check_geometry()
    fresh = fields.fields(s, p)
    np.testing.assert_allclose(cost(fresh, sc), cur, rtol=1.0e-6, atol=1.0e-10)
    return fresh, dict(
        method="all_LM" if s.lm_all else "joint_LM",
        blocks=len(blocks),
        accepted=accepted,
        max_block_dim=dim,
        smallest_row_batch=rows(dim, 3_000_000, 4096),
        gain=before - cur,
    )
