"""固定训练和验证点、面积求积、分区物理残差及溶剂化能。"""
from types import SimpleNamespace
from math import sqrt
import numpy as np
import torch
from utils.basis import as_tensor, as_numpy, sample_interface_points, surface_normals_at_points, exact_u_bg

FIELDS = (
    "src_out",
    "src_in",
    "centers",
    "sigma",
    "sphere_sources",
    "coefficients",
    "sphere_coefficients",
)

TRAIN_SEED, VALIDATION_SEED, CORNER_SEED = 274103, 382217, 477135


def _cover(points, count, importance):
    """Weighted farthest-point selection; a large weight gives closer local spacing."""
    distance = np.full(len(points), np.inf)
    indices = np.empty(min(count, len(points)), dtype=np.int64)
    current = int(np.argmax(importance))
    for i in range(len(indices)):
        indices[i] = current
        delta = points - points[current]
        np.minimum(distance, np.einsum("ij,ij->i", delta, delta), out=distance)
        distance[current] = -1
        current = int(np.argmax(distance * importance))
    return indices


def sample_exterior(mesh, query, count, cube, seed, near_fraction=0.7):
    """Independent near-surface + uniform-cube mixture; reject interior points."""
    rng = np.random.default_rng(seed)
    parts = []
    for near, wanted in (
        (True, int(count * near_fraction)),
        (False, count - int(count * near_fraction)),
    ):
        accepted = []
        remaining = wanted
        for attempt in range(80):
            if remaining <= 0:
                break
            n = max(256, 2 * remaining)
            if near:
                x, normal = sample_interface_points(mesh, query, n, random=True, seed=seed + attempt)
                x = x + normal * rng.uniform(0.04, min(6.0, cube.half / 3), (len(x), 1))
            else:
                x = cube.center + cube.half * rng.uniform(-1, 1, (n, 3))
            distance, inside = query.distance_inside(x)
            good = (~as_numpy(inside, bool)) & (as_numpy(distance) > 0.02)
            good &= cube.distance(x) > 0
            x = x[good][:remaining]
            accepted.append(x)
            remaining -= len(x)
        if remaining:
            raise RuntimeError("Unable to sample enough exterior points")
        parts.extend(accepted)
    return np.concatenate(parts)


def residual_metrics(r, rhs=None):
    """保留点数、原单位的 RMS 和最大绝对残差；给定非零右端时，再计算两者的离散 L2 范数之比。"""
    r = as_numpy(r)
    result = dict(count=int(r.size), rms=float(np.sqrt(np.mean(r * r))), max_abs=float(np.max(np.abs(r))))
    if rhs is not None:
        denom = float(np.linalg.norm(as_numpy(rhs)))
        result["relative_l2"] = float(np.linalg.norm(r) / denom) if denom > 0 else None
    return result


def polar_solvation_energy(solver, half_q_phi, power=13, repeats=4, seed=None):
    """On-shell symmetric 1:1 NPB free energy, ion integral in the solved cube."""
    from scipy.stats import qmc
    from utils.inputs import KB, NA

    corrections = []
    box_volume = (2 * solver.cube.half) ** 3
    prefactor = KB * solver.T * NA / 4184 * solver.e_s * solver.kappa**2 / solver.alpha
    for i in range(repeats):
        u = qmc.Sobol(
            3, scramble=True, seed=(solver.seed + 90000 if seed is None else seed) + i
        ).random_base2(power)
        points = solver.cube.center + (2 * u - 1) * solver.cube.half
        _, inside = solver.query.distance_inside(points)
        v = as_numpy(solver.predict(points[~as_numpy(inside, bool)]))
        # v*sinh(v)/2 - (cosh(v)-1); its leading term is v^4/24.
        density = 0.5 * v * np.sinh(v) - 2 * np.sinh(0.5 * v) ** 2
        corrections.append(prefactor * box_volume * density.sum() / len(points))
    return dict(
        kcal_mol=half_q_phi + float(np.mean(corrections)),
        ionic_kcal_mol=float(np.mean(corrections)),
        ionic_quadrature_se_kcal_mol=float(np.std(corrections, ddof=1) / np.sqrt(repeats)),
        box_half_width_A=solver.cube.half,
        samples_per_scramble=2**power,
        scrambles=repeats,
    )


def snap(s):
    return tuple(getattr(s, k).clone() for k in FIELDS)


def revert(s, values):
    for k, v in zip(FIELDS, values):
        setattr(s, k, v.clone())
    s.n_in = len(s.src_out)


def size(s):
    return len(s.coefficients) + len(s.sphere_coefficients)


def rms(x):
    return float(x.square().mean().sqrt().clamp_min(1e-14))


def idx(s, a):
    return torch.as_tensor(a, device=s.coefficients.device, dtype=torch.long)


def tensor(x):
    return as_tensor(np.ascontiguousarray(x))


def split(s):
    cm, cs, a = torch.split(s.coefficients, [s.n_in, len(s.src_in), len(s.centers)])
    return cm, cs, a


def append(s, so, si, z, b, sp):
    """Grow the dictionary at zero amplitude, so insertion itself cannot change the field."""
    cm, cs, a = torch.split(s.coefficients, [s.n_in, len(s.src_in), len(s.centers)])

    def cat(x, y):
        return torch.cat((x, y))

    def pad(x, n):
        return cat(x, x.new_zeros(n))

    s.src_out = cat(s.src_out, so)
    s.src_in = cat(s.src_in, si)
    s.centers = cat(s.centers, z)
    s.sigma = cat(s.sigma, b)
    s.sphere_sources = cat(s.sphere_sources, sp)
    s.sphere_coefficients = pad(s.sphere_coefficients, len(sp))
    s.coefficients = torch.cat([pad(cm, len(so)), pad(cs, len(si)), pad(a, len(z))])
    s.n_in = len(s.src_out)


def points(s, seed, train):
    """Use different streams for training, selection and held-out tests; never fit on OFF vertices."""
    rng = np.random.default_rng(seed)
    V = len(s.mesh.vertices)
    num = min(16000, max(4900, V // 2)) if train else 6500
    x, n = sample_interface_points(s.mesh, s.query, num, random=True, seed=seed)
    # Barycentric quadrature in open faces, including the neighborhoods of corners.
    if train:
        f = np.asarray(s.mesh.faces)
        ids = np.arange(len(f))
        rng.shuffle(ids)
        _, first = np.unique(f[ids].ravel(), return_index=True)
        face = ids[first // 3]
        t = rng.uniform(0.12, 0.68, (V, 1))
        extra = (1 - t) * s.mesh.vertices + t * s.mesh.triangles_center[face]
        # 此处的面点只用于向外偏移生成近场体点。界面方程单独使用 moments 的面积求积。
        # 保持随机数的抽取顺序，便于复核此前相同种子下的结果。
        face = np.arange(len(f))
        weights = rng.uniform(0.43, 1.57, (len(f), 3))
        weights /= weights.sum(1)[:, None]
        mid = np.einsum("ij,ijk->ik", weights, s.mesh.triangles)
        mid_norm = surface_normals_at_points(s.mesh, mid, face)
        keep = max(0, 6500 - len(f))
        x = np.vstack([x[:keep], mid])
        n = np.vstack([n[:keep], mid_norm])
        extra = extra * 0.64 + np.asarray(s.mesh.vertices) * 0.36
        norm = surface_normals_at_points(s.mesh, extra, ids[first // 3])
        x = np.vstack([x, extra])
        n = np.vstack([n, norm])
    vol = sample_exterior(
        s.mesh,
        s.query,
        min(50000, max(20000, 2 * V)) if train else 14000,
        s.cube,
        seed + 1,
    )
    if train:
        near = x + n * rng.uniform(0.035, 0.48, (len(x), 1))
        if len(near) > 36000:
            near = near[rng.choice(len(near), 36000, replace=False)]
        distance, inside = s.query.distance_inside(tensor(near))
        use = (~as_numpy(inside, bool)) & (as_numpy(distance) > 0.02)
        vol = np.vstack([vol, near[use]])
    box = s.cube.sites(9800 if train else 3000, phase=(seed + 2) / 1000)
    v, b = tensor(vol), tensor(box)
    gb = exact_u_bg(b, s.atom_coords, s.boundary_charges, s.alpha, s.kappa, s.e_s)
    p = SimpleNamespace(b=b, v=v, gb=gb, ratio=s.e_m / s.e_s)
    if train:
        return moments(s, p)
    p.x, p.n = tensor(x), tensor(n)
    p.g, p.dg = s._G(p.x, p.n)
    return p


def moments(s, p):
    m = s.mesh
    F, V = len(m.faces), len(m.vertices)
    h = float(np.median(m.edges_unique_length))
    t = min(s.kappa * h, 1 / 3)
    alpha = 1 / (4 * (1 - t) ** 2)
    # Exact on a triangle for quadratics: centroid and a contracted copy of
    # its vertices. With each vertex visited once, sample the incident
    # triangle in proportion to area, an unbiased average of that rule.
    face = np.asarray(m.vertex_faces)
    area = np.asarray(m.area_faces)
    star = np.where(face >= 0, area[face], 0.0)
    total = star.sum(1)
    if not np.all(total > 0):
        raise ValueError("Each OFF vertex must touch a positive-area triangle")
    rng = np.random.default_rng(CORNER_SEED)
    target = rng.random(V) * total
    chosen = face[np.arange(V), (np.cumsum(star, axis=1) > target[:, None]).argmax(1)]
    if np.any(chosen < 0):
        raise ValueError("Invalid incident triangle")
    cent = np.asarray(m.triangles_center)
    near = m.vertices + t * (cent[chosen] - m.vertices)
    xyz = np.vstack((cent, near))
    w = np.r_[(1 - alpha) * area, alpha * total / 3] / area.sum()
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-12)
    if np.min(w) <= 0:
        raise ValueError("Non-positive interface quadrature weight")
    p.x = tensor(xyz)
    p.n = tensor(surface_normals_at_points(m, xyz, np.r_[np.arange(F), chosen]))
    p.g, p.dg = s._G(p.x, p.n)
    p.mass = tensor(np.sqrt(len(w) * w))
    p.trace_mass = p.mass
    p.area_fraction = alpha
    p.face = F
    return p


def groups(s, p):
    """训练和验证按同一界面距离分组。"""
    d = s.query.distance_inside(p.v)[0].to(s.coefficients.device) * s.kappa
    return [d <= 1 / 8, (d > 1 / 8) & (d <= 1 / 2), d > 1 / 2]


def scale_problem(s, p, f):
    """Normalize once at the warm start. The same residual functional is used for selection."""
    h = float(np.median(s.mesh.edges_unique_length))
    ratio = s.e_s / s.e_m
    a = np.sqrt(ratio)
    u, d, b, vol, trace = map(rms, f.ref)
    e0 = np.hypot(rms(f.r[0]) / u, rms(f.r[1]) / d) / sqrt(2)

    # e0 rescales the growth indicators, not the minimizer for fixed support.
    def denom(y):
        return np.hypot(a * y, s.kappa**2)

    sc = e0 * np.array([u, d, b / np.sqrt(ratio), denom(vol), denom(trace)])
    weights = torch.empty_like(f.w)
    data = []
    for z in groups(s, p):
        count = int(z.sum())
        if not count:
            raise ValueError("Empty solvent stratum in training set")
        den = e0 * denom(rms(f.ref[3][z]))
        mult = sqrt(len(z) / count) * sc[3] / den
        weights[z] = mult
        data.append(dict(count=count, denom=den, multiplier=mult))
    p.pde_weight = weights
    f.r[3] *= weights
    # 体残差占 3/4，界面迹占 1/4。
    # 训练与雅可比使用 sc，验证按 zone["denom"] 计算，二者必须同步。
    sc[3:] *= sqrt(4)
    for zone in data:
        zone["denom"] *= sqrt(4)
    return (
        sc,
        data,
        dict(
            h=h,
            ratio=ratio,
            a=a,
            e0=e0,
            corner_fraction=min(h * s.kappa, 1 / 3),
            area_fraction=p.area_fraction,
            volume_normalization="stratified",
        ),
    )


def measure(f, sc):
    ratios = [rms(r) / rms(y) for r, y in zip(f.r, f.ref)]
    return dict(
        zip(("Iu", "Id", "D2", "R2", "surface_R2"), ratios),
        loss=sum((rms(r) / z) ** 2 for r, z in zip(f.r, sc)),
    )


def val_score(v, vc, masks, zones):
    """独立验证集使用未加权的随机面点，体积分区沿用训练时冻结的分母。"""
    r = measure(v, vc)
    zvals = [rms(v.r[3][z]) for z in masks]
    r.update(R2_rms=rms(v.r[3]), zonal_rms=zvals, trace_rms=rms(v.r[4]))
    r["loss"] = sum((rms(v.r[j]) / vc[j]) ** 2 for j in (0, 1, 2, 4)) + sum(
        (m / den["denom"]) ** 2 for m, den in zip(zvals, zones)
    )
    return r


def _triangular_pair(C, rhs):
    """复用下三角因子，避免 cholesky_solve 可能产生的大型因子副本。"""
    y = torch.linalg.solve_triangular(C, rhs, upper=False)
    return torch.linalg.solve_triangular(C.T, y, upper=True)


def _densify(s, p):
    """仅加密小网格的训练点，原验证集不动。两套求积权重的和分别为一。"""
    from utils.basis import _gauss_surface_points

    m = s.mesh
    F = len(m.faces)
    # 只取积分公式的逐面节点，忽略辅助函数附带的近角点。
    # 近角点沿用 moments 原先选定的邻面，避免重复计权或使用 OFF 顶点。
    x, _, _, weights = _gauss_surface_points(m, TRAIN_SEED)
    ids = np.tile(np.arange(F), len(weights))
    x = x[: len(ids)]
    n = surface_normals_at_points(m, x, ids)
    # 原规则采用近角邻面抽样，二次精度在期望意义下成立。混合后权重和仍为一。
    x = np.vstack([x, as_numpy(p.x)])
    n = np.vstack([n, as_numpy(p.n)])
    gauss = np.outer(weights, m.area_faces / m.area).ravel()
    initial = as_numpy(p.mass) ** 2
    initial /= initial.sum()
    share = 0.5
    potential = np.r_[share * gauss, (1 - share) * initial]
    p.x, p.n = tensor(x), tensor(n)
    p.g, p.dg = s._G(p.x, p.n)
    # 通量方程用每片六点和角邻域，势跳跃方程保留面积矩。
    flux = np.r_[gauss * (1 - 1 / 3), np.zeros(F), initial[F:] / initial[F:].sum() * (1 / 3)]
    p.mass = p.trace_mass = tensor(np.sqrt(len(flux) * flux))
    p.potential_mass = tensor(np.sqrt(len(potential) * potential))
    p.area_fraction, p.refined = 1 / 3, True
    rng = np.random.default_rng(TRAIN_SEED + 729)
    h = float(np.median(m.edges_unique_length))
    v = tensor(x + (0.02 + rng.uniform(size=(len(x), 1)) * h) * n)
    dist, inside = s.query.distance_inside(v)
    keep = (~inside) & (dist > 0.015) & (as_tensor(s.cube.distance(as_numpy(v)), device=dist.device) > 0)
    p.v = torch.cat([p.v, v[keep]])


def independent_corners(s):
    m = s.mesh
    # Separate seed and open barycentric coordinates. No vertex is used in fitting.
    rng = np.random.default_rng(VALIDATION_SEED + 937)
    stars = m.vertex_faces
    a = np.where(stars >= 0, np.asarray(m.area_faces)[stars], 0.0)
    j = (a.cumsum(1) > rng.random((len(a), 1)) * a.sum(1, keepdims=True)).argmax(1)
    tri = stars[np.arange(len(j)), j]
    t = min(s.kappa * np.median(m.edges_unique_length), 1 / 3)
    x = m.vertices + rng.uniform(t / 4, 3 * t / 4, (len(a), 1)) * (m.triangles_center[tri] - m.vertices)
    n = surface_normals_at_points(m, x, tri)
    return tensor(x), tensor(n)


def rebalance(p, count):
    def mass(w):
        f, c = w[:-count], w[-count:]
        return torch.cat([f / f.norm(), c / c.norm()]) * sqrt(len(w) / 2)

    p.potential_mass = getattr(p, "potential_mass", p.mass)
    p.mass = mass(p.mass)
