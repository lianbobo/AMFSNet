"""统一的参考势恢复、溶剂节点和盒面节点抽样及全网格流式访问。"""
import numpy as np
from scipy.spatial.distance import cdist
from Eval.grid import HALF, atomic_npz

SOLVENT = 100_000
FACE = 10_000
SURFACE_RULE = "solvent_quadratic_mls_v1"


def coulomb(c, xyz):
    """分子内解析奇异项，仅在界面计算，绝不在电荷位置直接求值。"""
    a = c.atoms[c.atoms[:, 3] != 0]
    alpha = 1.60217663e-19**2 / (8.8541878128e-12 * 1e-10 * 1.380649e-23 * c.domain["T"])
    values = np.concatenate(
        [(1.0 / cdist(xyz[i : i + 256], a[:, :3])) @ a[:, 3] for i in range(0, len(xyz), 256)]
    )
    return values * (alpha / (4 * np.pi * c.domain["epsilon_1"]))


def recover(c, xyz, *, atom=False):
    """局部坐标用 h 无量纲化。只拟合同侧样本，用截断 SVD 检查秩和截距噪声放大。
    界面从溶剂侧拟合总势，电荷处从溶质侧拟合同节点先相减的正则场。
    """
    xyz = np.asarray(xyz, dtype=float)
    pending = np.arange(len(xyz))
    result = np.full(len(xyz), np.nan)
    scheme = np.zeros(len(xyz), dtype=np.int8)
    for tag, (r, quadratic) in enumerate(((2.8, True), (3.8, True), (5.0, True), (5.0, False)), 1):
        if not len(pending):
            break
        a = int(np.ceil(r))
        offsets = np.indices((2 * a + 1,) * 3).reshape(3, -1).T - a
        offsets = offsets[np.linalg.norm(offsets, axis=1) <= r + 0.87]
        for start in range(0, len(pending), 128):
            ids = pending[start : start + 128]
            q = (xyz[ids] + HALF) / c.h
            node = np.rint(q).astype(int)[:, None, :] + offsets[None]
            d = node - q[:, None, :]
            d2 = np.sum(d * d, axis=2)
            ok = (d2 <= r * r) & (node.min(axis=2) >= 0) & (node.max(axis=2) < c.n)
            np.clip(node, 0, c.n - 1, out=node)
            ijk = tuple(np.moveaxis(node, 2, 0))
            ok &= c.inside[ijk] == atom
            # 仅保留最近的一组可用节点，避免为远侧无效行计算大矩阵。
            n = min(96, ok.shape[1])
            sel = np.argpartition(np.where(ok, d2, np.inf), n - 1, axis=1)[:, :n]
            ii = np.arange(len(ids))[:, None]
            use = ok[ii, sel]
            x, y, z = np.moveaxis(d[ii, sel], 2, 0)
            basis = [np.ones_like(x), x, y, z]
            if quadratic:
                basis += [x * x, y * y, z * z, x * y, x * z, y * z]
            w = np.exp(-d2[ii, sel] / (0.7 * r) ** 2) * use
            A = np.stack(basis, axis=2) * w[:, :, None]
            U, s, Vh = np.linalg.svd(A, full_matrices=False)
            inverse = Vh[:, :, 0] / np.maximum(s, 1e-14)
            coeff = w * np.einsum("bnk,bk->bn", U, inverse)
            stable = (
                (use.sum(axis=1) >= len(basis) + 2)
                & (s[:, -1] > s[:, 0] * 1e-6)
                & (np.linalg.norm(coeff, axis=1) < 3.0)
            )
            sub = tuple(np.moveaxis(node[ii, sel], 2, 0))
            values = c.wet[sub]
            if atom:
                values = values - c.vacuum[sub]
            result[ids[stable]] = np.sum(coeff * values, axis=1)[stable]
            scheme[ids[stable]] = tag
        pending = pending[scheme[pending] == 0]
    if len(pending):
        raise ValueError(f"{len(pending)} unstable same-side fits, refine APBS grid")
    return result, scheme


def features(c, ref_id):
    path = c.path / "sites.npz"
    v = c.mesh.vertices.view(np.ndarray)
    g = coulomb(c, v)
    total, tag = recover(c, v)
    atom, atag = recover(c, c.atoms[:, :3], atom=True)
    if not all(np.isfinite(x).all() for x in (g, total, atom)):
        raise ValueError("Nonfinite reference")
    atomic_npz(
        path,
        ref_id=ref_id,
        rule=SURFACE_RULE,
        xyz=v,
        G=g,
        total=total,
        reaction=total - g,
        atom_xyz=c.atoms[:, :3],
        charge_reaction=atom,
        interface_fit=tag,
        atom_fit=atag,
    )
    return dict(
        rule=SURFACE_RULE,
        interface_scheme_counts=np.bincount(tag, minlength=5)[1:].tolist(),
        atom_scheme_counts=np.bincount(atag, minlength=5)[1:].tolist(),
    )


def sample(c, ref_id):
    """拒绝抽样从开盒内的已知节点无放回抽取。去掉棱边和角点使六个面彼此不交。"""
    rng = np.random.default_rng(c.seed)
    n = c.n - 2
    if n**2 < FACE or n**3 - np.count_nonzero(c.inside[1:-1, 1:-1, 1:-1]) < SOLVENT:
        raise ValueError("Grid too coarse for 100000 solvent / 10000 per face. Choose full or refine.")
    chunks = []
    for axis in range(3):
        for edge in (0, c.n - 1):
            ids = rng.choice(n * n, FACE, replace=False)
            x = np.stack((1 + ids // n, 1 + ids % n), axis=1)
            chunks.append(np.insert(x, axis, edge, axis=1))
    boundary = np.vstack(chunks).astype(np.int32)
    # 从所有内部索引中等概率抽取一个随机排列的前缀。过滤后保留前 10 万个溶剂点。
    size = min(n**3, 2 * SOLVENT)
    while True:
        flat = rng.choice(n**3, size, replace=False)
        indices = np.stack(np.unravel_index(flat, (n,) * 3), axis=1) + 1
        solvent = indices[~c.inside[tuple(indices.T)]][:SOLVENT]
        if len(solvent) == SOLVENT:
            break
        size = min(n**3, 2 * size)
    data = dict(ref_id=ref_id, seed=c.seed)
    for kind, idx in (("solvent", solvent.astype(np.int32)), ("boundary", boundary)):
        data[kind + "_ijk"] = idx
        data[kind + "_xyz"] = c.xyz(idx)
        data[kind + "_total"] = c.wet[tuple(idx.T)]
    atomic_npz(c.samples, **data)


def check_sample(c, ref_id):
    with np.load(c.samples, allow_pickle=False) as z:
        if str(z["ref_id"]) != ref_id or int(z["seed"]) != c.seed:
            raise ValueError("Wrong sample source")
        for key, count in (("solvent", SOLVENT), ("boundary", 6 * FACE)):
            x = z[key + "_ijk"]
            if x.shape != (count, 3) or x.min() < 0 or x.max() >= c.n or len(np.unique(x, axis=0)) != count:
                raise ValueError(f"Invalid {key} index array")
            faces = (x == 0) | (x == c.n - 1)
            if key == "boundary":
                if not np.all(faces.sum(axis=1) == 1) or not all(
                    np.count_nonzero(x[:, j] == k) == FACE for j in range(3) for k in (0, c.n - 1)
                ):
                    raise ValueError("Unbalanced box samples")
            elif faces.any() or c.inside[tuple(x.T)].any():
                raise ValueError("Non-solvent nodes in test sample")
            np.testing.assert_array_equal(c.xyz(x), z[key + "_xyz"])
            np.testing.assert_array_equal(c.wet[tuple(x.T)], z[key + "_total"])


def blocks(c, mode, batch):
    """内部始终逐层遍历。full 模式额外逐层遍历外区和六个面，棱角只计一次。"""
    if mode == "sample":
        with np.load(c.samples, allow_pickle=False) as z:
            for kind in ("solvent", "boundary"):
                idx = z[kind + "_ijk"]
                for i in range(0, len(idx), batch):
                    yield kind, idx[i : i + batch]
    for i in range(c.n):
        inside = c.inside[i]
        masks = {"interior": inside}
        if mode == "full":
            wall = np.zeros_like(inside)
            if i in (0, c.n - 1):
                wall[:] = True
            else:
                wall[[0, -1], :] = True
                wall[:, [0, -1]] = True
            masks.update(solvent=~inside & ~wall, boundary=wall)
        for kind, mask in masks.items():
            jk = np.argwhere(mask)
            for j in range(0, len(jk), batch):
                yield kind, np.insert(jk[j : j + batch], 0, i, axis=1)
