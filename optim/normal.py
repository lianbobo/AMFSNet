"""分批累积初始投影和末端系数校正。联合几何变量只在 joint.py 内分块处理。"""
from utils.basis import _cuda_workspace, _cuda_allocation_error
import numpy as np
import torch
from math import sqrt
from optim import fields as h
from optim import residuals as eq


def lower_update(H, M):
    """H += M.T @ M, lower triangle only. Row-major is column-major transposed."""
    if not H.is_cuda:
        H.addmm_(M.T, M)
        return
    from cupy_backends.cuda.libs import cublas
    import cupy as cp

    assert M.dtype == H.dtype == torch.float64 and M.stride(1) == H.stride(1) == 1
    handle = cp.cuda.device.get_cublas_handle()
    cublas.setStream(handle, torch.cuda.current_stream().cuda_stream)
    one = np.array(1.0, dtype="d")
    cublas.dsyrk(
        handle,
        1,
        0,
        M.shape[1],
        M.shape[0],
        one.ctypes.data,
        M.data_ptr(),
        M.stride(0),
        one.ctypes.data,
        H.data_ptr(),
        H.stride(0),
    )


def assemble(s, p, f, A, sc, stage, device, block):
    nl = len(A.l)
    nc = nl + len(A.r) + len(s.sphere_sources)
    if stage == "rhs":
        nc = len(s.centers)
    if stage in ("joint", "picard"):
        nc += len(s.centers)

    H = s.coefficients.new_zeros((nc, nc), device=device)
    g = s.coefficients.new_zeros(nc, device=device)
    weights = [getattr(p, "potential_mass", p.mass), p.mass, None, p.pde_weight, p.trace_mass]
    for region, X, y in [("surface", p.x, f.v), ("volume", p.v, f.w), ("box", p.b, None)]:
        if stage == "rhs" and y is None:
            continue
        if region == "box":
            organic = H.diagonal().clone()
        for lo in range(0, len(X), block):
            sl = slice(lo, lo + block)
            n = p.n[sl] if region == "surface" else None
            slope = None
            if y is not None:
                slope = s.kappa**2 * (torch.cosh(s.load * y[sl]) - 1) if stage == "joint" else 0.0
            for j, M in h.design(s, X[sl], n, slope, A, stage):
                norm = sc[j] * sqrt(len(X))
                w = weights[j]
                start = nl if stage != "rhs" and j >= 2 else 0
                if stage == "picard" and j >= 3:
                    start = nc - len(s.centers)
                    V = M
                else:
                    V = M[:, start:]
                if w is not None:
                    V.mul_(w[sl, None])
                V.div_(norm)
                V = V.to(device)
                g[start:].addmv_(V.T, f.r[j][sl].to(device), alpha=-1 / norm)
                lower_update(H[start:, start:], V)
                del V, M
    if stage == "rhs":
        return H, g
    return H, g, organic


def projection(s, p, f, sc):
    """选择初始高斯支撑，无需界面和盒面列。"""
    return assemble(s, p, f, h.active(s, p), sc, "rhs", s.coefficients.device, 768)


def coefficient_step(s, p, f, A, sc):
    """固定几何进行一次全局校正。迭代期间不保存全尺寸 Jacobian 或额外的界面 Gram。"""
    dev = s.coefficients.device
    n = len(A.l) + len(A.r) + len(s.sphere_sources) + len(s.centers)
    matrix = n * n * s.coefficients.element_size()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        free = _cuda_workspace(dev)
    else:
        free = 0
    # 预留装配批次和 CUDA 库空间。显存紧张时仍从全部训练行构造同一法方程。
    on_gpu = dev.type == "cuda" and free >= matrix + 640 * 2**20
    block = 768 if n < 5000 else 448
    block = min(block, max(32, 6_500_000 // n))
    while True:
        device = dev if on_gpu else torch.device("cpu")
        try:
            H, g, organic = assemble(s, p, f, A, sc, "joint", device, block)
            break
        except RuntimeError as exc:
            if dev.type != "cuda" or not _cuda_allocation_error(exc):
                raise
            if block <= 32 and not on_gpu:
                raise
        # 离开异常处理后，临时分配的引用已释放。
        if block > 64:
            block = max(32, block // 2)
        elif on_gpu:
            on_gpu = False
        else:
            block = 32
        torch.cuda.empty_cache()
        print(f"  Retrying coefficient assembly, rows={block}, GPU={on_gpu}", flush=True)

    norm = H.diagonal().sqrt().clamp_min_(1e-15)
    H.div_(norm[:, None]).div_(norm[None, :])
    g /= norm
    # 延用系数 LM 原有的双精度阻尼下限。若 Cholesky 检查失败，再提高阻尼。
    scale = (organic / norm.square()).clamp_(0.01, 1.0)
    start = len(A.l) + len(A.r)
    scale[start : start + len(s.sphere_sources)] = 1.0
    if H.is_cuda:
        torch.cuda.empty_cache()
        if _cuda_workspace(dev) < matrix + 256 * 2**20:
            H = H.cpu()
    base = H.diagonal().clone()
    for damping in (
        np.finfo(float).eps ** (2 / 3),
        np.sqrt(np.finfo(float).eps),
        np.finfo(float).eps ** (1 / 3),
    ):
        ridge = scale * damping
        H.diagonal().copy_(base.to(H.device) + ridge.to(H.device))
        try:
            C, flag = torch.linalg.cholesky_ex(H)
        except RuntimeError as exc:
            if not H.is_cuda or not _cuda_allocation_error(exc):
                raise
            C = None
        if C is None:
            H = H.cpu()
            torch.cuda.empty_cache()
            C, flag = torch.linalg.cholesky_ex(H)
        if not int(flag):
            break
        C = None
    else:
        raise ArithmeticError("末端系数矩阵分解失败")
    del H
    v = eq._triangular_pair(C, g.to(C.device)[:, None]).flatten()
    # 模型降幅按未加阻尼的原问题计算。
    linear = 2 * torch.dot(g.to(C.device), v)
    quad = (C.T @ v).square().sum() - (ridge.to(C.device) * v.square()).sum()
    info = dict(
        coefficient_rows=block,
        assembly_device=device.type,
        factor_device=C.device.type,
        coefficient_damping=float(damping),
        coefficient_count=n,
    )
    return (v / norm.to(C.device)).to(dev), float(linear), float(quad), info
