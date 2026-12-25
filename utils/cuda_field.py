"""Adam 基本解求解器的场计算、梯度及源位置约束加速层。

调用关系：
    optim.linear.BoxPredictor._run_adam -> MemoryAdamProblem
    -> 父类的采样/损失/Adam/增删基训练流程
    -> _Interface.forward -> 两次 field：内部 Laplace、外部 Yukawa
    -> _CudaField（CUDA 双精度或混合精度路径）或 _Field（PyTorch 重算路径）。
父类在更新参数后调用 repair_params_by_sdf；该函数只修复源位置及对应动量，
不决定学习率、训练采样方式、何时增删基或何时结束训练。

物理约定：
    c_m 配 center_out：分子内部的反应势 u_m；
    c_s 配 center_in ：溶剂外部的总势 u_s。
    模型输出 u_m-u_s、epsilon_m*du_m/dn-epsilon_s*du_s/dn。
    父类再减去右端 -G、-epsilon_m*dG/dn，得到两个界面跳跃残差。
    所有法向均由分子指向溶剂；field 返回的 flux 只是法向导数，尚未乘介电常数。

规模记号：
    N：当前一次 field 输入的配点数；M：当前这一侧的源数；
    B：由 batch_size 与 pair_limit 估算的 PyTorch 配点块大小。
    pair_limit 以 B*M 点对衡量分块工作量，不是总显存的硬上限。
    父类训练参数 batch 决定一个 minibatch 有多少配点，和这里的计算块是不同层次。
    CUDA 路径每个点块可含 min(32*B,65535) 个点；反传每 32 点先做局部归约，
    因而主要梯度临时数组仍按约 B*M 个元素组织，而非保存所有 N*M 对的计算图。

默认使用混合精度进行 CUDA 点对计算，参数和跨块求和保留双精度。
净距约束极小时使用双精度内核。CUDA 内核初始化失败时回退到分块 PyTorch 运算。
所有场梯度公式均针对固定配点、固定法向的一阶系数/源坐标优化。
"""
import math
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from optim.adam import TrefftzAdamProblem
from utils.basis import compute_basis, compute_basis_chunked, zero_adam_state_rows


class _Field(torch.autograd.Function):
    """计算一侧的基本解展开，并给出损失对系数 c 和源坐标 z 的一阶导数。

    对配点 x_i、源点 z_j、单位法向 n_i，记
        d_ij = x_i - z_j,  r_ij = |d_ij|,  q_ij = d_ij · n_i
        U_ij = exp(-k*r_ij) / (4π*r_ij)
        h_ij = ∂U_ij/∂n_i = b_ij*q_ij，其中 b_ij = U'(r_ij)/r_ij。
    返回 phi_i = Σ_j c_j U_ij，以及可选的 flux_i = Σ_j c_j h_ij。
    这里 flux 是法向导数，介电常数在 _Interface 中乘。配点和法向是固定输入。

    自定义 autograd 的目的：
        普通分块前向若保留所有块的计算图，仍会在 backward 前积累大量点对中间量。
        本类 forward 只保存输入张量；backward 按配点块重新计算 U、h，
        手工执行向量-雅可比乘积，避免保存所有块的基函数图。
        单块矩阵约为 (B,M)，输入/输出存储约为 O(N+M)；
        反传仍需若干 (B,M) 临时量，并不表示只有一个矩阵的显存开销。
    """

    @staticmethod
    def forward(ctx, x, n, centers, c, k, chunk):
        # x、n 的形状为 [N,3]，centers 为 [M,3]，c 含 M 个系数。
        # backward 只需保存这些输入；块内的距离、U 和 h 都可以届时重算。
        ctx.save_for_backward(x, n, centers, c)
        ctx.k, ctx.chunk = k, chunk
        # 当损失只使用 phi 或只使用 flux 时，未用输出的上游梯度可以直接为 None。
        ctx.set_materialize_grads(False)
        phi = x.new_empty(len(x))
        flux = x.new_empty(len(x)) if n is not None else None
        # torch.autograd.Function.forward 内部的这些张量操作不会生成普通逐操作计算图；
        # 对外由本类 backward 提供梯度。n=None 表示只求势，此时第二个输出为 None。
        for i in range(0, len(x), chunk):
            s = slice(i, i + chunk)
            # u、h 的形状为 [B,M]。每一行仍与全部 M 个系数相乘。
            u, h = compute_basis(x[s], centers, None if n is None else n[s], kappa=k)
            phi[s] = u @ c.reshape(-1)
            if n is not None:
                flux[s] = h @ c.reshape(-1)
        return phi, flux

    @staticmethod
    def backward(ctx, gp, gf):
        """计算系数与源坐标梯度；外层损失通过 gp/gf 进入此函数。

        gp_i = dL/dphi_i，gf_i = dL/dflux_i，已经包含损失权重、残差因子、
        界面正负号及介电常数，不要在此处再次施加。
        记 t=b'(r)/r=U*(k²+3k/r+3/r²)/r²，则
            dL/dc_j = sum_i [gp_i*U_ij + gf_i*b_ij*q_ij]，
            dL/dz_j = -c_j*sum_i [
                (gp_i*b_ij + gf_i*t_ij*q_ij)*(x_i-z_j) + gf_i*b_ij*n_i]。
        若某个输出未参与损失，上游梯度为 None；若参数被冻结，则不分配其梯度。
        x、n、k、chunk 均不返回梯度，返回的 dz 为 (M,3)，dc 与原 c 同形。
        """
        x, normals, centers, c = ctx.saved_tensors
        k = ctx.k
        # 对应 forward 的第 4 个输入 c 和第 3 个输入 centers。冻结参数时可跳过其梯度。
        dc = torch.zeros_like(c).reshape(-1) if ctx.needs_input_grad[3] else None
        dz = torch.zeros_like(centers) if ctx.needs_input_grad[2] else None
        for i in range(0, len(x), ctx.chunk):
            s = slice(i, i + ctx.chunk)
            p = x[s]
            # 保留未截断的 raw：后面需要区分真实距离是否落入 r>=1e-14 的活动区。
            raw = torch.cdist(p, centers)
            r = raw.clamp_min(1e-14)
            inv = r.reciprocal()
            u = inv / (4 * torch.pi)
            if k != 0:
                u = torch.exp(-k * r) * u
            # b = U'(r)/r; flux = b * ((x-z)·n).
            b = -u * (k + inv) * inv
            # ∂L/∂c_j = Σ_i (gp_i U_ij + gf_i h_ij)，各块累加到同一个 dc。
            if dc is not None and gp is not None:
                dc.add_(u.T @ gp[s])
            # 将所有沿 d=x-z 的项合并为一个 (B,M) 标量矩阵 radial，
            # 把沿 n 的项另行累加，避免显式构造 (B,M,3) 坐标雅可比。
            radial = b * gp[s, None] if dz is not None and gp is not None else None
            if gf is not None:
                n = normals[s]
                # q_ij = x_i·n_i - n_i·z_j，直接生成 [B,M]，避免显式保存 [B,M,3]。
                q = (p * n).sum(1, keepdim=True) - n @ centers.T
                if dc is not None:
                    dc.add_((b * q).T @ gf[s])
                if dz is not None:
                    # 源点导数有两个负号来源：∇_z r = -d/r，∇_z q = -n。
                    # ∇_z h = -(b'/r)*q*d - b*n。前一项并入 radial，后一项在此累加。
                    # b'(r)/r = U(r) [k² + 3k/r + 3/r²] / r².
                    term = u * ((k * k + 3 * k * inv + 3 * inv.square()) * inv.square()) * q * gf[s, None]
                    radial = term if radial is None else radial + term
                    dz.sub_((b * gf[s, None]).T @ n)
            if radial is not None:
                # 距离被 clamp 截断时，径向部分的导数为零；q 对 z 的导数仍然存在。
                radial.masked_fill_(raw < 1e-14, 0)
                # Σ_i radial_ij*(z_j-x_i)，拆成两项以免构造三维差向量数组。
                dz.add_(centers * radial.sum(0)[:, None] - radial.T @ p)
        if dz is not None:
            # phi 和 flux 中第 j 个源点的贡献都带 c_j。先累加配点，再统一乘系数。
            dz.mul_(c.reshape(-1, 1))
        # 返回顺序与 forward(x, n, centers, c, k, chunk) 一一对应。
        # grad 返回数量必须与 forward 的六个输入一致；None 表示此输入不求梯度。
        return None, None, dz, None if dc is None else dc.reshape_as(c), None, None


@lru_cache(None)
def _cuda_field_kernels(device_index, mixed=False):
    """按 GPU 编号懒加载并编译两个 RawKernel，返回 (cupy, forward, backward)。

    使用 CuPy 的 NVRTC 编译 cu/adam_field.cu；张量数据和临时内存仍由 PyTorch 管理。
    lru_cache 按 GPU 及精度模式缓存成功或失败结果，避免每个 batch 重复编译。
    源文件更新后，当前进程的 Python 缓存不会自动失效；重新运行进程会读取新文件。
    此函数只捕获导入/编译等初始化失败；内核运行时错误不会被静默回退。
    """
    try:
        # 这两个内核在进程内复用，首次编译无需写用户目录的磁盘缓存。
        os.environ.setdefault("CUPY_CACHE_IN_MEMORY", "1")
        import cupy

        with cupy.cuda.Device(device_index):
            code = (Path(__file__).resolve().parents[1] / "cu" / "adam_field.cu").read_text(
                encoding="utf-8"
            )
            # extern "C" 的导出名必须与 .cu 中函数名一致；所有标量场数据均为 double。
            options = ("--std=c++14", "-DPB_MIXED_PAIRS") if mixed else ("--std=c++14",)
            kernels = [
                cupy.RawKernel(code, name, options=options) for name in ("field_forward", "field_backward")
            ]
            for kernel in kernels:
                kernel.compile()
        print("CUDA field precision: " + ("mixed" if mixed else "double"))
        return cupy, *kernels
    except Exception as exc:
        # 可选后端：不同 CuPy 版本的编译器、驱动和缓存异常不共享一个基类。
        # 此处只处理初始化失败；执行训练内核时的异常会正常上报。
        print(f"Falling back to chunked PyTorch fields ({exc})")
        return None


def _ptr(t):
    """将 PyTorch CUDA 张量地址作为 64 位值交给 RawKernel；None 对应空指针。

    这里传递地址，不进行 Tensor->CuPy 数组拷贝。形状、dtype、连续布局由调用端保证；
    .cu 通过空指针判断是否需要法向、缓存或某类梯度。
    """
    return np.uint64(0 if t is None else t.data_ptr())


class _CudaField(torch.autograd.Function):
    """CUDA 融合场计算的 autograd 包装，外部接口与 _Field 基本一致。

    forward：每个 block 处理一个配点及最多 128 个源，先输出源块部分和，
             再由 PyTorch 沿源块维求和得到 phi/flux。
    backward：每线程负责一个源，先累计 32 个配点的贡献，
              再由 PyTorch 沿配点组维求和得到 dc/dz。
    CUDA 内核不经过 PyTorch 自动微分；它显式实现系数/源坐标的一阶梯度。
    """

    @staticmethod
    def forward(ctx, x, n, centers, c, k, chunk, cache_bytes=0, mixed=False):
        # 坐标按行连续存放，.cu 以 x[3*i+axis]、z[3*j+axis] 读取；
        # c 可以是原来的任意形状，但总元素数必须与源数相等。
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or centers.ndim != 2
            or centers.shape[1] != 3
            or c.numel() != len(centers)
            or (n is not None and n.shape != x.shape)
        ):
            raise ValueError("配点和源点应为三维坐标，法向应逐点对应，每个源点需要一个系数")
        # 调用者已检查同一 CUDA 设备上的 float64 张量及内核可用性。
        # contiguous 保证原始指针可按 C 行序访问，不改变外部返回梯度所对应的变量。
        ctx.mixed = mixed
        cp, forward, _ = _cuda_field_kernels(x.device.index, mixed)
        x, centers, c = x.contiguous(), centers.contiguous(), c.contiguous()
        n = None if n is None else n.contiguous()
        inv = u = None
        # 缓存是“整次 field 调用的所有点对”全有或全无：
        # Laplace 只存 inv_r，约 8*N*M 字节；
        # Yukawa 再存 U，约 16*N*M 字节，以省去反传时的 sqrt/exp。
        # inv_r 的符号还编码距离 clamp 的活动标志，反传取绝对值恢复真实倒数。
        size = len(x) * len(centers) * x.element_size() * (1 + int(k != 0))
        # 只有系数/坐标需要梯度且预算容得下时才缓存；验证求值不需要该缓存。
        if size and size <= cache_bytes and any(ctx.needs_input_grad[2:4]):
            try:
                inv = x.new_empty((len(x), len(centers)))
                if k != 0:
                    u = torch.empty_like(inv)
            except torch.cuda.OutOfMemoryError:
                inv = u = None  # 缓存是可选的；仍能用原来的分块反传
        # 这些张量保留到该次反传结束；缓存预算不涵盖其他场或其他计算图的内存。
        ctx.save_for_backward(x, n, centers, c, inv, u)
        ctx.set_materialize_grads(False)
        # 每个反传部分和已合并 32 个配点；同时限制 CUDA grid 的 y 维。
        # 前向 grid.y 等于点块长度，最大取 65535；反向 grid.y 则为 ceil(tile/32)。
        ctx.tile, ctx.k = min(32 * chunk, 65535), k
        phi = x.new_empty(len(x))
        flux = None if n is None else x.new_empty(len(x))
        # 固定 128 线程/块，对应 .cu 的四个 warp 和 part_phi/part_flux[4]；
        # 线程数与共享内存归约是绑定设计，不能仅改 Python 的 launch 参数。
        blocks = (len(centers) + 127) // 128
        # CuPy 使用 PyTorch 当前流：输入准备、内核运行及 torch.sum 按流顺序执行。
        # 无需每块 synchronize；仍需保持本函数中的张量引用存活。
        with cp.cuda.Device(x.device.index), cp.cuda.ExternalStream(
            torch.cuda.current_stream(x.device).cuda_stream
        ):
            for start in range(0, len(x), ctx.tile):
                s = slice(start, start + ctx.tile)
                parts = x.new_empty((len(x[s]), blocks))
                # parts/normal_parts 是 (T,ceil(M/128))，T 为当前 CUDA 点块长度。
                # 它们只存每个源块的部分和，不是 (T,M) 的完整基函数矩阵。
                normal_parts = None if n is None else torch.empty_like(parts)
                # grid=(源块数,配点数)，block=(128,)。x[s]/n[s]/cache[s]
                # 都从本点块起始位置传指针，内核 i 因而是块内局部点编号。
                forward(
                    (blocks, len(parts)),
                    (128,),
                    (
                        _ptr(x[s]),
                        _ptr(None if n is None else n[s]),
                        _ptr(centers),
                        _ptr(c),
                        np.int32(len(centers)),
                        np.float64(k),
                        _ptr(parts),
                        _ptr(normal_parts),
                        _ptr(None if inv is None else inv[s]),
                        _ptr(None if u is None else u[s]),
                    ),
                )
                # 每个 block 写入独立位置，最后统一归约，无需 atomicAdd。
                torch.sum(parts, dim=1, out=phi[s])
                if n is not None:
                    torch.sum(normal_parts, dim=1, out=flux[s])
        return phi, flux

    @staticmethod
    def backward(ctx, gp, gf):
        # gp/gf 的含义与 _Field 相同；先连续化，因为 CUDA 按 gp[i]/gf[i] 读取。
        x, n, centers, c, inv, u = ctx.saved_tensors
        cp, _, backward = _cuda_field_kernels(x.device.index, ctx.mixed)
        gp = None if gp is None else gp.contiguous()
        gf = None if gf is None else gf.contiguous()
        dz = torch.zeros_like(centers) if ctx.needs_input_grad[2] else None
        dc = torch.zeros_like(c).reshape(-1) if ctx.needs_input_grad[3] else None
        with cp.cuda.Device(x.device.index), cp.cuda.ExternalStream(
            torch.cuda.current_stream(x.device).cuda_stream
        ):
            for start in range(0, len(x), ctx.tile):
                s = slice(start, start + ctx.tile)
                points, sources = len(x[s]), len(centers)
                # 每 32 个点是一组：每线程在组内循环后写该源的一个部分梯度。
                # pc 形状 (ceil(T/32),M)，pz 形状 (ceil(T/32),M,3)。
                # 取 T≈32*chunk，使临时梯度规模约为 chunk*M，而非 T*M*3。
                shape = ((points + 31) // 32, sources)
                pc = None if dc is None else c.new_empty(shape)
                pz = None if dz is None else centers.new_empty((*shape, 3))
                # grid=(源块数,32点组数)。被冻结参数对应的输出指针为 NULL，
                # 内核就跳过该类梯度的累加/写出；gp/gf 为 NULL 时也跳过对应损失项。
                backward(
                    ((sources + 127) // 128, shape[0]),
                    (128,),
                    (
                        _ptr(x[s]),
                        _ptr(None if n is None else n[s]),
                        _ptr(centers),
                        _ptr(c),
                        _ptr(None if gp is None else gp[s]),
                        _ptr(None if gf is None else gf[s]),
                        np.int32(points),
                        np.int32(sources),
                        np.float64(ctx.k),
                        _ptr(pc),
                        _ptr(pz),
                        _ptr(None if inv is None else inv[s]),
                        _ptr(None if u is None else u[s]),
                    ),
                )
                # 先在当前点块内沿 32点组归约，再累加不同点块的贡献。
                if dc is not None:
                    dc.add_(pc.sum(0))
                if dz is not None:
                    dz.add_(pz.sum(0))
        # 可省略缓存预算及精度模式，按本次实参数量返回梯度。
        grads = (None, None, dz, None if dc is None else dc.reshape_as(c), None, None, None, None)
        return grads[: len(ctx.needs_input_grad)]


@torch.no_grad()
def evaluate_field(x, centers, coeff, normals=None, kappa=0.0):
    """用全部给定基本解评估势及可选法向导，供测试/统计指标使用。

    x:(N,3)，centers:(M,3)，coeff 含 M 个数，normals 为 (N,3) 或 None。
    不截断远场，不采样源点；“稀疏解”指系数/源数已经压缩的模型。
    float64 CUDA 输入且可编译时使用融合内核；其他情况调用普通分块求值。
    no_grad 与 cache_bytes=0 禁止为本次求值保存反传点对缓存。
    """
    chunk = max(1, min(512, 1048576 // max(len(centers), 1)))
    centers, coeff = centers.to(x), coeff.to(x)
    normals = None if normals is None else normals.to(x)
    if (
        x.is_cuda
        and x.dtype == torch.float64
        and len(centers)
        and _cuda_field_kernels(x.device.index, False) is not None
    ):
        return _CudaField.apply(x, normals, centers, coeff, kappa, chunk, 0)
    return compute_basis_chunked(x, centers, coeff, normals, kappa=kappa, chunk_size=chunk)


class _Interface(nn.Module):
    """把两侧场组合为界面跳跃方程左端，并为每次场计算选择后端和块大小。

    c_m 配外侧源，c_s 配内侧源，使各自域内的展开无源点奇性。
    这里复用原模型 Parameter 对象，父类的优化器、增删基和参数安装仍能访问同名参数。
    fast 允许 CUDA 快速路径；pair_limit 控制计算块；cache_mb 控制点对缓存预算。
    """

    def __init__(self, original, pair_limit, fast, cache_mb=0):
        super().__init__()
        # 保留原模型的 Parameter 对象及其 requires_grad 设置。
        self.c_m, self.c_s = original.c_m, original.c_s
        self.center_in, self.center_out = original.center_in, original.center_out
        self.e_m, self.e_s, self.kappa = original.e_m, original.e_s, original.kappa
        self.batch_size, self.pair_limit = original.batch_size, pair_limit
        self.fast = fast
        self.cache_bytes = int(cache_mb * 1024**2)

    def field(self, pts, normals, centers, coeff, kappa):
        # 每次按当前的基数算 B。增基后同一块容纳的配点变少，删基后可以变多。
        tile = min(self.batch_size, max(1, self.pair_limit // max(len(centers), 1)))
        # CUDA 内核直接解释 double 指针，因此所有参与张量必须是同设备 float64。
        # 不满足条件时保留自定义 PyTorch 重算路径，仍不保存全体点对的普通计算图。
        tensors = (pts, centers, coeff) if normals is None else (pts, centers, coeff, normals)
        if (
            self.fast
            and pts.is_cuda
            and len(centers)
            and all(t.dtype == torch.float64 and t.device == pts.device for t in tensors)
            and _cuda_field_kernels(pts.device.index, self.fast == "mixed") is not None
        ):
            # 一个 minibatch 有分子、溶剂、外边界三次场计算，分别分配 4:7:1。
            # Laplace 每对只需缓存 inv_r，Yukawa 还需 U，因此为溶剂侧留更大份额。
            # 这是每次 field 的预算分配，绝非对训练进程总显存的硬限制。
            share = 1 if normals is None else 4 if centers is self.center_out else 7
            # 判定发生在进入自定义 forward 之前，能反映外层当前是否在构建训练图。
            budget = self.cache_bytes * share // 12 if torch.is_grad_enabled() else 0
            return _CudaField.apply(pts, normals, centers, coeff, kappa, tile, budget, self.fast == "mixed")
        return _Field.apply(pts, normals, centers, coeff, kappa, tile)

    def forward(self, pts, normals):
        # 分子域用 Laplace 基表示反应势 pm；溶剂域用 Yukawa 基表示总势 ps。
        # 两侧沿同一个界面法向求导；父类用 -G 和 -e_m*dG_dn 作两个跳跃方程的右端。
        pm, dm = self.field(pts, normals, self.center_out, self.c_m, 0.0)
        ps, ds = self.field(pts, normals, self.center_in, self.c_s, self.kappa)
        return pm - ps, self.e_m * dm - self.e_s * ds


class MemoryAdamProblem(TrefftzAdamProblem):
    """在父类训练流程中安装分块场模型，并提供源点约束快速判定。

    pair_limit: 正整数，控制每块“配点*源”的工作量估算；源数改变后动态重新计算。
    adam_fast 为 'mixed' 时在点对计算中启用混合精度。
    adam_cache_mb: 当前模型的点对缓存分配预算；0 表示前后向之间完全重算。
    batch_size 按当前源点数限制场计算的分块大小，训练小批量大小由父类控制。
    """

    def __init__(self, *args, pair_limit=1048576, adam_fast=True, adam_cache_mb=256, **kwargs):
        if type(pair_limit) is not int or pair_limit < 1:
            raise ValueError("pair_limit 必须为正整数")
        # 父类先创建原始模型、训练/验证张量和 SDF 对象，并调用本类 batch_size.setter。
        super().__init__(*args, **kwargs)
        if not math.isfinite(adam_cache_mb) or adam_cache_mb < 0:
            raise ValueError("adam_cache_mb 必须是非负有限数")
        # 包装现有 Parameter，而不是重新随机初始化或复制一套待优化变量。
        self.model = _Interface(self.model, pair_limit, adam_fast, adam_cache_mb)
        # 查询器对源点/网格采用 float32。给距离下界留舍入余量。
        self.mesh_scale = max(1.0, float(self.vertices.abs().max()))

    @property
    def batch_size(self):
        """父类读取的动态配点块大小；两侧取较大源数，增删基后自动调整。

        父类 __init__ 先执行 setter，再安装 _Interface；
        所以模型尚未包装时返回原请求值，避免构造阶段循环依赖。
        """
        # 评估增基前的残差时，按当前两侧基数限制配点块大小。
        model = getattr(self, "model", None)
        if not isinstance(model, _Interface):
            return self._requested_chunk
        m = max(1, len(model.c_m), len(model.c_s))
        return min(self._requested_chunk, max(1, model.pair_limit // m))

    @batch_size.setter
    def batch_size(self, value):
        # 保存用户请求的上限；getter 再根据当前源数施加 pair_limit。
        self._requested_chunk = value

    def _boundary_loss(self, bd_pts=None, u_bd=None, is_mean=False):
        """盒面边界的原始平方残差，走与界面相同的 field 后端。

        bd_pts/u_bd 可传本批子集，否则使用保存的完整边界数据。
        is_mean 决定均值或求和；boundary_weight 不在这里乘，由父类组合总损失时施加。
        n=None 使场计算跳过法向导，盒面只依赖内源 center_in 和外部系数 c_s。
        """
        if not self.use_bound:
            return self.train_rhs_phi.new_zeros(())
        pts = self.bd_pts if bd_pts is None else bd_pts
        target = self.u_bd if u_bd is None else u_bd
        v, _ = self.model.field(pts, None, self.model.center_in, self.model.c_s, self.kappa)
        square = (v - target).square()
        return square.mean() if is_mean else square.sum()

    @torch.no_grad()
    def repair_params_by_sdf(
        self,
        model,
        optimizer,
        old_src_in,
        old_src_out,
        sdf_min_dist=0.2,
        sdf_max_bisect=10,
        old_dis_in=None,
        old_dis_out=None,
    ):
        """修复一次 Adam 更新后的源点，并返回下一次可用的保守距离下界。

        输入约定：
            old_src_in/out 是本次优化更新前的合法坐标；
            model.center_in/out 已经是一次或多次 Adam 更新后的提议坐标；
            两组坐标逐行对应，不能在此期间增删/重排源后仍使用旧距离缓存；
            old_dis_* 可为实际无符号距离，或上一轮保证不超过真实距离的下界。
        算法：
            1. 用距离函数的 1-Lipschitz 性质 d(new)>=d(old)-||new-old|| 快速放行；
            2. 下界不足只表示需要查询网格，不直接判为失败；
            3. 对真正失败的提议点沿旧点到新点的线段做有限次二分；
            4. 只写回被回退的坐标，并清空这些源行的 Adam 一阶/二阶动量。
        返回 model 与 info，info 中 in/out_dis 按当前源序排列供下一次使用，
        in/out_bad 为提议失败数，in/out_repaired 为其中接受正位移的数目。
        距离是无符号距离；内外侧条件单独由 want 指定。
        """
        # 坐标约束查询统一放到 query 的设备；最终写回时再转换到 Parameter 的设备/dtype。
        device = self.query.device
        params = (model.center_in, model.center_out)
        olds = (old_src_in, old_src_out)
        cached = []
        # 未提供缓存时做完整侧别/距离检查；提供缓存时沿用调用方的合法旧点前提。
        for old, bound, inside in zip(olds, (old_dis_in, old_dis_out), (True, False)):
            if bound is None:
                ok, bound = self.query.valid(old, inside, sdf_min_dist)
                if not ok.all().item():
                    raise ValueError("旧源点不满足区域或距离约束")
            cached.append(bound.to(device))
        old_dist = torch.cat(cached)
        # 拼接顺序固定为内源、外源。want[i] 为 True 时第 i 个源点应位于分子内部。
        old = torch.cat([p.detach().to(device) for p in olds])
        new = torch.cat([p.detach().to(device) for p in params])
        want = torch.arange(len(old), device=device) < len(olds[0])
        step = new - old
        length = torch.linalg.vector_norm(step, dim=1)
        # SDF 几何计算使用 float32。按坐标量级估算舍入余量，避免恰好贴近
        # 阈值时仅因 double->float32 转换就错误跳过必要检查。
        margin = (
            64
            * torch.finfo(torch.float32).eps
            * torch.maximum(old.abs().amax(1), new.abs().amax(1)).clamp_min(self.mesh_scale)
        )
        # 线段上任意一点到界面的距离都至少是 d(old)-||step||。若该下界扣除
        # 舍入余量后仍大于 sdf_min_dist，整段都不可能穿面，且满足最小距离。
        bound = torch.where(length == 0, old_dist, old_dist - length - margin)
        # length=0 时直接保留旧下界，避免无位移时不断扣除数值余量。
        # ids 是“需要网格查询”的源，全局索引以 [内源,外源] 顺序编码。
        ids = torch.where(~torch.isfinite(bound) | (bound <= sdf_min_dist))[0]
        bad = ids
        if ids.numel():
            # 下界不够只是需要查网格。valid 同时检查侧别与距离，只有失败点进入 bad。
            if not torch.isfinite(new[ids]).all().item():
                raise FloatingPointError("Adam 源点坐标不是有限数值")
            ok, distance = self.query.valid(new[ids], want[ids], sdf_min_dist)
            # 通过查询的点可用更紧的距离/下界替换原来逐步递减的缓存。
            bound[ids] = distance
            bad = ids[~ok]

        # 此处 alpha 是沿本次 Adam 位移可保留的比例，取 [0,1]；与 G 的物理系数无关。
        alpha = old.new_zeros(len(bad))
        if bad.numel():
            # 原回退对每侧使用该侧最长失败步，不能共用全局最长步决定轮数。
            sides = want[bad]
            rounds = []
            for inside in (True, False):
                lengths = length[bad][sides == inside]
                # 每次二分把该段的位置不确定范围缩小一半，目标容差为 1e-6，
                # 迭代次数同时受 sdf_max_bisect 限制。
                rounds.append(
                    min(sdf_max_bisect, max(0, math.ceil(math.log2(float(lengths.max()) / 1e-6))))
                    if len(lengths)
                    else 0
                )
            nrounds = torch.where(sides, rounds[0], rounds[1])
            base, direction = old[bad], step[bad]
            best, best_dist, hi = base.clone(), old_dist[bad].clone(), torch.ones_like(alpha)
            # 初始 alpha=0 是可行旧坐标，hi=1 是失败的提议。始终保存实际查过的
            # 可行坐标 best；若未接受任何正步长，最终退回旧坐标。
            # 始终保存实际查验通过的 best；复杂非凸几何下，这里保证最终点合法，
            # 不声称求得整条线段上最大的可行位移比例。
            for j in range(max(rounds)):
                mid = 0.5 * (alpha + hi)
                point = base + mid[:, None] * direction
                valid, distance = self.query.valid(point, sides, sdf_min_dist)
                # 两侧共用一次网格查询，已完成自身轮数的一侧不再更新区间或 best。
                active = j < nrounds
                take = active & valid
                best = torch.where(take[:, None], point, best)
                best_dist = torch.where(take, distance, best_dist)
                alpha = torch.where(take, mid, alpha)
                hi = torch.where(active & ~valid, mid, hi)
            bound[bad] = best_dist
            new[bad] = best

        # 将拼接的全局索引拆回两个 Parameter 的局部行索引。
        # 未回退的提议坐标已在 model 中，无需再整体 copy。
        info = {}
        start = 0
        for name, param in zip(("in", "out"), params):
            end = start + len(param)
            members = (bad >= start) & (bad < end)
            rows = bad[members] - start
            if rows.numel():
                # rows 已换成该侧参数张量的局部索引。只清空被回退行的 Adam 动量，
                # 避免旧动量在下一步继续将这些源点推向同一个不可行方向。
                param[rows.to(param.device)] = new[start:end][rows].to(param)
                mask = torch.zeros(len(param), dtype=torch.bool, device=param.device)
                mask[rows.to(param.device)] = True
                # 只清空 exp_avg、exp_avg_sq 等对应行；不重置整个优化器或全局步数。
                zero_adam_state_rows(optimizer, param, mask)
            info[name + "_dis"] = bound[start:end]
            # bad 统计提议失败的点；repaired 只统计其中最终保留了正步长的点。
            info[name + "_bad"] = len(rows)
            info[name + "_repaired"] = int((alpha[members] > 0).sum()) if len(rows) else 0
            info[name + "_old_invalid"] = 0
            start = end
        return model, info
