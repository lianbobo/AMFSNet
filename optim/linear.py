"""Balanced 线性预测器，在非线性 APBS 盒面上训练。"""
from types import SimpleNamespace
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib, time, math, warnings
import numpy as np
import torch
from scipy.spatial import cKDTree
from utils.basis import (
    FaceSampler,
    balanced_validation_sites,
    as_numpy,
    as_tensor,
    MeshSDFQuery,
    build_layered_sources,
    fit_flux_sources,
    prune_redundant_sources,
    source_fit_mesh,
    solve_lstsq,
    solve_cholesky,
    G_dG_dn,
    exact_u_bg,
    seed_torch,
)
from optim.adam import mesh_source_limit, MAX_EVENTS
from utils.cuda_field import MemoryAdamProblem
from utils.cube import Cube, mdh_charges
from utils.inputs import load_config, pqr_atoms, read_surface, geometry, digest

torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_GPU_LIMITS = ContextVar("nonlinear_gpu_limits", default=None)


def _fraction_api(name):
    """不同 PyTorch 版本可能只在 torch.cuda.memory 暴露接口。"""
    for module in (torch.cuda, getattr(torch.cuda, "memory", None)):
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    return None


def _current_fraction():
    getter = _fraction_api("get_per_process_memory_fraction")
    if getter is None:
        warnings.warn("PyTorch 无显存上限查询接口，外层按 1.0 处理。联合 LM 按实际设置的共享上限恢复。", RuntimeWarning, stacklevel=2)
        return 1.0
    return getter()


@contextmanager
def _torch_limit(fraction, previous):
    """只在设置成功后恢复，兼容只有 setter 的版本。"""
    setter = _fraction_api("set_per_process_memory_fraction")
    if setter is None:
        warnings.warn("PyTorch 无显存上限设置接口，保留当前分配器策略。", RuntimeWarning, stacklevel=2)
        yield
        return
    setter(float(fraction))
    try:
        yield
    finally:
        setter(float(previous))


@contextmanager
def nonlinear_gpu_budget():
    """Share the 8 GB card between Torch and CuPy, retaining headroom for CUDA and the desktop."""
    if not torch.cuda.is_available():
        yield
        return
    try:
        import cupy as cp
    except ImportError:
        cp = None
    torch.cuda.empty_cache()
    pool = cp.get_default_memory_pool() if cp is not None else None
    if pool is not None:
        pool.free_all_blocks()
    free, total = torch.cuda.mem_get_info()
    used = total - free
    available = min(8_000_000_000, total - used + torch.cuda.memory_reserved()) - 900_000_000
    if available <= 0:
        raise RuntimeError("Insufficient free GPU memory for nonlinear PB within the 8 GB budget")
    previous_fraction = _current_fraction()
    previous_pool = pool.get_limit() if pool is not None else 0
    cupy_budget = min(2850 * 1024**2, available // 2) if pool is not None else 0
    torch_budget = min(3_100_000_000, available - cupy_budget)
    # 老版 PyTorch 无 getter 时也能精确恢复进入联合 LM 之前的共享上限。
    shared = min(previous_fraction, torch_budget / total)
    with _torch_limit(shared, previous_fraction):
        token = _GPU_LIMITS.set((previous_fraction, shared))
        try:
            if pool is not None:
                pool.set_limit(size=min(previous_pool or cupy_budget, cupy_budget))
            yield
        finally:
            _GPU_LIMITS.reset(token)
            torch.cuda.empty_cache()
            if pool is not None:
                pool.free_all_blocks()
                pool.set_limit(size=previous_pool)


@contextmanager
def joint_gpu_budget():
    """线性预测后，分块 LM 和全局系数校正共享一个矩阵工作区。进入 APBS 评估前恢复共享限制。"""
    if not torch.cuda.is_available():
        yield
        return
    try:
        import cupy as cp
    except ImportError:
        cp = None
    if cp is not None:
        cp.get_default_memory_pool().free_all_blocks()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    available = free + torch.cuda.memory_reserved() - 900_000_000
    limits = _GPU_LIMITS.get()
    if limits is None:
        caller = shared = _current_fraction()
    else:
        caller, shared = limits
    # 联合 LM 的 64% 上限受进入求解器之前的调用方上限约束。
    fraction = min(caller, 0.64, 5_120_000_000 / total, available / total)
    if fraction <= 0:
        raise RuntimeError("Insufficient GPU memory for joint LM")
    with _torch_limit(fraction, shared):
        try:
            yield
        finally:
            torch.cuda.empty_cache()


class BoxPredictor:
    """固定盒边界、balanced 界面采样和稀疏增基规则。"""

    def __init__(self, yaml_file, output_dir, seed, epochs, batch, lr, center_lr):
        self.yaml_file = yaml_file
        self.output_dir = output_dir
        problem = load_config(yaml_file)
        self.molecule = problem["domain"]["molecule"]
        self.e_m, self.e_s, self.kappa, self.T = [
            float(problem["domain"][k]) for k in ("epsilon_1", "epsilon_2", "kappa", "T")
        ]
        self.phi_units = problem["phi_units"]
        self.alpha = problem["alpha"]
        self.seed = seed
        self.use_bound = self.compact_boundary = True
        self.epochs, self.batch_size, self.n_bd = epochs, batch, 10000
        self.lr, self.center_lr = lr, center_lr
        self.lstsq_rcond, self.l1_relative = 1e-12, 1e-6
        self.adam_pair_limit, self.adam_cache_mb, self.fit_gpu_mb = 2097152, 256, 3072
        self.adam_fast = "mixed"
        self.settle_epochs = 60
        self.initial_screen_fraction, self.initial_refine_fraction = 0.35, 0.15
        seed_torch(seed)
        pqr, off = geometry(yaml_file)
        self.pqr_file = pqr
        atoms = pqr_atoms(pqr)
        self.atom_coords, self.atom_charges = as_tensor(atoms[:, :3].copy()), as_tensor(atoms[:, 3].copy())
        self.mesh = read_surface(off)
        self.vertices, self.mesh_faces = np.asarray(self.mesh.vertices), np.asarray(self.mesh.faces)
        self.mesh_sha256 = hashlib.sha256(off.read_bytes()).hexdigest()
        self.max_sources = max_sources = mesh_source_limit(self.mesh)
        self.query = MeshSDFQuery(self.vertices, self.mesh_faces)
        self._make_boundary_mesh()
        self._sample_training(seed)
        self.val_pts_t, self.val_normals_t = map(as_tensor, self._validation_interface())
        self.G_val, self.dG_val = self._G(self.val_pts_t, self.val_normals_t)
        self.val_bd_pts = as_tensor(self.validation_outer)
        self.val_u_bd = self._G_yukawa(self.val_bd_pts)
        # 按最近带电原子的距离估计背景层深度，按面片尺度限制净距。
        num_in = num_out = 1
        charged = as_numpy(self.atom_coords)[as_numpy(self.atom_charges).reshape(-1) != 0]
        d = 0.5 * np.median(cKDTree(charged).query(self.vertices)[0]) if len(charged) else 0.8
        source_distance = (min(0.8, float(d)),)
        self.source_distance = tuple(source_distance)
        if not self.source_distance or not all(np.isfinite(d) and d > 0 for d in self.source_distance):
            raise ValueError("背景源层偏移须为有限正数")
        d = min(self.source_distance)
        self.fit_mesh = source_fit_mesh(self.mesh, 0.7 * d, max_sources, charged)
        self.fit_edge = float(np.median(self.fit_mesh.edges_unique_length))
        self.source_pitch = 0.4 * d if self.fit_mesh is self.mesh else 0.0
        self.layer_sites = len(self.fit_mesh.vertices)
        if self.source_pitch:
            area_per_site = np.sqrt(3) / 2 * self.source_pitch**2
            self.layer_sites = min(self.layer_sites, max(1, round(self.mesh.area / area_per_site)))
        sdf_min_dist = min(0.1 * d, 0.2 * self.fit_edge)
        if not np.isfinite(sdf_min_dist) or not 0 <= sdf_min_dist < d:
            raise ValueError("最小表面距离须非负且小于背景层偏移")
        planned = int(len(self.mesh.faces) * 0.1)
        planned = min(planned, max(1, int(0.2 * self.layer_sites)))
        extra_in, extra_out = max(0, planned - num_in), max(0, planned - num_out)
        available = min(extra_in + extra_out, max_sources - num_in - num_out)
        share_in = available * extra_in // max(1, extra_in + extra_out)
        num_in, num_out = num_in + share_in, num_out + available - share_in
        self.sdf_min_dist = sdf_min_dist

        self.src_in, self.src_out = build_layered_sources(
            self.mesh,
            self.query,
            num_in=num_in,
            num_out=num_out,
            distances=self.source_distance,
            min_dist=self.sdf_min_dist,
            select="poisson",
            smooth_normals=True,
        )
        self.src_in_t, self.src_out_t = as_tensor(self.src_in), as_tensor(self.src_out)
        # 等权衡量两个相对 L2 误差，保留电势方程原有的损失尺度。
        self.weights = torch.stack(
            (
                self.G.new_ones(()),
                self.G.norm().clamp_min(1e-15) / (self.e_m * self.dG_dn.norm()).clamp_min(1e-15),
            )
        )
        # Adam 每轮的界面权重和为原始面数 F，故边界每个点的平方权重为 F/N_D。
        self.boundary_weight = (len(self.mesh.faces) / len(self.bd_pts)) ** 0.5
        print(
            f"{self.molecule}: epsilon=({self.e_m:g}, {self.e_s:g}), kappa={self.kappa:g}, "
            f"T={self.T:g}, units={self.phi_units}, boundary={self.use_bound}"
        )
        print(
            f"Training sites={len(self.train_pts_t)}, validation sites={len(self.val_pts_t)}, "
            f"poles=({len(self.src_in_t)}, {len(self.src_out_t)}), cube half-width={self.cube.half:.6g} A"
        )
        offsets = ", ".join(f"{value:.4g}" for value in self.source_distance)
        print(
            f"Pole offset={offsets} A, clearance={self.sdf_min_dist:.4g} A, "
            f"faces={len(self.mesh_faces)}, fit faces={len(self.fit_mesh.faces)}"
        )

    def _validation_interface(self):
        x, n = balanced_validation_sites(self.mesh, self.seed)
        self.validation_outer = self._boundary_points()
        return x, n

    def _make_boundary_mesh(self):
        self.cube = Cube()
        if self.cube.distance(self.vertices).min() <= 0:
            raise ValueError("The molecular OFF must be enclosed by the APBS cube")
        self.boundary_charges = mdh_charges(self.pqr_file, self.atom_charges, self.kappa)

    def _boundary_points(self, seed=None):
        return self.cube.sites(self.n_bd, phase=0.83 if seed is None else seed / 1000)

    def _G_yukawa(self, pts):
        return exact_u_bg(
            pts, self.atom_coords, self.boundary_charges, self.alpha, self.kappa, e_s=self.e_s, eps=0.0
        )

    def _G(self, pts, normals):
        return G_dG_dn(pts, normals, self.atom_coords, self.atom_charges, self.alpha, e_m=self.e_m, eps=0.0)

    def _sample_training(self, seed):
        self.face_sampler = FaceSampler(self.mesh, device)
        self.train_pts_t, self.train_normals_t, _ = self.face_sampler.sample()
        self.G, self.dG_dn = self._G(self.train_pts_t, self.train_normals_t)
        self.bd_pts, self.u_bd = None, None
        if self.use_bound:
            self.bd_pts = as_tensor(self._boundary_points(seed + 1))
            self.u_bd = self._G_yukawa(self.bd_pts)

    @torch.no_grad()
    def _run_lstsq(self):
        inputs = (
            self.train_pts_t,
            self.train_normals_t,
            self.src_in_t,
            self.src_out_t,
            -self.G,
            -self.e_m * self.dG_dn,
        )
        opts = dict(
            kappa=self.kappa,
            e_m=self.e_m,
            e_s=self.e_s,
            weights=self.weights,
            use_bound=True,
            bd_pts=self.bd_pts,
            u_bd=self.u_bd,
            boundary_weight=self.boundary_weight,
        )
        n = len(self.src_out_t)
        count = n + len(self.src_in_t)
        if count <= 8000 and len(inputs[0]) * count <= 16000000:
            coeff = solve_lstsq(*inputs, lstsq_rcond=self.lstsq_rcond, **opts)
        else:
            coeff = solve_cholesky(*inputs, **opts)
        return coeff[:n], coeff[n:], self.src_in_t, self.src_out_t

    def _run_adam(self, params, growth_budget):
        targets = -self.G, -self.e_m * self.dG_dn, -self.G_val, -self.e_m * self.dG_val
        batch_size = max(1, min(self.batch_size, 4194304 // max(len(params[0]), len(params[1]))))

        # 极浅的源层用双精度计算近奇异核的中心梯度。
        fast = True if self.adam_fast == "mixed" and self.sdf_min_dist < 1e-4 else self.adam_fast
        memory_options = {
            "pair_limit": self.adam_pair_limit,
            "adam_fast": fast,
            "adam_cache_mb": self.adam_cache_mb,
        }
        opt = MemoryAdamProblem(
            self.vertices,
            self.mesh_faces,
            targets[0],
            targets[1],
            self.val_pts_t,
            self.val_normals_t,
            targets[2],
            targets[3],
            *params,
            self.kappa,
            e_m=self.e_m,
            e_s=self.e_s,
            weights=self.weights,
            query=self.query,
            device=device,
            batch_size=batch_size,
            **memory_options,
            use_bound=True,
            bd_pts=self.bd_pts,
            u_bd=self.u_bd,
            val_bd_pts=self.val_bd_pts,
            val_u_bd=self.val_u_bd,
            boundary_weight=self.boundary_weight,
        )

        opt.base_faces = len(self.mesh.faces)
        opt.compact_boundary = self.compact_boundary
        opt.fit_gpu_mb = self.fit_gpu_mb
        opt.fit_mesh = self.fit_mesh
        params = opt.fit_adam(
            self.epochs,
            self.mesh,
            self.atom_coords,
            self.atom_charges,
            self.alpha,
            lr=self.lr,
            batch=self.batch_size,
            sdf_min_dist=self.sdf_min_dist,
            seed=self.seed,
            max_sources=self.max_sources,
            add_per_side=self.adam_add_per_side,
            settle_epochs=self.settle_epochs,
            l1_relative=self.l1_relative,
            center_lr=self.center_lr,
            growth_budget=growth_budget,
        )
        return params

    def _prepare_linear(self):
        """背景最小二乘、近场层、冗余筛除和初始界面修正。"""
        print("Fitting initial coefficients...", flush=True)
        state = self._run_lstsq()
        # 先解光滑背景，再拟合近界面的顶点源层和按残差选取的细源层。
        room = self.max_sources - len(state[2]) - len(state[3])
        layer = min(self.layer_sites, room // 2)
        problem = SimpleNamespace(
            em=self.e_m,
            es=self.e_s,
            kappa=self.kappa,
            query=self.query,
            use_bound=self.use_bound,
            bd_pts=self.bd_pts,
            u_bd=self.u_bd,
            boundary_weight=self.boundary_weight,
            compact_boundary=self.compact_boundary,
            fit_gpu_mb=self.fit_gpu_mb,
            source_pitch=self.source_pitch,
            base_faces=len(self.mesh.faces),
        )
        if layer > 0:
            layered = fit_flux_sources(
                problem,
                self.fit_mesh,
                state,
                self.atom_coords,
                self.atom_charges,
                self.alpha,
                self.sdf_min_dist,
                0,
                self.seed,
                add_per_side=layer,
            )
            if layered is not None:
                state = layered
                # 在完整初始支撑上联合解两个跳跃方程，再从这一系数向量启动 Adam。
                joint = fit_flux_sources(
                    problem,
                    self.fit_mesh,
                    state,
                    self.atom_coords,
                    self.atom_charges,
                    self.alpha,
                    self.sdf_min_dist,
                    2,
                    self.seed + 1,
                    fixed_support=True,
                )
                if joint is not None:
                    state = joint
        # 先压缩高相关的源，用目标列数的余量驱动后续增广。
        state = prune_redundant_sources(
            self.fit_mesh,
            state,
            self.kappa,
            self.e_m,
            self.e_s,
            float(self.weights[1]),
            self.initial_screen_fraction,
            self.seed + 1,
        )
        screened = len(state[2]) + len(state[3])
        full_fine = min(
            round(self.initial_refine_fraction * self.layer_sites), max(0, self.max_sources - screened) // 3
        )
        self.growth_target = min(self.max_sources, round(1.025 * (screened + 3 * full_fine)))
        fine = full_fine // 3
        if fine:
            # 把有限的初始名额留给两类残差：先每侧最多 fine 个，再给剩余通量峰最多 fine 个内源。
            for stage in (2, 3):
                refined = fit_flux_sources(
                    problem,
                    self.fit_mesh,
                    state,
                    self.atom_coords,
                    self.atom_charges,
                    self.alpha,
                    self.sdf_min_dist,
                    stage,
                    self.seed + stage,
                    add_per_side=fine,
                )
                if refined is not None:
                    state = refined
        self.initial_source_in, self.initial_source_out = len(state[2]), len(state[3])
        return state, problem

    def fit_linear(self):
        state, problem = self._prepare_linear()
        initial = self.initial_source_in + self.initial_source_out
        budget = max(0, self.growth_target - initial) + round(0.04 * initial)
        self.adam_add_per_side = math.ceil(budget / (3 * MAX_EVENTS))
        state = self._run_adam(state, growth_budget=budget)
        # 在 Adam 保留的支撑上做一次无 L1 的系数重拟合。
        refit = fit_flux_sources(
            problem,
            self.fit_mesh,
            state,
            self.atom_coords,
            self.atom_charges,
            self.alpha,
            self.sdf_min_dist,
            2,
            self.seed + self.epochs + 2,
            fixed_support=True,
            balanced_surface_refit=True,
        )
        return refit if refit is not None else state

    def run(self, started):
        """The LPB solution and NPB predictor are one and the same checkpoint."""
        cm, cs, si, so = self.fit_linear()
        torch.cuda.synchronize()
        np.savez_compressed(
            self.output_dir / "Adam_linear.npz",
            vertices=self.vertices,
            faces=self.mesh_faces,
            cm=as_numpy(cm),
            cs=as_numpy(cs),
            si=as_numpy(si),
            so=as_numpy(so),
            seed=self.seed,
            case=self.yaml_file.stem,
            mesh_hash=self.mesh_sha256,
            pqr_hash=digest(self.pqr_file),
            clearance=self.sdf_min_dist,
            offset=self.source_distance[0],
            linear_seconds=time.perf_counter() - started,
            epochs=self.epochs,
        )
