"""
Adam solver for Laplace/Yukawa Trefftz sources.
完整参数向量统一按如下顺序排列：
    [c_m, c_s, src_out.ravel(C), src_in.ravel(C)]
其中：
    c_m      : 内部区域 Laplace 基函数系数，长度 nm
    c_s      : 外部区域 Yukawa 基函数系数，长度 ns
    src_out  : Laplace 基函数源点，位于界面外部，shape=(nm, 3)
    src_in   : Yukawa 基函数源点，位于界面内部，shape=(ns, 3)
"""
import math
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from utils.basis import (
    zero_adam_state_rows,
    as_tensor,
    Basis_Model_Opt,
    MeshSDFQuery,
    G_dG_dn,
    FaceSampler,
    lasso_prune,
    fit_flux_sources,
)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
MAX_EVENTS = 5
STALL_TOL = 0.06
FINAL_LR_FACTOR = 0.02


def mesh_source_limit(mesh):
    """从原始分子面片数计算活动源上限，源数取整数。"""
    return max(len(mesh.faces) // 2, 40000)


def cosine_lr_factor(epoch, epochs):
    if epochs <= 1:
        return 1.0
    phase = (epoch - 1) / (epochs - 1)
    return FINAL_LR_FACTOR + (1 - FINAL_LR_FACTOR) * (1 + math.cos(math.pi * phase)) / 2


def relative_drift(losses, duration):
    """使用同一保护期的前、后半段均值。损失剧增不应解释为停滞。"""
    recent = np.asarray(losses[-duration:], dtype=np.float64)
    if len(recent) < duration or not np.isfinite(recent).all():
        return math.inf
    a, b = np.split(recent, 2)
    return float(abs(b.mean() - a.mean()) / max(a.mean(), 1e-30))


class TrefftzAdamProblem:
    # 在线性预测中更新齐次极点与系数。管理采样、源位置净距、加源和稀疏化；增减列时同步维护 Adam 动量。
    def __init__(
        self,
        vertices,
        mesh_faces,
        train_rhs_phi,
        train_rhs_flux,
        val_pts,
        val_normals,
        val_rhs_phi,
        val_rhs_flux,
        c_m,
        c_s,
        src_in,
        src_out,
        kappa,
        e_m=2.0,
        e_s=80.0,
        weights=(1.0, 1.0),
        batch_size=512,
        query=None,
        device=None,
        use_bound=None,
        bd_pts=None,
        u_bd=None,
        val_bd_pts=None,
        val_u_bd=None,
        boundary_weight=1.0,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.vertices = as_tensor(vertices, dtype=float, device=self.device).unsqueeze(0)
        self.mesh_faces = as_tensor(mesh_faces, dtype=torch.long, device=self.device)
        self.train_rhs_phi = as_tensor(train_rhs_phi, dtype=torch.float64, device=self.device)
        self.train_rhs_flux = as_tensor(train_rhs_flux, dtype=torch.float64, device=self.device)
        self.val_pts = as_tensor(val_pts, dtype=torch.float64, device=self.device)
        self.val_normals = as_tensor(val_normals, dtype=torch.float64, device=self.device)
        self.val_rhs_phi = as_tensor(val_rhs_phi, dtype=torch.float64, device=self.device)
        self.val_rhs_flux = as_tensor(val_rhs_flux, dtype=torch.float64, device=self.device)

        # 参数初始化
        self.c_m = as_tensor(c_m, dtype=torch.float64, device=self.device)
        self.c_s = as_tensor(c_s, dtype=torch.float64, device=self.device)
        self.src_in = as_tensor(src_in, dtype=torch.float64, device=self.device)
        self.src_out = as_tensor(src_out, dtype=torch.float64, device=self.device)
        self.weights = as_tensor(weights, dtype=torch.float64, device=self.device)
        self.boundary_weight = boundary_weight
        self.use_bound = use_bound
        self.bd_pts, self.u_bd = as_tensor(bd_pts, device=device), as_tensor(u_bd, device=device)
        self.val_bd_pts, self.val_u_bd = as_tensor(val_bd_pts, device=device), as_tensor(
            val_u_bd, device=device
        )
        if use_bound:
            if bd_pts is None or u_bd is None:
                raise ValueError("use_bound=True 时必须同时提供 bd_pts 和 u_bd")
            if val_bd_pts is None:
                self.val_bd_pts, self.val_u_bd = self.bd_pts, self.u_bd
        # 模型初始化
        self.model = Basis_Model_Opt(
            c_m=self.c_m,
            c_s=self.c_s,
            src_in=self.src_in,
            src_out=self.src_out,
            e_m=e_m,
            e_s=e_s,
            kappa=kappa,
            batch_size=batch_size,
        ).to(self.device)
        self.query = MeshSDFQuery(vertices, mesh_faces) if query is None else query
        self.nm, self.ns = len(self.c_m), len(self.c_s)
        self.kappa, self.em, self.es = float(kappa), float(e_m), float(e_s)
        self.batch_size = int(batch_size)

    # 将模型参数返回
    def _model_result(self):
        return tuple(
            p.detach().clone()
            for p in (self.model.c_m, self.model.c_s, self.model.center_in, self.model.center_out)
        )

    # 同一侧的系数、中心及 Adam 逐行状态使用相同的行映射。
    @torch.no_grad()
    def _resize_basis_side(
        self,
        model,
        optimizer,
        coeff_name,
        center_name,
        *,
        keep=None,
        extra_centers=None,
        preserve_state=True,
    ):
        """在新增或筛除一侧极点后同步替换系数、坐标和优化器状态，避免旧动量错配到新的源行。"""
        coeff, center = getattr(model, coeff_name), getattr(model, center_name)
        if keep is None:
            if not len(extra_centers):
                return
            extra_centers = extra_centers.detach().to(center)
            extra_coeffs = coeff.new_zeros((len(extra_centers), *coeff.shape[1:]))
        elif len(keep) == len(coeff):
            return

        for name, old in ((coeff_name, coeff), (center_name, center)):
            if keep is None:
                extra = extra_centers if name == center_name else extra_coeffs
                data = torch.cat((old, extra), dim=0)
            else:
                data = old.index_select(0, keep)
            new = nn.Parameter(data, requires_grad=old.requires_grad)
            setattr(model, name, new)
            for group in optimizer.param_groups:
                group["params"] = [new if p is old else p for p in group["params"]]
            state = optimizer.state.pop(old, None)
            if state and preserve_state:
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if key in state:
                        buf = state[key]
                        if keep is None:
                            state[key] = torch.cat((buf, buf.new_zeros(extra.shape)), dim=0)
                        else:
                            state[key] = buf.index_select(0, keep)
                optimizer.state[new] = state  # 保留该参数的 step

        self.nm, self.ns = len(model.c_m), len(model.c_s)
        self.c_m, self.c_s = model.c_m.detach(), model.c_s.detach()
        self.src_in, self.src_out = model.center_in.detach(), model.center_out.detach()

    def expand_basis_optimizer(self, model, optimizer, si_add, so_add, preserve_state=True):
        self._resize_basis_side(
            model, optimizer, "c_s", "center_in", extra_centers=si_add, preserve_state=preserve_state
        )
        self._resize_basis_side(
            model, optimizer, "c_m", "center_out", extra_centers=so_add, preserve_state=preserve_state
        )

    # 执行基函数的删除操作, 内源点对应 c_s，外源点对应 c_m
    @torch.no_grad()
    def _prune_basis(self, optimizer, dis_in, dis_out, train, batch_ids, bd, protected, residual_rms):
        # 用源到表面的最近距离估计单个基对值和通量的最大贡献，避免按系数绝对值误删浅层源。
        """按小批配点上的场贡献和工作集 Lasso 筛除弱列；新源在保护期内继续参与训练。"""
        candidates = []
        for coeff, dist, eps, k, recent in (
            (self.model.c_m, dis_out, self.em, 0.0, protected[0]),
            (self.model.c_s, dis_in, self.es, self.kappa, protected[1]),
        ):
            eligible = len(coeff) - recent
            depth = dist[:eligible].to(coeff).clamp_min(1e-12)
            amplitude = coeff[:eligible].abs() * torch.exp(-k * depth) / (4 * math.pi * depth)
            impact = amplitude * torch.hypot(
                self.weights[0], self.weights[1] * eps * (k + depth.reciprocal())
            )
            width = min(getattr(self, "lasso_width", 24), eligible, len(coeff) - 1, len(batch_ids))
            ids = impact.topk(width, largest=False).indices
            candidates.append(ids[impact[ids] <= 0.5 * residual_rms])
        cm, cs = lasso_prune(
            *(v[batch_ids] for v in train),
            self.model,
            self.weights,
            self.kappa,
            self.em,
            self.es,
            indices=candidates,
            **bd,
        )
        keep_rows = []
        for coeff, chosen in zip((cm, cs), candidates):
            mask = torch.ones_like(coeff, dtype=torch.bool)
            mask[chosen] = coeff[chosen] != 0
            keep_rows.append(mask.nonzero().flatten())
        keep_m, keep_s = keep_rows
        if len(keep_m) + len(keep_s) == self.nm + self.ns or not len(keep_m) or not len(keep_s):
            return dis_in, dis_out
        for name, center, keep, c in (("c_m", "center_out", keep_m, cm), ("c_s", "center_in", keep_s, cs)):
            param = getattr(self.model, name)
            zero_adam_state_rows(optimizer, param, c != param)
            param.copy_(c)
            self._resize_basis_side(self.model, optimizer, name, center, keep=keep)
        return dis_in[keep_s.to(dis_in.device)], dis_out[keep_m.to(dis_out.device)]

    def _initial_distances(self, src_in, src_out, min_dist):
        result = []
        for centers, inside in ((src_in, True), (src_out, False)):
            ok, distances = self.query.valid(centers.reshape(-1, 3), inside, min_dist)
            if not ok.all().item():
                raise ValueError(f"Adam initial sources violate the SDF constraint: {int((~ok).sum())}")
            result.append(distances)
        return result

    @torch.no_grad()
    def _validation_losses(self, vertex_weights, boundary_ratio, l1_weights):
        """固定验证点上的均方损失。面积权重和外边界相对份额与本轮训练一致。"""
        phi, flux = self.model(self.val_pts, self.val_normals)

        def weighted_mean(residual):
            values = residual.square()
            return values.mean() if vertex_weights is None else torch.dot(vertex_weights, values)

        iu = weighted_mean(self.weights[0] * (phi - self.val_rhs_phi))
        id_ = weighted_mean(self.weights[1] * (flux - self.val_rhs_flux))
        d2 = iu.new_zeros(())
        if self.use_bound and len(self.val_bd_pts):
            d2 = (
                boundary_ratio
                * self.boundary_weight**2
                * self._boundary_loss(self.val_bd_pts, self.val_u_bd, is_mean=True)
            )
        l1 = l1_weights[0] * self.model.c_m.abs().sum() + l1_weights[1] * self.model.c_s.abs().sum()
        return torch.stack((iu, id_, d2, l1, iu + id_ + d2 + l1)).tolist()

    def fit_adam(
        self,
        n_epochs,
        mesh,
        atom_coords,
        atom_charges,
        alpha,
        lr=1e-2,
        batch=10000,
        sdf_min_dist=0.2,
        seed=2026,
        max_sources=None,
        add_per_side=500,
        settle_epochs=60,
        l1_relative=1e-6,
        center_lr=None,
        growth_budget=None,
    ):
        """一次 epoch 遍历当前逐面采样点；一次 step 对应一个小批量的 Adam 更新。
        在一次完整的保护期内使用逐轮训练损失相对变化触发加基。
        两侧删基比例和变异系数仅记录，不参与决策。
        """
        if n_epochs < 0 or batch < 1 or settle_epochs < 1 or add_per_side < 0:
            raise ValueError("轮数和补源数须非负，批大小和补源间隔须为正")
        if l1_relative < 0:
            raise ValueError("L1 强度须非负")
        if max_sources is None:
            max_sources = mesh_source_limit(mesh)
        if self.nm + self.ns > max_sources:
            raise ValueError("初始内外源数之和超过 max_sources")
        if growth_budget is not None and (
            not isinstance(growth_budget, (int, np.integer)) or growth_budget < 0
        ):
            raise ValueError("Adam 累计新增预算须为非负整数")
        sampler = FaceSampler(mesh, self.device)
        areas = self.train_rhs_phi.new_tensor(mesh.area_faces / mesh.area_faces.mean())
        extra = None
        n_bd = len(self.bd_pts) if self.use_bound else 0
        # 同一套权重用于所有 Adam 步和平台判断。两侧系数分别按初始量级设置学习率。
        center_lr = lr if center_lr is None else center_lr
        if not math.isfinite(center_lr) or center_lr < 0:
            raise ValueError("源点坐标学习率须为有限非负数")
        optimizer = optim.Adam(
            [
                {"params": [c], "lr": lr * max(float(c.detach().abs().median()), 1.0 / 7000)}
                for c in (self.model.c_m, self.model.c_s)
            ]
            + [{"params": [self.model.center_in, self.model.center_out], "lr": center_lr}]
        )
        dis_in, dis_out = self._initial_distances(self.model.center_in, self.model.center_out, sdf_min_dist)
        if settle_epochs < 2 or settle_epochs % 2:
            raise ValueError("停滞判据要求保护期为正偶数")
        attempts = 0
        losses = []
        # 无量纲 L1 强度；两侧按各自初始系数规模归一化，批次大小不会改变惩罚比例。
        coeffs = (self.model.c_m, self.model.c_s)
        rhs_power = (self.weights[0] * self.train_rhs_phi).square().mean() + (
            self.weights[1] * self.train_rhs_flux
        ).square().mean()
        l1_weights = [
            l1_relative * rhs_power / (2 * c.detach().abs().sum().clamp_min(1e-15))
            if c.detach().abs().sum() > 0
            else 0.0
            for c in coeffs
        ]
        initial_rates = [group["lr"] for group in optimizer.param_groups]
        self.adam_steps = 0
        # 累计补源预算按 Adam 初值计算，Lasso 删除的行不返还预算。
        self.growth_budget = growth_budget

        self.total_added = 0
        final_quota_offered = False
        self.growth_epochs = []
        self.total_pruned = 0
        protected = (0, 0)  # 新追加的行在各侧数组末尾；先让新源完整训练 settle_epochs 轮。
        for epoch in range(1, n_epochs + 1):
            if self.growth_epochs and epoch - self.growth_epochs[-1] > settle_epochs:
                protected = (0, 0)
            factor = cosine_lr_factor(epoch, n_epochs)
            for group, initial in zip(optimizer.param_groups, initial_rates):
                group["lr"] = initial * factor
            pts, normals, face_ids = sampler.sample(extra, stratify=True)
            face_weights = areas[face_ids] / torch.bincount(face_ids, minlength=len(areas))[face_ids]
            g, dg = G_dG_dn(pts, normals, atom_coords, atom_charges, alpha, e_m=self.em)
            rhs_phi, rhs_flux = -g, -self.em * dg
            train = (pts, normals, rhs_phi, rhs_flux)
            n_face = len(sampler.ids)
            scales = torch.stack([v[:n_face].square().mean() for v in train[2:]]).clamp_min(1e-30).rsqrt()
            scores = torch.empty_like(g)
            order = torch.randperm(len(pts), device=self.device)
            order_bd = torch.randperm(n_bd, device=self.device)
            n_batches = math.ceil(len(pts) / batch)
            loss_sum = pts.new_zeros(())
            old_si = self.model.center_in.detach().clone()
            old_so = self.model.center_out.detach().clone()
            for j, ids in enumerate(order.split(batch)):
                bid = order_bd[j * n_bd // n_batches : (j + 1) * n_bd // n_batches]
                phi, flux = self.model(pts[ids], normals[ids])
                rp, rf = phi - rhs_phi[ids], flux - rhs_flux[ids]
                scores[ids] = torch.maximum(rp.detach().abs() * scales[0], rf.detach().abs() * scales[1])
                value_sq, flux_sq = (self.weights[0] * rp).square(), (self.weights[1] * rf).square()
                surface_loss = value_sq + flux_sq
                bd = {}
                boundary_loss = pts.new_zeros(())
                if len(bid):
                    bd = dict(
                        bd_pts=self.bd_pts[bid], u_bd=self.u_bd[bid], boundary_weight=self.boundary_weight
                    )
                    boundary_loss = self.boundary_weight**2 * self._boundary_loss(
                        bd["bd_pts"], bd["u_bd"]
                    )
                weighted = face_weights[ids] * surface_loss
                penalty_count = face_weights[ids].sum()
                measured = weighted.detach().sum()
                loss = weighted.sum() + boundary_loss
                # 平台统计采用面积积分，高误差面加密不会重复计算面权。
                loss_sum += measured + boundary_loss.detach()
                if l1_relative:
                    penalty = (
                        l1_weights[0] * self.model.c_m.abs().sum()
                        + l1_weights[1] * self.model.c_s.abs().sum()
                    )
                    loss = loss + penalty_count * penalty
                    loss_sum += penalty_count * penalty.detach()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                self.adam_steps += 1
                prune_due = self.adam_steps % 100 == 0
                if prune_due:
                    # 按约 25 轮检查每侧 2% 的列，短批或小模型仍沿用原下限。
                    self.lasso_width = min(
                        192, max(24, math.ceil(0.02 * min(self.ns, self.nm) / max(1, n_batches * 25 / 100)))
                    )
                if prune_due or j + 1 == n_batches:
                    _, info = self.repair_params_by_sdf(
                        self.model,
                        optimizer,
                        old_si,
                        old_so,
                        sdf_min_dist=sdf_min_dist,
                        old_dis_in=dis_in,
                        old_dis_out=dis_out,
                    )
                    dis_in, dis_out = info["in_dis"], info["out_dis"]
                    if prune_due:
                        count_before = self.ns + self.nm
                        dis_in, dis_out = self._prune_basis(
                            optimizer,
                            dis_in,
                            dis_out,
                            train,
                            ids,
                            bd,
                            protected,
                            surface_loss.detach().mean().sqrt(),
                        )
                        self.total_pruned += count_before - self.ns - self.nm
                        old_si = self.model.center_in.detach().clone()
                        old_so = self.model.center_out.detach().clone()

            extra = sampler.high_error_faces(face_ids, scores)
            train_loss = float(loss_sum) / n_face
            losses.append(train_loss)
            # 联合残差层各补一份，独立的通量层再补一份内源。
            quota_unit = 3
            count = min(add_per_side, (max_sources - self.nm - self.ns) // quota_unit)
            if self.growth_budget is not None:
                count = min(count, (self.growth_budget - self.total_added) // quota_unit)
            # 最终留足一个保护期。由剩余容量、累计预算和最大批数限制规模。
            may_grow = (
                count > 0
                and not final_quota_offered
                and attempts < MAX_EVENTS
                and epoch <= n_epochs - settle_epochs
                and len(losses) >= settle_epochs
            )
            grew = False
            drift = relative_drift(losses, settle_epochs) if may_grow else math.inf
            if drift <= STALL_TOL:
                attempts += 1
                print(f"Stall attempt {attempts} at epoch {epoch}: relative drift={drift:.6f}", flush=True)
                # 最后一批名额全部交给几何筛选后，不为被拒的零星候选再做全局拟合。
                final_quota_offered = (
                    self.growth_budget is not None
                    and count == (self.growth_budget - self.total_added) // quota_unit
                )
                # 只在平台期联合拟合一次。新增源严格限量，已有中心继续使用原有 Adam 状态。
                proposal = fit_flux_sources(
                    self,
                    getattr(self, "fit_mesh", mesh),
                    self._model_result(),
                    atom_coords,
                    atom_charges,
                    alpha,
                    sdf_min_dist,
                    2,
                    seed + epoch,
                    add_per_side=count,
                )
                if proposal is not None:
                    # 两侧先按联合残差选点，再按通量补内源，沿用原初始化中的非对称分配。
                    remaining = 2 * count - (len(proposal[2]) - self.ns)
                    if remaining > 0:
                        flux = fit_flux_sources(
                            self,
                            getattr(self, "fit_mesh", mesh),
                            proposal,
                            atom_coords,
                            atom_charges,
                            alpha,
                            sdf_min_dist,
                            3,
                            seed + epoch + 1,
                            add_per_side=remaining,
                        )
                        if flux is not None:
                            proposal = flux
                if proposal is not None:
                    cm, cs, si, so = proposal
                    si_add, so_add = si[self.ns :], so[self.nm :]
                    grew = len(si_add) + len(so_add) > 0
                    if grew:
                        self.expand_basis_optimizer(self.model, optimizer, si_add, so_add)
                        with torch.no_grad():
                            for param, new in ((self.model.c_m, cm), (self.model.c_s, cs)):
                                zero_adam_state_rows(optimizer, param, param != new)
                                param.copy_(new)
                if grew:
                    self.total_added += len(si_add) + len(so_add)
                    protected = (len(so_add), len(si_add))
                    _, di = self.query.valid(si_add, True, sdf_min_dist)
                    _, do = self.query.valid(so_add, False, sdf_min_dist)
                    dis_in, dis_out = torch.cat((dis_in, di)), torch.cat((dis_out, do))
                    self.growth_epochs.append(epoch)
                    print(
                        f"Epoch {epoch} plateau, new poles inside +{len(si_add)}, outside +{len(so_add)}",
                        flush=True,
                    )
                losses.clear()
            report = epoch % 10 == 0 or epoch == n_epochs
            if report:
                val = self._validation_losses(None, n_bd / n_face, l1_weights)
                print(f"validation loss={float(val[-1]):.5g}", end=" ")
                print(
                    f"[Adam {epoch:4d}/{n_epochs}] train_loss={train_loss:.4e}, "
                    f"inside={self.ns}, outside={self.nm}, pruned={self.total_pruned}",
                    flush=True,
                )
        return self._model_result()
