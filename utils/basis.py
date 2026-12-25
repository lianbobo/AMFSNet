"""基本解与界面配点的通用数值实现。内侧以分子外的 Laplace 极点表示反应势，外侧以分子内的 Yukawa 极点表示齐次场。本模块同时负责有符号距离筛选、带权最小二乘、稀疏化及解析法向导数。"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import math
import gc
import torch
import torch.nn as nn
import numpy as np
import trimesh

from torch.linalg import lstsq
from scipy.spatial import cKDTree

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float64)


def seed_torch(seed=0):
    """设置随机数种子, 保证实验可重复"""
    import random

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # 为CPU设置随机种子,保证实验的可重复性
    torch.cuda.manual_seed(seed)  # 为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # 为所有的GPU设置种子
    torch.backends.cudnn.benchmark = False


def balanced_validation_sites(mesh, training_seed):
    """Each face contributes an interior point, each vertex a distinct nearby point."""
    faces = np.asarray(mesh.faces)
    # Use a separate stream for validation without changing the training sampler.
    seed = 820261214 + 2 * (int(training_seed) - 2026)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(faces))
    vertices, first = np.unique(faces[order].ravel(), return_index=True)
    if len(vertices) != len(mesh.vertices):
        raise ValueError("OFF 中存在未使用顶点，请先检查三角面连接关系")
    ids = np.r_[np.arange(len(faces)), order[first // 3]]
    bary = rng.dirichlet([1.0, 1.0, 1.0], len(ids))
    bary[len(faces) :] *= 0.04
    bary[len(faces) + np.arange(len(first)), first % 3] += 0.96
    x = np.einsum("ij,ijk->ik", bary, mesh.triangles[ids])
    n = np.einsum("ij,ijk->ik", bary, mesh.vertex_normals[faces[ids]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    n[(n * mesh.face_normals[ids]).sum(1) < 0] *= -1.0
    if cKDTree(mesh.vertices).query(x)[0].min() <= 1e-8:
        raise ValueError("验证点过于接近测试顶点")
    return x, n


def as_numpy(value, dtype=np.float64):
    """数据转换为指定类型的numpy数组"""
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def as_tensor(value, device=device, dtype=torch.float64):
    """数据转换为指定类型的torch张量"""
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        value = torch.tensor(value, dtype=dtype, device=device)
        return value
    return value.to(device=device, dtype=dtype)


def G_dG_dn(pts, normals, atom_coords, atom_charges, alpha, e_m=2, eps=1e-8):
    """按原子叠加介质内的库仑奇异势 G 及其沿给定分子外法向的导数，用作界面两个跳量的已知项。"""
    batch_size = max(1, min(4096, 2097152 // max(1, len(atom_coords))))
    n = pts.shape[0]
    scale = alpha / (4 * torch.pi * e_m)
    G = torch.empty(n, dtype=pts.dtype, device=pts.device)
    dG_dn = torch.empty_like(G)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x, nrm = pts[start:end], normals[start:end]
        dists = torch.cdist(x, atom_coords)
        dists.clamp_min_(eps)

        # 直接计算 (x - atom) · normal，避免构造 grad_G。
        proj = (x * nrm).sum(1, keepdim=True) - nrm @ atom_coords.T

        inv_r = 1 / dists
        G[start:end] = scale * (inv_r @ atom_charges)  # G = scale1 * sum(q / r)

        # dG/dn = -scale1 * sum(q * proj / r^3)
        proj.mul_(inv_r)  # 原地复用 proj 和 inv_r，避免额外生成 inv_r**3
        inv_r.square_()
        proj.mul_(inv_r)
        dG_dn[start:end] = -scale * (proj @ atom_charges)
        del proj, inv_r
    return G, dG_dn


def exact_u_bg(pts, atom_coords, atom_charges, alpha, kappa, e_s=80, eps=1e-8):
    """对给定电荷叠加屏蔽库仑势。传入原始或半径校正后的电荷，分别得到线性点电荷或非线性盒面 MDH 边值。"""
    batch_size = 1024
    n = pts.shape[0]
    scale = alpha / (4 * torch.pi * e_s)
    U_bg = torch.empty(n, dtype=pts.dtype, device=pts.device)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        diff = pts[start:end, None, :] - atom_coords[None, :, :]
        dists = torch.linalg.vector_norm(diff, dim=2)
        dists.clamp_min_(eps)
        del diff
        inv_r = 1 / dists
        # U_bg = scale2 * sum(q * exp(-kappa*r) / r)
        dists.mul_(-kappa).exp_().mul_(inv_r)
        U_bg[start:end] = scale * (dists @ atom_charges)
        del dists, inv_r
    return U_bg


def sample_interface_points(mesh, query, n, random=False, seed=0, smooth_normals=True):
    """在 OFF 上取得面内配点或确定性配点。随机模式从三角面按面积采样，并在所属面上插值法向。"""
    if random:  # 在表面上均匀随机采样
        pts, face_indices = trimesh.sample.sample_surface_even(mesh, n, seed=seed)
        normals = surface_normals_at_points(mesh, pts, face_indices, smooth_normals=smooth_normals)
    else:  # 直接返回三角网格顶点和法相
        pts = mesh.vertices
        normals = mesh.vertex_normals
    # 确保法向归一化
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norm, 1e-12)
    pts = as_numpy(pts, dtype=np.float64)
    normals = as_numpy(normals, dtype=np.float64)
    normals = orient_normals_outward(pts, normals, query)
    return pts, normals


def orient_normals_outward(pts, normals, query):
    """保证法向始终由内朝外"""
    probe = pts + 1e-3 * normals
    _, inside = query.distance_inside(probe)
    inside = as_numpy(inside, dtype=bool)
    oriented = normals.copy()
    oriented[inside] *= -1.0
    return oriented


def surface_normals_at_points(mesh, pts, face_indices, smooth_normals=True):
    """在所属三角面内求值法向。平滑模式插值顶点法向并归一化，平面模式采用三角面的外法向。"""
    if not smooth_normals:
        return mesh.face_normals[face_indices]
    faces = mesh.faces[face_indices]
    triangles = mesh.vertices[faces]
    bary = trimesh.triangles.points_to_barycentric(triangles, pts)
    vertex_normals = mesh.vertex_normals[faces]
    normals = np.einsum("ij,ijk->ik", bary, vertex_normals)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norm, 1e-12)
    return normals


class FaceSampler:
    """每面均匀采一点。高误差面补两点，可选三个等面积子面各采一点。"""

    def __init__(self, mesh, device=device):
        faces = as_tensor(mesh.faces, dtype=torch.long, device=device)
        self.triangles = as_tensor(mesh.vertices, device=device)[faces]
        self.normals = as_tensor(mesh.vertex_normals, device=device)[faces]
        self.face_normals = as_tensor(mesh.face_normals, device=device)
        self.ids = torch.arange(len(faces), device=device)

    def sample(self, extra=None, stratify=False):
        ids = self.ids if extra is None else torch.cat((self.ids, extra, extra))
        uv = torch.rand(len(ids), 2, device=ids.device, dtype=self.triangles.dtype)
        uv = torch.where(uv.sum(1, keepdim=True) > 1, 1 - uv, uv)
        w = torch.cat((1 - uv.sum(1, keepdim=True), uv), dim=1)
        if extra is not None and len(extra) and stratify:
            # 高误差面按重心分成三个等面积子三角形，各取一点；首个点的边际分布仍均匀。
            start = len(self.ids)
            slot = torch.arange(len(extra), device=ids.device)
            rotation = torch.randint(3, (len(extra),), device=ids.device)
            for k, rows in enumerate((extra, start + slot, start + len(extra) + slot)):
                local = w[rows]
                bary = (local[:, :1] / 3).repeat(1, 3)
                bary[slot, (rotation + k + 1) % 3] += local[:, 1]
                bary[slot, (rotation + k + 2) % 3] += local[:, 2]
                w[rows] = bary
        elif extra is not None and len(extra):
            near = w[-len(extra) :]
            corners = torch.randint(3, (len(extra), 1), device=ids.device)
            near.mul_(0.2).scatter_add_(1, corners, near.new_full(corners.shape, 0.8))
        w = w[:, :, None]
        pts = (w * self.triangles[ids]).sum(1)
        n = (w * self.normals[ids]).sum(1)
        # 用已定向三角面的外法向校正插值方向，避免每轮对所有点做 SDF 查询。
        face_n = self.face_normals[ids]
        n = torch.where((n * face_n).sum(1, keepdim=True) < 0, -n, n)
        n = torch.where(n.norm(dim=1, keepdim=True) < 1e-12, face_n, n)
        return pts, torch.nn.functional.normalize(n, dim=1), ids

    def high_error_faces(self, ids, scores, min_score=0.0):
        """根据上轮每个三角面上累计的两种跳量残差，挑选下一轮需要增加面内配点的面。"""
        face_score = scores.new_zeros(len(self.ids))
        face_score.scatter_reduce_(0, ids, scores.detach(), reduce="amax")
        count = max(1, len(self.ids) // 10)
        top = face_score.topk(count).indices
        return top[face_score[top] > min_score]


def uniform_farthest_indices(points, count, seed=0):
    """最远点采样 (Poisson 风格), 保证空间均匀"""
    n = len(points)
    count = int(min(count, n))
    rng = np.random.default_rng(seed)
    chosen = np.empty(count, np.int64)
    d2 = np.full(n, np.inf)
    cur = int(rng.integers(n))  # 随机取一个点
    # 每次都在未选点中挑一个"离所有已选点尽可能远"的点，保证良好的空间覆盖性和均匀性
    for k in range(count):
        chosen[k] = cur
        p = points[cur]
        dd = np.sum((points - p) ** 2, axis=1)
        np.minimum(d2, dd, out=d2)
        d2[cur] = -1.0  # 要让已选点的值比任何未选点都小
        cur = int(np.argmax(d2))
    return chosen


def build_offset_sources(
    mesh,
    query,
    num_in=2000,
    num_out=2000,
    d_in=0.6,
    d_out=0.6,
    min_dist=0.2,
    candidate_mode="sample",
    select="poisson",
    candidate_factor=3.0,
    smooth_normals=True,
):
    """沿法线正反方向构建内部和外部初始单层源点"""
    count = math.ceil((num_in + num_out) * candidate_factor)
    if candidate_mode == "vertices":  # 直接用三角网格顶点和法向
        intf_pts, normals = sample_interface_points(mesh, query, count)
    else:  # 随机采取界面点
        intf_pts, normals = sample_interface_points(
            mesh, query, count, random=True, seed=0, smooth_normals=smooth_normals
        )

    # 随机打乱界面点索引，保证取出的点在空间上均匀分布
    n_intf = len(intf_pts)
    indices = np.random.permutation(n_intf)

    pts_in, pts_out = [], []  # 记录源点和对应的界面点
    batch_size = 5000
    for i in range(0, n_intf, batch_size):
        batch_idx = indices[i : i + batch_size]
        base_pts = intf_pts[batch_idx]
        base_norms = normals[batch_idx]  # 法向默认由内指向外

        cand_inside = base_pts - d_in * base_norms  # 沿法向反方向移动
        # 严格验证：必须真正在分子内部，且避免离边界很远但是也不能离边界很近
        dis_in, is_inside = query.distance_inside(cand_inside)
        dis_in = as_numpy(dis_in, dtype=np.float64)
        is_inside = as_numpy(is_inside, dtype=bool)

        mask_in = is_inside & (dis_in > min_dist)
        valid_in = cand_inside[mask_in]
        pts_in.append(valid_in)

        cand_outside = base_pts + d_out * base_norms  # 沿法向方向移动
        dis_out, is_inside_out = query.distance_inside(cand_outside)
        dis_out = as_numpy(dis_out, dtype=np.float64)
        is_inside_out = as_numpy(is_inside_out, dtype=bool)
        mask_out = (~is_inside_out) & (dis_out > min_dist)
        valid_out = cand_outside[mask_out]
        pts_out.append(valid_out)

    src_in_all = np.vstack(pts_in)
    src_out_all = np.vstack(pts_out)
    if select == "poisson":  # 最远点采样 (Poisson 风格), 保证空间均匀
        src_in = src_in_all[uniform_farthest_indices(src_in_all, num_in, 1)]
        src_out = src_out_all[uniform_farthest_indices(src_out_all, num_out, 11)]
    elif select == "all":
        src_in = src_in_all
        src_out = src_out_all
    else:
        # 这个是直接截断, 可能产生覆盖不均匀的情况
        src_in = src_in_all[:num_in]  # 区域内的源点，区域外的源点
        src_out = src_out_all[:num_out]
    if len(src_in) < num_in or len(src_out) < num_out:
        print(f"Candidates available inside {len(src_in)}/{num_in}, outside {len(src_out)}/{num_out}")
    return src_in, src_out


def build_layered_sources(
    mesh,
    query,
    num_in=1000,
    num_out=1000,
    distances=(0.3, 0.8, 1.5),
    min_dist=0.2,
    candidate_mode="sample",
    select="poisson",
    candidate_factor=3.0,
    smooth_normals=True,
):
    """调用build_offset_sources函数生成多层源点"""
    num_in_counts = [num_in // len(distances)] * len(distances)
    num_out_counts = [num_out // len(distances)] * len(distances)
    for i in range(num_in % len(distances)):
        num_in_counts[i] += 1
    for i in range(num_out % len(distances)):
        num_out_counts[i] += 1
    src_in, src_out = [], []
    for distance, count_in, count_out in zip(distances, num_in_counts, num_out_counts):
        si, so = build_offset_sources(
            mesh,
            query,
            num_in=count_in,
            num_out=count_out,
            d_in=distance,
            d_out=distance,
            min_dist=min_dist,
            candidate_mode=candidate_mode,
            select=select,
            candidate_factor=candidate_factor,
            smooth_normals=smooth_normals,
        )
        src_in.append(si)
        src_out.append(so)
    return np.concatenate(src_in), np.concatenate(src_out)


class MeshSDFQuery:
    """对原分子 OFF 执行点内外分类和距离查询，使候选极点、优化后的源及溶剂测试点始终落在所需区域。"""

    def __init__(self, vertices, faces, query_batch=5000):
        from ncollpyde import Volume

        self.device = torch.device("cpu")
        self.query_batch = int(query_batch)
        vertices = as_tensor(vertices, device=self.device, dtype=torch.float32)
        if vertices.ndim == 3 and vertices.shape[0] == 1:
            vertices = vertices[0]
        faces = as_tensor(faces, device=self.device, dtype=torch.long)
        verts_np = np.ascontiguousarray(vertices.detach().numpy(), dtype=np.float64)
        faces_np = np.ascontiguousarray(faces.detach().numpy(), dtype=np.uint32)
        self.volume = Volume(verts_np, faces_np)

    @torch.no_grad()
    def distance_inside(self, pts):
        pts = as_tensor(pts, dtype=torch.float32, device=self.device).contiguous()
        distances = torch.empty(len(pts), device=self.device, dtype=pts.dtype)
        inside = torch.empty(len(pts), device=self.device, dtype=torch.bool)
        for start in range(0, len(pts), self.query_batch):
            end = min(start + self.query_batch, len(pts))
            p = np.ascontiguousarray(pts[start:end].numpy(), dtype=np.float64)
            sdf = np.asarray(self.volume.distance(p, signed=True))
            distances[start:end] = torch.from_numpy(np.abs(sdf))
            inside[start:end] = torch.from_numpy(sdf < 0)
        return distances, inside

    @torch.no_grad()
    def valid(self, pts, want_inside, min_dist):
        dist, inside = self.distance_inside(pts)
        want = as_tensor(want_inside, device=self.device, dtype=torch.bool)
        # min_dist=0 时也不接受恰好位于表面上的点。
        valid = (inside == want) & (dist >= min_dist) & (dist > 0) & torch.isfinite(dist)
        return valid, dist.to(pts.dtype)


def zero_adam_state_rows(optimizer, param, row_mask):
    # 对被 SDF 回退/缩步的源点，清空 Adam 动量, 否则 Adam 下一步可能继续把点往非法区域推。
    """在Adam优化时, 如果源点经过二分缩放调整, 则对应的优化器参数也应进行修改"""
    if row_mask is None or not torch.any(row_mask):
        return
    state = optimizer.state.get(param, None)
    if state is None:
        return
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        if key in state and state[key] is not None:
            if state[key].ndim >= 2:
                state[key][row_mask] = 0
            else:
                state[key][row_mask.reshape(-1)] = 0


def compute_basis(pts, centers, normals=None, kappa=0.0, eps=1e-14):
    """计算 Laplace/Yukawa 基、法向导。
    基函数统一写成
        U(r) = exp(-kappa*r) / (4*pi*r)
    因此：
        kappa = 0  -> Laplace 基 1/(4*pi*r)
        kappa > 0  -> Yukawa 基 exp(-kappa*r)/(4*pi*r)
    """
    r = torch.cdist(pts, centers, p=2).clamp_min(eps)
    inv_r = r.reciprocal()
    u = inv_r / (4 * torch.pi)
    if kappa != 0.0:
        u = torch.exp(-kappa * r) * u
    if normals is None:
        return u, None
    q = (pts * normals).sum(dim=1, keepdim=True) - normals @ centers.T
    return u, -u * (kappa + inv_r) * inv_r * q


def compute_basis_chunked(
    pts, centers, coeff, normals=None, kappa=0.0, eps=1e-14, chunk_size=1024, center_chunk_size=10000
):
    """将基函数的计算统一到一个函数中, 通过Kappa参数控制, 同时分batch计算, 节省前向计算显存, 直接计算基函数表示的通量值"""
    coeff = as_tensor(coeff, dtype=pts.dtype, device=pts.device).reshape(-1)
    N, M = pts.shape[0], centers.shape[0]
    phi_total = pts.new_zeros(N)
    flux_total = pts.new_zeros(N) if normals is not None else None
    for i0 in range(0, N, chunk_size):
        i1 = min(i0 + chunk_size, N)
        pts_b = pts[i0:i1]  # [K, 3]
        normals_b = normals[i0:i1] if normals is not None else None  # [K, 3]

        phi_b = pts.new_zeros(i1 - i0)
        flux_b = pts.new_zeros(i1 - i0) if normals is not None else None
        for j0 in range(0, M, center_chunk_size):
            j1 = min(j0 + center_chunk_size, M)
            centers_b = centers[j0:j1]
            coeff_b = coeff[j0:j1]

            u, du_dn = compute_basis(pts_b, centers_b, normals_b, kappa=kappa, eps=eps)

            phi_b = phi_b + u @ coeff_b
            if normals is not None:
                flux_b = flux_b + du_dn @ coeff_b

        phi_total[i0:i1] = phi_b
        if normals is not None:
            flux_total[i0:i1] = flux_b
    return phi_total, flux_total


def compute_basis_batch(pts, centers, normals=None, kappa=0.0, eps=1e-14, chunk_size=1024):
    """将基函数的计算统一到一个函数中, 通过Kappa参数控制, 同时分batch计算, 节省显存"""
    pts = as_tensor(pts, dtype=torch.float64, device=device)
    centers = as_tensor(centers, dtype=pts.dtype, device=pts.device)
    N, M = pts.shape[0], centers.shape[0]
    # 预先在 CPU 上分配好结果矩阵的内存, 这样完整的 [N, M] 矩阵绝不会出现在 GPU 上
    U = torch.empty((N, M), dtype=pts.dtype)  # device=device
    if normals is not None:
        dU_dn = torch.empty((N, M), dtype=pts.dtype)
    else:
        dU_dn = None

    for i in range(0, N, chunk_size):
        end = min(i + chunk_size, N)
        pts_b = pts[i:end]
        # ---- 块内计算开始 (在 GPU 上运算) ----
        diff = pts_b[:, None, :] - centers[None, :, :]
        r = torch.sqrt(torch.sum(diff * diff, dim=-1)).clamp_min(eps)
        inv_r = 1.0 / r
        exp_kr = torch.exp(-kappa * r)
        U_b = exp_kr * inv_r / (4 * torch.pi)  # U = exp(-kappa*r)/(4*pi*r)
        # 计算完立刻转移到 CPU 的大矩阵中
        U[i:end] = U_b.cpu()
        if normals is not None:
            normals_b = normals[i:end]
            diff_dot_n = torch.sum(diff * normals_b[:, None, :], dim=-1)
            dU_dn_b = -U_b * (kappa + inv_r) * inv_r * diff_dot_n
            dU_dn[i:end] = dU_dn_b.cpu()
        # 释放局部变量的图/显存
        del pts_b, r, U_b
        if normals is not None:
            del normals_b, dU_dn_b
    return U, dU_dn


class Basis_Model_Opt(nn.Module):
    """将两侧齐次基的中心和系数保存为可训练张量。法向通量按内外介电常数加权，供 Adam 计算界面损失。"""

    def __init__(self, c_m, c_s, src_in, src_out, e_m, e_s, kappa, batch_size=512):
        super(Basis_Model_Opt, self).__init__()
        self.e_m, self.e_s, self.kappa = e_m, e_s, kappa
        self.c_m = nn.Parameter(c_m.detach().clone())
        self.c_s = nn.Parameter(c_s.detach().clone())
        self.center_in = nn.Parameter(src_in.detach().clone())
        self.center_out = nn.Parameter(src_out.detach().clone())
        self.batch_size = batch_size


def solve_lstsq(
    pts,
    normals,
    src_in,
    src_out,
    rhs_phi,
    rhs_flux,
    kappa,
    bd_pts=None,
    u_bd=None,
    e_m=2,
    e_s=80,
    lstsq_rcond=1e-12,
    weights=(1.0, 1.0),
    use_bound=None,
    boundary_weight=1.0,
    reg=1e-6,
):
    """求解 ||M c-b||² + reg²||c||²，正则作用于原始系数。"""
    pts, normals = as_tensor(pts, device=device), as_tensor(normals, device=device)
    src_in, src_out = as_tensor(src_in, device=device), as_tensor(src_out, device=device)
    rhs_phi, rhs_flux = as_tensor(rhs_phi, device=device), as_tensor(rhs_flux, device=device)
    U_in, dU_in = compute_basis_batch(pts, src_out, normals)
    U_out, dU_out = compute_basis_batch(pts, src_in, normals, kappa=kappa)

    eq1_left = torch.cat([U_in, -U_out], dim=1)
    eq2_left = torch.cat([e_m * dU_in, -e_s * dU_out], dim=1)

    weights = as_tensor(weights, device=eq1_left.device)
    M = torch.cat([weights[0] * eq1_left, weights[1] * eq2_left], dim=0).cpu()
    b = torch.cat([weights[0] * rhs_phi.cpu(), weights[1] * rhs_flux.cpu()], dim=0)

    if use_bound:  # 考虑边界方程
        if bd_pts is None or u_bd is None:
            raise ValueError("use_bound=True 时必须同时提供 bd_pts 和 u_bd")
        # 边界方程
        bd_pts, u_bd = as_tensor(bd_pts, device=M.device), as_tensor(u_bd, device=M.device)
        U_bd, _ = compute_basis_batch(bd_pts, src_in, kappa=kappa)
        zero_in = torch.zeros((bd_pts.shape[0], U_in.shape[1]), device=M.device, dtype=M.dtype)
        eq3_left = torch.cat([zero_in, U_bd], dim=1)
        M = torch.cat([M, boundary_weight * eq3_left])
        b = torch.cat([b, boundary_weight * u_bd])

    # 先增广原始系统，保证正则项为 reg²||c||²
    n_coeff = M.shape[1]
    if reg > 0:
        M = torch.cat([M, reg * torch.eye(n_coeff, dtype=M.dtype, device=M.device)])
        b = torch.cat([b, b.new_zeros(n_coeff)])

    # 对整个增广系统进行列缩放
    col_norms = torch.linalg.norm(M, dim=0) + 1e-30
    ls_result = lstsq(M / col_norms, b, rcond=lstsq_rcond, driver="gelsy")
    c_all = ls_result.solution / col_norms
    del M, b, eq1_left, eq2_left
    gc.collect()
    torch.cuda.empty_cache()
    return c_all.to(device)


def _cuda_workspace(dev):
    """剩余物理显存和 PyTorch 进程限额取较小值。旧版本的限额由实际分配兜底。"""
    free, total = torch.cuda.mem_get_info(dev)
    for api in (torch.cuda, getattr(torch.cuda, "memory", None)):
        getter = getattr(api, "get_per_process_memory_fraction", None)
        if callable(getter):
            limit = int(total * getter(dev))
            free = min(free, limit - torch.cuda.memory_allocated(dev))
            break
    return max(0, free)


def _cuda_allocation_error(exc):
    """只在 CUDA 内存不足时回退，维度错误、数值失败等仍按原逻辑处理。"""
    return isinstance(exc, torch.cuda.OutOfMemoryError) or any(
        text in str(exc)
        for text in (
            "CUDA out of memory",
            "CUDA error: out of memory",
            "CUSOLVER_STATUS_ALLOC_FAILED",
            "CUBLAS_STATUS_ALLOC_FAILED",
        )
    )


def _assemble_gram(
    gram_device,
    pts,
    normals,
    src_in,
    src_out,
    rhs_phi,
    rhs_flux,
    kappa,
    e_m,
    e_s,
    weights,
    batch_size,
    bd_pts,
    u_bd,
    use_bound,
    boundary_weight,
):
    """流式装配 H 和 b。分离函数作用域，避免分解时持有最后一批中间量。"""
    n = len(src_in) + len(src_out)
    if use_bound:
        bd_pts = bd_pts.to(pts.device)
    Gram = torch.zeros((n, n), dtype=pts.dtype, device=gram_device)
    b = torch.zeros(n, dtype=pts.dtype, device=gram_device)
    rhs_phi, rhs_flux = as_tensor(rhs_phi, device=Gram.device), as_tensor(rhs_flux, device=Gram.device)
    weights = as_tensor(weights, device=Gram.device)
    w1, w2 = weights[0], weights[1]
    # 每次更新后立即释放核矩阵；下一批和分解阶段都不再需要它们。
    for i in range(0, len(pts), batch_size):
        j = min(i + batch_size, len(pts))
        U_in, dU_in = compute_basis(pts[i:j], src_out, normals[i:j])
        U_out, dU_out = compute_basis(pts[i:j], src_in, normals[i:j], kappa=kappa)
        U_in, dU_in = U_in.to(Gram.device), dU_in.to(Gram.device)
        U_out, dU_out = U_out.to(Gram.device), dU_out.to(Gram.device)
        A1 = w1 * torch.cat([U_in, -U_out], dim=1)
        A2 = w2 * torch.cat([e_m * dU_in, -e_s * dU_out], dim=1)
        Gram.addmm_(A1.T, A1).addmm_(A2.T, A2)
        b.addmv_(A1.T, (w1 * rhs_phi[i:j])).addmv_(A2.T, (w2 * rhs_flux[i:j]))
        del A1, A2, U_in, dU_in, U_out, dU_out
    if use_bound:
        nm = len(src_out)
        for i in range(0, len(bd_pts), batch_size):
            u, _ = compute_basis(bd_pts[i : i + batch_size], src_in, kappa=kappa)
            a = boundary_weight * u.to(Gram.device)
            target = boundary_weight * u_bd[i : i + batch_size].to(Gram.device)
            Gram[nm:, nm:].addmm_(a.T, a)
            b[nm:].addmv_(a.T, target)
            del u, a, target
    return Gram, b


def _cholesky_step(Gram, rhs):
    """保持原 Cholesky 分解。显存紧张时用两次三角回代，避免复制第三张方阵。"""
    factor, info = torch.linalg.cholesky_ex(Gram)
    if info.item() != 0:
        return None  # 保留原来的非正定处理，交给 CG
    if not Gram.is_cuda:
        return torch.cholesky_solve(rhs[:, None], factor)[:, 0]
    if _cuda_workspace(Gram.device) >= Gram.numel() * Gram.element_size():
        try:
            return torch.cholesky_solve(rhs[:, None], factor)[:, 0]
        except RuntimeError as exc:
            if not _cuda_allocation_error(exc):
                raise
    # cholesky_solve 在部分 CUDA 版本中会再克隆一次 factor。
    # 这里复用列主序的 L 和转置视图，先解 Ly=b，再解 L^T x=y。
    print(f"Least squares n={len(rhs)}, reusing Cholesky factor in two triangular solves.", flush=True)
    y = torch.linalg.solve_triangular(factor, rhs[:, None], upper=False)
    return torch.linalg.solve_triangular(factor.T, y, upper=True)[:, 0]


def solve_cholesky(
    pts,
    normals,
    src_in,
    src_out,
    rhs_phi,
    rhs_flux,
    kappa,
    reg=1e-6,
    e_m=2,
    e_s=80,
    weights=(1.0, 1.0),
    maxiter=1000,
    tol=1e-9,
    batch_size=1024,
    bd_pts=None,
    u_bd=None,
    use_bound=None,
    boundary_weight=1.0,
):
    """分块构建法方程，求解 ||M c-b||² + reg²||c||²。"""
    pts, normals = as_tensor(pts, device=device), as_tensor(normals, device=device)
    src_in, src_out = as_tensor(src_in, device=device), as_tensor(src_out, device=device)
    if use_bound:
        if bd_pts is None or u_bd is None:
            raise ValueError("use_bound=True 时必须同时提供 bd_pts 和 u_bd")
        bd_pts, u_bd = as_tensor(bd_pts, device=device), as_tensor(u_bd, device=device)

    n = len(src_in) + len(src_out)
    # 外层非线性程序会为 CuPy 预留显存，整卡的 free 并非 Torch 的可用额度。
    gram_device = torch.device("cpu") if n > 20000 else pts.device
    size = n * n * pts.element_size()
    if gram_device.type == "cuda" and 2 * size > _cuda_workspace(gram_device):
        gram_device = torch.device("cpu")
        print(f"Least squares n={n}, moving the Gram matrix and factorization to CPU.", flush=True)
    args = (
        rhs_phi,
        rhs_flux,
        kappa,
        e_m,
        e_s,
        weights,
        batch_size,
        bd_pts,
        u_bd,
        use_bound,
        boundary_weight,
    )
    try:
        Gram, b = _assemble_gram(gram_device, pts, normals, src_in, src_out, *args)
    except RuntimeError as exc:
        if not pts.is_cuda or not _cuda_allocation_error(exc):
            raise
        Gram = None
    if Gram is None:
        # 退出 except 后失败栈已释放。只在装配本身失败时才从头装配。
        torch.cuda.empty_cache()
        print(f"Least squares n={n}, retrying assembly on CPU.", flush=True)
        Gram, b = _assemble_gram(
            torch.device("cpu"), pts.cpu(), normals.cpu(), src_in.cpu(), src_out.cpu(), *args
        )
    weights = as_tensor(weights, device=pts.device)

    # 在原始系数上加入正则：H = M.T M + reg² I
    Gram.diagonal().add_(reg**2)
    # 对称对角缩放，仅作为预条件，不改变正则目标
    colnorm = Gram.diagonal().sqrt().clamp_min(1e-30)
    Gram.div_(colnorm[:, None]).div_(colnorm[None, :])
    bs_ = b / colnorm

    retry_cpu = False
    try:
        x = _cholesky_step(Gram, bs_)
    except RuntimeError as exc:
        if not Gram.is_cuda or not _cuda_allocation_error(exc):
            raise
        # 保留 GPU 已装配和缩放的系统，不更改正则、采样点或基函数。
        Gram, bs_, colnorm = Gram.cpu(), bs_.cpu(), colnorm.cpu()
        print(f"Least squares n={n}, retrying the factorization on CPU.", flush=True)
        retry_cpu = True
    if retry_cpu:
        torch.cuda.empty_cache()
        x = _cholesky_step(Gram, bs_)

    r = bs_.clone()
    p = r.clone()
    rs0 = torch.dot(r, r).item()
    rs = rs0 if x is None else 0.0
    if x is None:
        x = torch.zeros_like(bs_)
    it = 0
    while it < maxiter and rs > tol**2 * rs0:
        Gp = Gram @ p

        denom = torch.dot(p, Gp).item()
        if denom <= 0 or not math.isfinite(denom):
            break
        alpha = rs / denom
        x += alpha * p
        r -= alpha * Gp
        rs_new = torch.dot(r, r).item()
        p = r + (rs_new / rs) * p
        rs = rs_new
        it += 1

    return (x / colnorm).to(device)


def _grid_interpolation(points, shape, origin, spacing, normals=None):
    """张量积三次 Lagrange 插值，以及同一插值多项式沿给定法线的导数。"""
    from scipy import sparse

    xyz = (points - origin) / spacing
    cells = np.floor(xyz).astype(np.int32)
    x = xyz - cells
    weights = [
        -x * (x - 1) * (x - 2) / 6,
        (x + 1) * (x - 1) * (x - 2) / 2,
        -(x + 1) * x * (x - 2) / 2,
        (x + 1) * x * (x - 1) / 6,
    ]
    deriv = [
        (-3 * x * x + 6 * x - 2) / 6,
        (3 * x * x - 4 * x - 1) / 2,
        (-3 * x * x + 2 * x + 2) / 2,
        (3 * x * x - 1) / 6,
    ]
    indices = np.empty((len(x), 64), np.int32)
    values = np.empty(indices.shape, np.float32)
    slopes = np.empty_like(values) if normals is not None else None
    for col, (i, j, k) in enumerate(np.ndindex(4, 4, 4)):
        indices[:, col] = np.ravel_multi_index((cells + [i - 1, j - 1, k - 1]).T, shape)
        a, b, c = weights[i][:, 0], weights[j][:, 1], weights[k][:, 2]
        values[:, col] = a * b * c
        if slopes is not None:
            slopes[:, col] = (
                normals[:, 0] * deriv[i][:, 0] * b * c
                + normals[:, 1] * a * deriv[j][:, 1] * c
                + normals[:, 2] * a * b * deriv[k][:, 2]
            ) / spacing
    ptr = np.arange(len(x) + 1, dtype=np.int32) * 64

    def matrix(data):
        return sparse.csr_matrix((data.ravel(), indices.ravel(), ptr), shape=(len(x), math.prod(shape)))

    return matrix(values), None if slopes is None else matrix(slopes)


def _grid_kernel(
    points, normals, centers, shape, origin, spacing, radius, kappa, xp, sp, fft, stream_near=False
):
    """规则格卷积计算光滑远场，稀疏矩阵补回半径内的解析近场；两者共用转置。"""
    from scipy import sparse
    from scipy.fft import next_fast_len

    def smooth(r2):
        cut = np.maximum(1 - r2 / radius**2, 0)
        r = np.sqrt(r2 + 0.25 * radius**2 * cut**4)
        u = np.exp(-kappa * r) / (4 * np.pi * r)
        return u, -u * (kappa + 1 / r) / r * (1 - cut**3)

    scatter, scatter_t = _fit_csr_pair(_grid_interpolation(centers, shape, origin, spacing)[0], xp, sp)
    tree = cKDTree(centers)
    potentials, derivatives = [], []
    for start in range(0, len(points), 1024):
        x = points[start : start + 1024]
        pairs = cKDTree(x).sparse_distance_matrix(tree, radius, output_type="coo_matrix")
        r, i, j = pairs.data, pairs.row, pairs.col
        smooth_u, smooth_d = smooth(r * r)
        u = np.exp(-kappa * r) / (4 * np.pi * r)
        proj = np.einsum("ij,ij->i", x[i] - centers[j], normals[start + i])
        d = (-u * (kappa + 1 / r) / r - smooth_d) * proj
        potentials.append(sparse.csr_matrix(((u - smooth_u).astype("f"), (i, j)), shape=pairs.shape))
        derivatives.append(sparse.csr_matrix((d.astype("f"), (i, j)), shape=pairs.shape))
    u, d = (sparse.vstack(parts, format="csr") for parts in (potentials, derivatives))
    del potentials, derivatives
    # ALG2 只保证相同输入形状下可重复。不同显存占用时，行块边界也必须相同。
    blocked = stream_near or (xp is not np and u.nnz > _NEAR_BLOCK_NNZ)
    if blocked:
        near = _blocked_grid_pair(u, d, xp, sp, stream_near)
        near_t = _blocked_grid_pair(u.T.tocsr(), d.T.tocsr(), xp, sp, stream_near)
        del u, d
    else:
        u, d, ut, dt = _grid_pair(u, d, xp, sp)
    padded = tuple(next_fast_len(2 * m - 1) for m in shape)
    axes = [(spacing * np.minimum(np.arange(m), m - np.arange(m))).astype("f") ** 2 for m in padded]
    kernel = fft.rfftn(_fit_array(smooth(axes[0][:, None, None] + axes[1][None, :, None] + axes[2])[0], xp))
    slices = tuple(slice(m) for m in shape)

    def convolve(v):
        spectrum = fft.rfftn(v.reshape(shape), s=padded)
        spectrum *= kernel
        return fft.irfftn(spectrum, s=padded)[slices].copy().ravel()

    def forward(c):
        p, h = near(c) if blocked else (u @ c, d @ c)
        return p, h, convolve(scatter_t @ c)

    def transpose(p, f, grid_values):
        col = near_t(p, f) if blocked else ut @ p + dt @ f
        return col + scatter @ convolve(grid_values)

    return forward, transpose


def _fit_array(a, xp):
    """大数组分段从普通主存上传，避免 CuPy 为完整数组缓存锁页中转内存。"""
    if xp is np:
        return a
    a = np.ascontiguousarray(a)
    out = xp.empty(a.shape, dtype=a.dtype)
    stream = xp.cuda.get_current_stream()
    block = 8 * 1024**2
    for i in range(0, a.nbytes, block):
        xp.cuda.runtime.memcpyAsync(
            out.data.ptr + i,
            a.ctypes.data + i,
            min(block, a.nbytes - i),
            xp.cuda.runtime.memcpyHostToDevice,
            stream.ptr,
        )
        stream.synchronize()
    return out


class _DeterministicCSR:
    """拟合中的单精度 CSR × 向量。仅在此处选择 cuSPARSE ALG2，不改 CuPy 的全局设置。

    默认 SpMV 在本机可将同一行分成多个并发部分求和。舍入差经 CG 和离散删基放大，
    因此显式使用非转置 CSR_ALG2。矩阵与描述符同寿命，工作区只在乘法时占用。
    """

    def __init__(self, matrix):
        from cupyx.cusparse import SpMatDescriptor

        if matrix.dtype != np.float32 or not matrix.has_canonical_format:
            raise ValueError("系数拟合需要已排序且无重复列的 float32 CSR")
        self.matrix = matrix
        self.indices, self.indptr = matrix.indices, matrix.indptr
        self.desc = SpMatDescriptor.create(matrix)
        self.alpha = np.array(1, dtype=np.float32)
        self.beta = np.array(0, dtype=np.float32)

    def __matmul__(self, vector):
        import cupy as cp
        from cupy.cuda import cusparse as cu
        from cupyx.cusparse import DnVecDescriptor

        if vector.ndim != 1 or len(vector) != self.matrix.shape[1] or vector.dtype != np.float32:
            raise ValueError("系数拟合的向量维数或类型与 CSR 不匹配")
        if self.matrix.nnz == 0:
            return cp.zeros(self.matrix.shape[0], dtype=cp.float32)
        vector = cp.ascontiguousarray(vector)
        out = cp.empty(self.matrix.shape[0], dtype=cp.float32)
        x, y = DnVecDescriptor.create(vector), DnVecDescriptor.create(out)
        args = (
            cp.cuda.device.get_cusparse_handle(),
            cu.CUSPARSE_OPERATION_NON_TRANSPOSE,
            self.alpha.ctypes.data,
            self.desc.desc,
            x.desc,
            self.beta.ctypes.data,
            y.desc,
            cp.cuda.runtime.CUDA_R_32F,
            cu.CUSPARSE_CSRMV_ALG2,
        )
        work = cp.empty(cu.spMV_bufferSize(*args), dtype=cp.uint8)
        cu.spMV(*args, work.data.ptr)
        return out


def _fit_csr_pair(a, xp, sp):
    """在主存显式形成转置，使两个乘法都用固定列顺序的非转置 CSR。"""
    return _fit_csr(a, xp, sp), _fit_csr(a.T.tocsr(), xp, sp)


def _fit_csr(a, xp, sp, pattern=None):
    if xp is np:
        return a
    indices, ptr = (
        (_fit_array(a.indices, xp), _fit_array(a.indptr, xp))
        if pattern is None
        else (pattern.indices, pattern.indptr)
    )
    out = sp.csr_matrix((_fit_array(a.data, xp), indices, ptr), shape=a.shape, copy=False)
    out.has_canonical_format = a.has_canonical_format
    return _DeterministicCSR(out)


def _grid_pair(u, d, xp, sp):
    """同一批点对的势和法向导共用 CSR 索引。转置先在主存生成。"""

    def upload(a, b):
        first = _fit_csr(a, xp, sp)
        # 两个调用处按同一套点对顺序组装，零值也保留在相同的位置。
        return first, _fit_csr(b, xp, sp, first if a.shape == b.shape else None)

    return (*upload(u, d), *upload(u.T.tocsr(), d.T.tocsr()))


_NEAR_BLOCK_NNZ = 2**22  # 两个 float32 数值数组和一个 int32 索引数组，共约 48 MiB。


def _blocked_grid_pair(u, d, xp, sp, stream, block_nnz=_NEAR_BLOCK_NNZ):
    """驻留和流式共用相同的 CSR 行块，区别仅在于是否在迭代间保留 GPU 数组。"""
    from scipy.sparse import csr_matrix

    def upload(a, b):
        ga = _fit_csr(a, xp, sp)
        return ga, _fit_csr(b, xp, sp, ga)

    blocks = []
    start = 0
    while start < u.shape[0]:
        offset = int(u.indptr[start])
        end = max(start + 1, int(np.searchsorted(u.indptr, offset + block_nnz, side="right")) - 1)
        entries = slice(offset, u.indptr[end])
        ptr = u.indptr[start : end + 1] - offset
        idx = u.indices[entries]
        shape = (end - start, u.shape[1])
        a, b = (csr_matrix((m.data[entries], idx, ptr), shape=shape, copy=False) for m in (u, d))
        if not stream:
            a, b = upload(a, b)
        blocks.append((slice(start, end), a, b))
        start = end
    nrows = u.shape[0]

    def apply(p, f=None):
        out = xp.empty(nrows, dtype="f")
        deriv = xp.empty_like(out) if f is None else None
        for rows, a, b in blocks:
            ga, gb = upload(a, b) if stream else (a, b)
            if f is None:
                out[rows], deriv[rows] = ga @ p, gb @ p
            else:
                out[rows] = ga @ p + gb @ f
        return (out, deriv) if f is None else out

    return apply


def _fit_gpu_free_bytes(cp):
    """WDDM 下再查询整卡的专用显存，CUDA 的进程可用量可能偏高。"""
    free, total = cp.cuda.runtime.memGetInfo()
    if os.name == "nt":
        import subprocess

        try:
            value = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    cp.cuda.Device().pci_bus_id,
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                timeout=3,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            free = min(free, int(value.strip()) * 1024**2)
        except (OSError, ValueError, subprocess.SubprocessError):
            return 0
    return max(0, free - max(768 * 1024**2, total // 8))


def _fit_with_budget(solve, use_cuda, gpu_mb, label):
    """只限制本次 CuPy 线性求解。预算不足时在 CPU 上解同一组方程。"""
    if use_cuda and gpu_mb:
        try:
            import cupy as cp
        except ImportError:
            use_cuda = False
    if use_cuda and gpu_mb:
        from cupy.cuda import cublas, cufft, cusparse, runtime

        torch.cuda.empty_cache()
        default_pool = cp.get_default_memory_pool()
        default_pool.free_all_blocks()
        available = _fit_gpu_free_bytes(cp)
        budget = min(gpu_mb * 1024**2, available)
        if default_pool.get_limit():
            budget = min(budget, default_pool.get_limit() - default_pool.total_bytes())
        if budget >= 1024**2:
            pool = cp.cuda.MemoryPool()
            pool.set_limit(size=int(budget))
            plans = cp.fft.config.get_plan_cache()
            previous_plans = {key for key, _ in plans}
            try:
                with cp.cuda.using_allocator(pool.malloc):
                    print(f"{label}, GPU workspace limit {budget//1024**2} MiB", flush=True)
                    result = solve(True, budget)
                    print(f"Fit complete, CuPy pool {pool.total_bytes()/1024**2:.0f} MiB", flush=True)
                    return result
            except cp.cuda.memory.OutOfMemoryError:
                pass
            except (
                runtime.CUDARuntimeError,
                cublas.CUBLASError,
                cufft.CuFFTError,
                cusparse.CuSparseError,
            ) as exc:
                status = exc.result if isinstance(exc, cufft.CuFFTError) else exc.status
                if status != (3 if isinstance(exc, cublas.CUBLASError) else 2):
                    raise
            finally:
                # 新建的 FFT 计划可能持有本次私有池的工作区。
                for key in {key for key, _ in plans} - previous_plans:
                    del plans[key]
                pool.free_all_blocks()
            print("GPU workspace exhausted. Retrying on CPU.", flush=True)
        else:
            print("Insufficient or unknown free GPU memory. Using CPU.", flush=True)
    print(f"{label}, CPU", flush=True)
    return solve(False, 0)


def _source_preconditioner(x, normals, outside, inside, em, es, kappa, w):
    """在空间相邻的小块上白化源系数，避免构造全源点 Gram 矩阵。"""
    from scipy import sparse
    from scipy.linalg import solve_triangular
    from threadpoolctl import threadpool_limits

    centers = np.vstack((outside, inside))
    blocks = [np.arange(len(centers))]
    tree = cKDTree(x)
    rows, cols, vals = [], [], []
    with threadpool_limits(limits=1, user_api="blas"):
        while blocks:
            ix = blocks.pop()
            z = centers[ix]
            if len(ix) > 80:
                axis = np.ptp(z, axis=0).argmax()
                blocks.extend(np.array_split(ix[np.argsort(z[:, axis])], 2))
                continue
            mid = z.mean(0)
            ids = tree.query_ball_point(mid, np.linalg.norm(z - mid, axis=1).max() + 1.6)
            dx = x[ids, None] - z
            inv = 1 / np.sqrt(np.einsum("ijk,ijk->ij", dx, dx)).clip(1e-14)
            interior = ix >= len(outside)
            k = kappa * interior
            u = np.where(interior, -1.0, 1.0) * np.exp(-k / inv) * inv / (4 * np.pi)
            d = (
                -u
                * (k + inv)
                * inv
                * np.einsum("ijk,ik->ij", dx, normals[ids])
                * np.where(interior, es, em)
                * w
            )
            gram = u.T @ u + d.T @ d
            gram.flat[:: len(ix) + 1] += 8e-5 * gram.diagonal() + 1e-15
            upper = np.linalg.cholesky(gram).T
            inverse = solve_triangular(upper, np.eye(len(ix)), check_finite=False)
            i, j = np.triu_indices(len(ix))
            rows.append(ix[i])
            cols.append(ix[j])
            vals.append(inverse[i, j].astype("f"))
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(centers), len(centers)),
    )


def _grid_coefficients(
    x,
    n,
    outside,
    inside,
    kappa,
    em,
    es,
    flux_weight,
    residual,
    weights,
    bd_pts,
    bd_scale,
    spacing,
    steps,
    use_cuda,
    compact_boundary=False,
    gpu_budget=0,
    stream_threshold=1.0,
    fit_mb=3072,
):
    """固定中心的加权最小二乘增量。网格近似只用于选取方向，最终按完整核验收。"""
    if use_cuda:
        import cupy as xp
        from cupyx.scipy import sparse as sp, fft
        from cupyx.scipy.sparse.linalg import LinearOperator, cg
    else:
        import numpy as xp
        from scipy import sparse as sp, fft
        from scipy.sparse.linalg import LinearOperator, cg
    boundary = None
    if compact_boundary and len(bd_pts):
        # 球面远场平滑。把球面训练行聚合用于计算搜索方向；完整边界仍参与解析步长。
        from scipy.spatial.distance import cdist

        ids = uniform_farthest_indices(bd_pts, min(384, len(bd_pts)), 0)
        groups = cKDTree(bd_pts[ids]).query(bd_pts)[1]
        w2 = weights[2 * len(x) :] ** 2
        mass = np.bincount(groups, weights=w2, minlength=len(ids))
        occupied = mass > 0

        def average(values):
            return np.bincount(groups, weights=w2 * values, minlength=len(ids))[occupied] / mass[occupied]

        centers = np.column_stack([average(axis) for axis in bd_pts.T])
        r = cdist(centers, inside).clip(1e-14)
        boundary = _fit_array((bd_scale * np.exp(-kappa * r) / (4 * np.pi * r)).astype("f"), xp)
        residual = np.r_[residual[: 2 * len(x)], average(residual[2 * len(x) :])]
        weights = np.r_[weights[: 2 * len(x)], np.sqrt(mass[occupied])]
        del r
    grid_bd = bd_pts if boundary is None else bd_pts[:0]
    points = np.vstack((x, grid_bd))
    normals = np.vstack((n, np.zeros_like(grid_bd)))
    all_xyz = np.vstack((points, outside, inside))
    # 外边界半径可由 YAML 任意放大；限制每一维的 FFT 网格，近场仍在原坐标上计算。
    min_spacing = np.ptp(all_xyz, axis=0).max() / 136
    spacing = max(spacing, min_spacing)
    radius = 2.65
    stream_near = False
    if fit_mb:
        # 数值离散只能由固定的拟合预算决定，不能随桌面占用量改变。
        # 瞬时空闲显存只影响驻留/分块传输。CPU 回退保留同一核半径和网格。
        # 每个近场点对：势、法向导和共用索引各 4 字节，正向和转置各一份。
        # 插值矩阵每行 64 项；给 FFT、预条件及 CG 的临时量预留 20% 工作区。
        target_tree = cKDTree(points)
        source_tree = cKDTree(np.vstack((outside, inside)))
        near_budget = 0.8 * fit_mb * 1024**2 - 24 * 64 * len(points)
        pairs = target_tree.count_neighbors(source_tree, radius)
        next_radius = radius
        if 24 * pairs > near_budget:
            # 表面邻域内点对数近似随半径平方变化；重数一次决定是否还需分块。
            budget_radius = (
                radius * math.sqrt(near_budget / (24 * pairs)) * 0.95
                if near_budget > 0 and pairs
                else radius
            )
            next_radius = max(6 * min_spacing, min(6 * spacing, budget_radius))
        if next_radius < radius:
            radius = next_radius
            # 缩短光滑核的过渡区后加密 FFT 网格，改善法向导的插值精度。
            spacing = max(min_spacing, radius / 8)
            original_pairs = pairs
            pairs = target_tree.count_neighbors(source_tree, radius)
            print(
                f"Near-field radius={radius:.3f} A, pairs {original_pairs:,} -> {pairs:,}, "
                f"FFT spacing {spacing:.3f} A",
                flush=True,
            )
        resident = 0.8 * gpu_budget - 24 * 64 * len(points)
        stream_near = use_cuda and 24 * pairs > stream_threshold * resident
        if stream_near:
            print("Streaming near-field matrix rows to GPU for CG", flush=True)
    origin = all_xyz.min(0) - 2.1 * spacing
    shape = tuple(np.ceil((all_xyz.max(0) - origin) / spacing).astype(int) + 3)
    num, split = len(x), len(outside)
    u, d = _grid_interpolation(points, shape, origin, spacing, normals)
    u, d, ut, dt = _grid_pair(u, d if num == len(points) else d[:num], xp, sp)
    kernels = [
        _grid_kernel(points, normals, z, shape, origin, spacing, radius, k, xp, sp, fft, stream_near)
        for z, k in ((outside, 0.0), (inside, kappa))
    ]
    pre, pre_t = _fit_csr_pair(
        _source_preconditioner(x, n, outside, inside, em, es, kappa, flux_weight), xp, sp
    )

    def forward(v):
        p, h, g = kernels[0][0](v[:split])
        q, j, f = kernels[1][0](v[split:])
        p += u @ g
        q += u @ f
        flux = em * (h[:num] + d @ g) - es * (j[:num] + d @ f)
        b = bd_scale * q[num:] if boundary is None else boundary @ v[split:]
        return xp.concatenate((p[:num] - q[:num], flux_weight * flux, b))

    def transpose(v):
        phi, flux, bd = v[:num], v[num : 2 * num], v[2 * num :]
        out = []
        for sign, eps, kernel in zip((1.0, -1.0), (em, es), kernels):
            f = sign * eps * flux_weight * flux
            if boundary is None:
                p = xp.concatenate((sign * phi, xp.zeros_like(bd) if sign > 0 else bd_scale * bd))
                col = kernel[1](p, xp.concatenate((f, xp.zeros_like(bd))), ut @ p + dt @ f)
            else:
                p = sign * phi
                col = kernel[1](p, f, ut @ p + dt @ f)
                if sign < 0:
                    col += boundary.T @ bd
            out.append(col)
        return xp.concatenate(out)

    weight2 = xp.asarray(weights * weights, dtype="f")
    rhs = pre_t @ transpose(-weight2 * xp.asarray(residual, dtype="f"))

    def gram(v):
        # 在预条件后的增量上做小幅阻尼，限制相邻源列近线性相关时的系数放大。
        return pre_t @ transpose(weight2 * forward(pre @ v)) + 4e-5 * v

    op = LinearOperator((len(rhs), len(rhs)), matvec=gram, dtype="f")
    sol, info = cg(op, rhs, maxiter=steps, **({"tol": 2e-5} if use_cuda else {"rtol": 2e-5}))
    if info < 0:
        raise RuntimeError(f"源系数 CG 计算失败 ({info})")
    coeff = pre @ sol
    return xp.asnumpy(coeff) if use_cuda else coeff


def _surface_fit_samples(mesh, rng, bary):
    """插值逐面配点及法线，并从每个顶点的一个相邻面补一个近角点。"""
    faces = np.asarray(mesh.faces)
    nf = len(faces)
    order = rng.permutation(nf)
    vertices, first = np.unique(faces[order].ravel(), return_index=True)
    corner = 0.04 * rng.dirichlet([1, 1, 1], size=len(first))
    corner[np.arange(len(first)), first % 3] += 0.96
    ids = np.r_[np.tile(np.arange(nf), len(bary)), order[first // 3]]
    bary = np.vstack((bary.reshape(-1, 3), corner))
    tri = faces[ids]
    x = np.einsum("ij,ijk->ik", bary, mesh.vertices[tri])
    n = np.einsum("ij,ijk->ik", bary, mesh.vertex_normals[tri])
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-15)
    return x, n, vertices


def _split_fit_faces(mesh, selected):
    """共用边中点；邻面同步二分或三分，所有新配点仍在原平面上。"""
    ids = mesh.edges_unique_inverse.reshape(-1, 3)
    split = np.unique(ids[selected])
    edges = mesh.edges_unique[split]
    vertices = np.vstack((mesh.vertices, mesh.vertices[edges].mean(axis=1)))
    normals = np.vstack((mesh.vertex_normals, mesh.vertex_normals[edges].mean(axis=1)))
    indices = np.full(len(mesh.edges_unique), -1)
    indices[split] = np.arange(len(edges)) + len(mesh.vertices)
    mid = indices[ids]
    count = (mid >= 0).sum(1)
    faces = [mesh.faces[count == 0]]

    def add(*triangles):
        faces.extend(np.column_stack(tri) for tri in triangles)

    a, b, c = mesh.faces[count == 3].T
    ab, bc, ca = mid[count == 3].T
    add((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
    for j in range(3):
        fv, mv = np.roll(mesh.faces, -j, axis=1), np.roll(mid, -j, axis=1)
        one = (count == 1) & (mv[:, 0] >= 0)
        a, b, c = fv[one].T
        ab = mv[one, 0]
        add((a, ab, c), (ab, b, c))
        two = (count == 2) & (mv[:, 2] < 0)
        a, b, c = fv[two].T
        ab, bc = mv[two, :2].T
        add((ab, b, bc), (a, ab, c), (ab, bc, c))
    return trimesh.Trimesh(vertices=vertices, faces=np.vstack(faces), vertex_normals=normals, process=False)


def source_fit_mesh(mesh, max_spacing, max_sources, charged_atoms=None):
    """在粗面内增加源点候选和积分点；法向在原三角面上线性插值后再单位化。"""
    original = mesh
    while 4 * len(mesh.faces) <= 2 * max_sources and np.median(mesh.edges_unique_length) > max_spacing:
        mesh = _split_fit_faces(mesh, slice(None))
    if mesh is not original and charged_atoms is not None and len(charged_atoms):
        distance = cKDTree(charged_atoms).query(mesh.vertices)[0]
        lengths = mesh.edges_unique_length[mesh.edges_unique_inverse.reshape(-1, 3)]
        ratio = lengths.mean(1) / distance[mesh.faces].min(1).clip(1e-12)
        hot = np.flatnonzero(ratio > 1 / 3)
        # 一条新边最多使两个面各增加一个三角形。
        room = max(0, 2 * max_sources - len(mesh.faces)) // 6
        hot = hot[np.argsort(-ratio[hot], kind="stable")[:room]]
        if len(hot):
            mesh = _split_fit_faces(mesh, hot)
            h = np.median(mesh.edges_unique_length)
            iv = mesh.edges_unique.ravel()
            local = np.bincount(iv, weights=np.repeat(mesh.edges_unique_length, 2)) / np.bincount(iv)
            mesh.metadata["source_depth_scale"] = np.clip(local / h, 0.4, 1.5)
    if mesh is not original:
        mesh.metadata["physical_vertices"] = len(original.vertices)
    return mesh


def _gauss_surface_points(mesh, seed):
    """每个三角面用六点四次精度的对称积分公式，另取面内近顶点配点。"""
    if "physical_vertices" in mesh.metadata:
        # 辅助网格已经细分；每个子面三点二次规则，原面的配点数仍高于六点。
        bary = np.tile(np.array([2 / 3, 1 / 6, 1 / 6]), (3, len(mesh.faces), 1))
        for i in (1, 2):
            bary[i] = np.roll(bary[i], i, axis=1)
        return (*_surface_fit_samples(mesh, np.random.default_rng(seed), bary), np.full(3, 1 / 3))
    bary = np.empty((6, len(mesh.faces), 3))
    for group, a in enumerate((0.445948490915965, 0.091576213509771)):
        for axis in range(3):
            row = bary[3 * group + axis]
            row[:] = a
            row[:, axis] = 1 - 2 * a
    weights = np.repeat([0.223381589678011, 0.109951743655322], 3)
    return (*_surface_fit_samples(mesh, np.random.default_rng(seed), bary), weights)


def _source_fit_points(mesh, seed, stage, stratified=False):
    """逐面分层采样，加上每个顶点附近的随机面内点。测试顶点不参与系数拟合。"""
    rng = np.random.default_rng(seed)
    nf = len(mesh.faces)
    if stratified:
        # 每面等面积四分，各子三角形独立均匀采一点；另外的近顶点用于分辨法向峰值。
        bary = rng.dirichlet([1, 1, 1], size=(4, nf))
        for i in range(3):
            bary[i] *= 0.5
            bary[i, :, i] += 0.5
        bary[3] = 0.5 - 0.5 * bary[3]
        return (*_surface_fit_samples(mesh, rng, bary), 4)
    layers = 2 if stage == 0 else 3
    bary = rng.dirichlet([1, 1, 1], size=nf * layers)
    if stage >= 2:
        templates = np.tile([0.64, 0.18, 0.18], (nf, 1))
        for j in range(layers):
            part = slice(j * nf, (j + 1) * nf)
            bary[part] = 0.9 * np.roll(templates, j, axis=1) + 0.1 * bary[part]
    x, n, vertices = _surface_fit_samples(mesh, rng, bary.reshape(layers, nf, 3))
    return x, n, vertices, layers


def _fit_flux_layer(
    problem, mesh, state, atoms, charges, alpha, clearance, stage, seed, add=True, max_new=None
):
    """在高通量残差面补内侧 Yukawa 源，只修正外部场，保留分子内部展开。"""
    from utils.cuda_field import evaluate_field
    from scipy import sparse

    cm, cs, si, so = state
    rng = np.random.default_rng(seed)
    nf = len(mesh.faces)
    # 四个等面积子三角形各取一点，再从三条边附近各取一点。
    bary = rng.dirichlet([1, 1, 1], size=(7, nf))
    for i in range(3):
        bary[i] *= 0.5
        bary[i, :, i] += 0.5
        edge = bary[4 + i]
        edge[:, i] *= 0.1
        edge /= edge.sum(1, keepdims=True)
    bary[3] = 0.5 - 0.5 * bary[3]
    x, n, vertices = _surface_fit_samples(mesh, rng, bary)
    xt, nt = as_tensor(x, device=cm.device), as_tensor(n, device=cm.device)
    g, dg = G_dG_dn(xt, nt, atoms, charges, alpha, e_m=problem.em)
    um, hm = evaluate_field(xt, so, cm, nt)
    us, hs = evaluate_field(xt, si, cs, nt, problem.kappa)
    residual = as_numpy(problem.em * (hm + dg) - problem.es * hs)
    h = np.median(mesh.edges_unique_length)
    inside = si
    if add:
        error = np.abs(residual[: 7 * nf]).reshape(7, nf)
        peak = error.argmax(0)
        count = max(1, round(nf * (0.18 if stage == 3 else 0.12)))
        score = error[peak, np.arange(nf)]
        if max_new is None:
            faces = np.argpartition(score, -count)[-count:]
        else:
            peak_pts = x[peak * nf + np.arange(nf)]
            faces = spaced_nms_indices(peak_pts, score, min(nf, 3 * max_new), radius=0.65 * h)
        take = peak[faces] * nf + faces
        depth = max(1.25 * clearance, h * (0.61 if stage == 3 else 0.52))
        new = as_tensor(x[take] - depth * n[take], device=cm.device)
        ok, _ = problem.query.valid(new, True, clearance)
        new = new[ok.to(new.device)]
        if max_new is not None and len(new):
            nearest = cKDTree(as_numpy(si)).query(as_numpy(new))[0]
            new = new[as_tensor(nearest > 0.30 * h, device=cm.device, dtype=torch.bool)][:max_new]
        inside = torch.cat((si, new))
    z = as_numpy(inside)
    weights = np.r_[
        np.tile(np.sqrt(mesh.area_faces / mesh.area_faces.mean()), 7), np.full(len(vertices), 1.1)
    ]
    radius = 3.65 * h
    tree, blocks = cKDTree(z), []
    for start in range(0, len(x), 1024):
        xx = x[start : start + 1024]
        pairs = cKDTree(xx).sparse_distance_matrix(tree, radius, output_type="coo_matrix")
        r, i, j = pairs.data, pairs.row, pairs.col
        inv = 1 / r
        u = np.exp(-problem.kappa * r) * inv / (4 * np.pi)
        proj = np.einsum("ij,ij->i", xx[i] - z[j], n[start + i])
        taper = np.clip((1 - r / radius) / 0.3, 0, 1)
        value = problem.es * u * (problem.kappa + inv) * inv * proj * taper * weights[start + i]
        blocks.append(sparse.csr_matrix((value.astype("f"), (i, j)), shape=pairs.shape))
    a = sparse.vstack(blocks, format="csr")
    del blocks

    def solve(use_cuda, _budget, kernel_matrix=a):
        if use_cuda:
            import cupy as xp
            from cupyx.scipy import sparse as sp
            from cupyx.scipy.sparse.linalg import LinearOperator, cg
        else:
            xp, sp = np, sparse
            from scipy.sparse.linalg import LinearOperator, cg
        matrix, at = _fit_csr_pair(kernel_matrix, xp, sp)
        # 按列计算平方和，避免在显存额外复制整个稀疏矩阵。
        scale = xp.asarray(
            np.sqrt(
                np.bincount(
                    kernel_matrix.indices,
                    weights=np.square(kernel_matrix.data),
                    minlength=kernel_matrix.shape[1],
                )
            )
            .astype("f")
            .clip(1e-14)
        )
        rhs = (at @ xp.asarray(-residual * weights, dtype="f")) / scale

        def gram(v):
            return (at @ (matrix @ (v / scale))) / scale + 0.003 * v

        op = LinearOperator((len(rhs), len(rhs)), matvec=gram, dtype="f")
        coeff, info = cg(op, rhs, maxiter=300, **({"tol": 3e-6} if use_cuda else {"rtol": 3e-6}))
        if info >= 0:
            return xp.asnumpy(coeff / scale) if use_cuda else coeff / scale

    delta = _fit_with_budget(solve, cm.is_cuda, getattr(problem, "fit_gpu_mb", 3072), "通量系数拟合")
    if delta is None:
        return None
    del solve, a
    delta = as_tensor(delta, device=cm.device)
    du, hf = evaluate_field(xt, inside, delta, nt, problem.kappa)
    d = -problem.es * as_numpy(hf) * weights
    cross, norm2 = np.dot(residual * weights, d), np.dot(d, d)
    # 方向专门降低通量；步长仍由电势、通量、外边界三项的联合目标确定。
    w = float(g.norm() / (problem.em * dg.norm()).clamp_min(1e-15))
    dp = -as_numpy(du) * weights
    cross = w * w * cross + np.dot(as_numpy(um - us + g) * weights, dp)
    norm2 = w * w * norm2 + np.dot(dp, dp)
    if problem.use_bound:
        bd = problem.bd_pts
        mass_ratio = (weights @ weights) / problem.base_faces
        scale_bd = problem.boundary_weight * math.sqrt(mass_ratio)
        db = scale_bd * as_numpy(evaluate_field(bd, inside, delta, kappa=problem.kappa)[0])
        rb = scale_bd * as_numpy(evaluate_field(bd, si, cs, kappa=problem.kappa)[0] - problem.u_bd)
        cross += np.dot(rb, db)
        norm2 += np.dot(db, db)
    step = np.clip(-cross / max(norm2, 1e-30), 0, 1.0)
    if not np.isfinite(step) or step <= 0:
        return None
    coeff = step * delta
    coeff[: len(cs)] += cs
    return cm, coeff, inside, so


def _local_basis_gain(x, normals, rp, rf, anchors, centers, old, kappa, eps, w):
    """在邻近配点上消去最近已有基的列分量，估计新增一列可消除的加权残差平方。"""
    tree = cKDTree(x)
    nearest = old[cKDTree(old).query(centers)[1]]
    gain = np.empty(len(centers))

    def columns(points, n, z):
        delta = points - z[:, None]
        inv = 1 / np.linalg.norm(delta, axis=2).clip(1e-12)
        u = np.exp(-kappa / inv) * inv / (4 * np.pi)
        d = -w * eps * u * (kappa + inv) * inv * np.einsum("ijk,ijk->ij", delta, n)
        return np.concatenate((u, d), axis=1)

    for start in range(0, len(centers), 256):
        part = slice(start, start + 256)
        ids = tree.query(anchors[part], k=min(96, len(x)))[1].reshape(len(anchors[part]), -1)
        a = columns(x[ids], normals[ids], centers[part])
        b = columns(x[ids], normals[ids], nearest[part])
        a -= b * ((a * b).sum(1) / (b * b).sum(1).clip(1e-30))[:, None]
        residual = np.concatenate((rp[ids], w * rf[ids]), axis=1)
        gain[part] = (a * residual).sum(1) ** 2 / (a * a).sum(1).clip(1e-30)
    return gain


@torch.no_grad()
def fit_flux_sources(
    problem,
    mesh,
    state,
    atoms,
    charges,
    alpha,
    clearance,
    stage,
    seed,
    add_per_side=None,
    fixed_support=False,
    balanced_surface_refit=False,
):
    """拟合初始顶点源层或自适应源层。固定支撑时只修正系数，步长用完整解析核计算。"""
    if fixed_support:
        add_per_side = None
    elif add_per_side is not None and add_per_side <= 0:
        return None
    if stage >= 3:
        return _fit_flux_layer(
            problem,
            mesh,
            state,
            atoms,
            charges,
            alpha,
            clearance,
            stage,
            seed,
            add=not fixed_support,
            max_new=add_per_side,
        )
    from utils.cuda_field import evaluate_field

    cm, cs, si, so = state
    em, es, k = problem.em, problem.es, problem.kappa
    if fixed_support:
        x, n, vertices, quad_weights = _gauss_surface_points(mesh, seed)
        layers = len(quad_weights)
    else:
        x, n, vertices, layers = _source_fit_points(
            mesh, seed, stage, stratified=bool(stage) and (fixed_support or add_per_side is not None)
        )
    xt, nt = as_tensor(x, device=cm.device), as_tensor(n, device=cm.device)
    g, dg = G_dG_dn(xt, nt, atoms, charges, alpha, e_m=em)

    def jumps(outside, inside, m, s):
        p, h = evaluate_field(xt, outside, m, nt)
        q, j = evaluate_field(xt, inside, s, nt, k)
        return p - q, em * h - es * j

    phi, flux = jumps(so, si, cm, cs)
    rp, rf = as_numpy(phi + g), as_numpy(flux + em * dg)
    nf = len(mesh.faces)
    w = float(g.norm() / (em * dg.norm()).clamp_min(1e-15))
    h = float(np.median(mesh.edges_unique_length))
    depth = max(1.3 * clearance, h * (1.22, 1.13, 0.81)[stage])
    if stage == 0:
        depth = max(depth, 1.22 * getattr(problem, "source_pitch", 0.0))
        if fixed_support:
            raise ValueError("固定支撑去偏需要联合拟合内外两侧系数")
        anchors, directions = mesh.vertices, mesh.vertex_normals
        local_scale = mesh.metadata.get("source_depth_scale")
        if add_per_side is not None and add_per_side < len(anchors):
            # 在网格尺度上稀疏化顶点层，优先覆盖粗层拟合后两种跳跃的残差峰。
            corner = np.hypot(rp[layers * nf :], w * rf[layers * nf :])
            fraction = add_per_side / len(vertices)
            chosen = spaced_nms_indices(
                anchors[vertices], corner, add_per_side, radius=0.55 * h / math.sqrt(fraction)
            )
            anchors, directions = anchors[vertices[chosen]], directions[vertices[chosen]]
            if local_scale is not None:
                local_scale = local_scale[vertices[chosen]]
        if local_scale is not None:
            depth = np.maximum(1.3 * clearance, depth * local_scale[:, None])
        directions = directions / np.linalg.norm(directions, axis=1, keepdims=True).clip(1e-15)
    sources = []
    for sign, old in ((1, so), (-1, si)):
        if fixed_support:
            sources.append(old)
            continue
        if add_per_side is not None and stage:
            # 在反应势及通量残差峰放不同深度的源；每次只占用本次预算。
            quota = (add_per_side + 1) // 2 if sign < 0 and stage == 2 else add_per_side
            score = np.hypot(rp, (0.35 if sign > 0 else 1.6) * w * rf)
            # 通量占比较大时放浅一些。这里的距离以网格中位边长 h 为单位。
            flux_share = (w * rf) ** 2 / np.maximum(rp**2 + (w * rf) ** 2, 1e-30)
            depth = np.maximum(1.3 * clearance, h * (1.13 - (0.52 if sign < 0 else 0.25) * flux_share))[
                :, None
            ]
            candidates = x + sign * depth * n
            old_np = as_numpy(old)
            old_tree = cKDTree(old_np)
            available = np.flatnonzero(old_tree.query(candidates)[0] > 0.4 * h)
            if len(available):
                chosen = spaced_nms_indices(
                    x[available], score[available], min(len(available), 3 * quota), radius=0.85 * h
                )
                available = available[chosen]
            second_depth = max(1.3 * clearance, (1.50 if sign > 0 else 0.98) * h)
            options = np.vstack((candidates[available], x[available] + sign * second_depth * n[available]))
            anchor_ids = np.tile(available, 2)
            new = as_tensor(options, device=cm.device)
            ok, _ = problem.query.valid(new, sign < 0, clearance)
            legal = as_numpy(ok, bool) & (old_tree.query(options)[0] > 0.4 * h)
            options, anchor_ids = options[legal], anchor_ids[legal]
            if len(options):
                gain = _local_basis_gain(
                    x,
                    n,
                    rp,
                    rf,
                    x[anchor_ids],
                    options,
                    old_np,
                    0.0 if sign > 0 else k,
                    em if sign > 0 else es,
                    w,
                )
                order = np.argsort(-gain, kind="stable")
                first = np.unique(anchor_ids[order], return_index=True)[1]
                options = options[order[np.sort(first)[:quota]]]
            new = as_tensor(options, device=cm.device)
        else:
            new = as_tensor(anchors + sign * depth * directions, device=cm.device)
            ok, _ = problem.query.valid(new, sign < 0, clearance)
            new = new[ok.to(new.device)]
        sources.append(torch.cat((old, new)) if stage else new)
    outside, inside = sources
    if add_per_side is not None and stage and len(outside) + len(inside) == len(so) + len(si):
        return None
    if not len(outside) or not len(inside):
        return None
    bd = problem.bd_pts if problem.use_bound else xt[:0]
    bd_scale = problem.boundary_weight * math.sqrt(len(x) / nf)
    rb = as_numpy(evaluate_field(bd, si, cs, kappa=k)[0] - problem.u_bd) if len(bd) else np.empty(0)
    residual = np.r_[rp, w * rf, bd_scale * rb]
    relative = np.ones(len(x))
    if balanced_surface_refit:
        # 面内与近角两组求积的总平方质量均为 layers*nf。先组装质量，再开方得到行权。
        face_mass = 0.8 * mesh.area_faces / mesh.area_faces.mean() + 0.2
        corner = np.full(len(vertices), layers * nf / len(vertices))
        if "physical_vertices" in mesh.metadata:
            nv = mesh.metadata["physical_vertices"]
            corner *= 0.5 + 0.5 * (vertices < nv) * len(vertices) / nv
        relative = np.sqrt(np.r_[np.outer(layers * quad_weights, face_mass).ravel(), corner])
    elif stage:
        face_mass = mesh.area_faces / mesh.area_faces.mean()
        corner_weight = 0.70 if fixed_support else 0.83
        relative[: layers * nf] = np.tile(np.sqrt(face_mass), layers)
        if fixed_support:
            relative[: layers * nf] *= np.repeat(np.sqrt(layers * quad_weights), nf)
        relative[layers * nf :] = corner_weight * math.sqrt(layers * nf / len(vertices))
    if len(bd):
        # 两个势残差共用量纲，各按区域取平均。求积行数或近角质量改变后重新定标。
        bd_scale = problem.boundary_weight * math.sqrt((relative @ relative) / problem.base_faces)
        residual[2 * len(x) :] = bd_scale * rb
    weights = np.r_[relative, relative, np.ones(len(bd))]
    spacing = h * (1.54, 1.24, 1.12)[stage]
    steps = 1100 if balanced_surface_refit else (240, 800, 850)[stage]
    steps = min(steps, getattr(problem, "cg_limit", steps))

    def solve(use_cuda, budget):
        return _grid_coefficients(
            x,
            n,
            as_numpy(outside),
            as_numpy(inside),
            k,
            em,
            es,
            w,
            residual,
            weights,
            as_numpy(bd),
            bd_scale,
            spacing,
            steps,
            use_cuda,
            compact_boundary=getattr(problem, "compact_boundary", False),
            gpu_budget=budget,
            fit_mb=getattr(problem, "fit_gpu_mb", 3072),
            stream_threshold=getattr(problem, "stream_threshold", 1.0),
        )

    label = f"Joint fit, interface={len(x)}, coefficients={len(outside)+len(inside)}, CG limit={steps}"
    delta = _fit_with_budget(solve, cm.is_cuda, getattr(problem, "fit_gpu_mb", 3072), label)
    dm, ds = as_tensor(delta, device=cm.device).split((len(outside), len(inside)))
    p, f = jumps(outside, inside, dm, ds)
    b = as_numpy(evaluate_field(bd, inside, ds, kappa=k)[0]) if len(bd) else np.empty(0)
    direction = np.r_[as_numpy(p), w * as_numpy(f), bd_scale * b] * weights
    step = np.clip(
        -np.dot(residual * weights, direction) / max(np.dot(direction, direction), 1e-30), 0, 1.0
    )
    if not np.isfinite(step) or step <= 0:
        return None
    dm, ds = step * dm, step * ds
    if stage:
        dm[: len(cm)] += cm
        ds[: len(cs)] += cs
        if add_per_side is not None and stage == 2:
            # 预留内源名额给联合拟合后仍有通量峰值的面。边、角分层采点定位浅源。
            left = add_per_side - (len(inside) - len(si))
            refined = _fit_flux_layer(
                problem,
                mesh,
                (dm, ds, inside, outside),
                atoms,
                charges,
                alpha,
                clearance,
                stage + 1,
                seed + 1,
                add=left > 0,
                max_new=left,
            )
            if refined is not None:
                return refined
        return dm, ds, inside, outside
    return torch.cat((cm, dm)), torch.cat((cs, ds)), torch.cat((si, inside)), torch.cat((so, outside))


def _source_projection(x, normals, samples, centers, near, kappa, flux_weight):
    """用同侧近邻逼近每个基的电势和法向通量列，返回局部误差平方与重分配权重。"""
    error, weights = np.empty(len(centers)), np.empty(near.shape)
    diagonal = np.arange(near.shape[1])
    for start in range(0, len(centers), 128):
        batch = slice(start, start + 128)
        z, neighbors = centers[batch], centers[near[batch]]
        points = samples[batch]
        offsets = x[points][:, :, None, :] - np.concatenate((z[:, None], neighbors), axis=1)[:, None]
        inv = 1 / np.linalg.norm(offsets, axis=-1).clip(1e-12)
        phi = np.exp(-kappa / inv) * inv  # 各列共享的 1/(4π) 不影响局部解或排序。
        dn = flux_weight * phi * (kappa + inv) * inv * np.einsum("bpjd,bpd->bpj", offsets, normals[points])
        columns = np.concatenate((phi, dn), axis=1)
        a, b = columns[:, :, 1:], columns[:, :, 0]
        # 近场拟合同时温和惩罚一阶矩偏移；总系数由下方等式约束精确保持。
        displacement = neighbors - z[:, None]
        radius = np.linalg.norm(displacement, axis=2).max(1).clip(1e-12)
        moment = displacement * (0.08 * np.linalg.norm(b, axis=1) / radius)[:, None, None]
        gram = a.swapaxes(1, 2) @ a + moment @ moment.swapaxes(1, 2)
        ridge = 0.0001 * gram.diagonal(axis1=1, axis2=2).mean(1).clip(1e-30)
        gram[:, diagonal, diagonal] += ridge[:, None]
        rhs = np.einsum("bpi,bp->bi", a, b)
        # 两个右端分别给出无约束解与约束方向，施加 sum(w)=1。
        sol = np.linalg.solve(gram, np.stack((rhs, np.ones_like(rhs)), axis=-1))
        free, direction = sol[:, :, 0], sol[:, :, 1]
        w = free + direction * ((1 - free.sum(1)) / direction.sum(1))[:, None]
        residual = b - np.einsum("bpj,bj->bp", a, w)
        error[batch] = np.einsum("bp,bp->b", residual, residual)
        weights[batch] = w
    return error, weights


@torch.no_grad()
def prune_redundant_sources(mesh, state, kappa, em, es, flux_weight, fraction, seed):
    """在训练配点上按删除造成的场扰动排序，分批向保留的同侧近邻重分配系数。"""
    if not 0 <= fraction < 1:
        raise ValueError("源点删除比例须在 [0,1) 内")
    if not fraction:
        return state
    x, n, _, _ = _source_fit_points(mesh, seed, 2, stratified=True)
    surface = cKDTree(x)
    result = []
    for c, centers, k, eps in ((state[0], state[3], 0.0, em), (state[1], state[2], kappa, es)):
        coeff, z = as_numpy(c), as_numpy(centers)
        target = len(c) - int(fraction * len(c))
        if len(c) == target:
            result.append((c, centers))
            continue
        width = min(8, target)
        samples = surface.query(z, k=min(len(x), 96))[1].reshape(len(z), -1)
        while len(z) > target:
            adjacent = cKDTree(z).query(z, k=width + 1)[1]
            near = np.asarray([row[row != i][:width] for i, row in enumerate(adjacent)])
            error, w = _source_projection(x, n, samples, z, near, k, eps * flux_weight)
            order = np.argsort(coeff**2 * error, kind="stable")
            keep, protected = np.ones(len(z), bool), np.zeros(len(z), bool)
            count = min(len(z) - target, max(1, round(0.07 * len(z))))
            for i in order:
                if not protected[i] and keep[near[i]].all():
                    keep[i] = False
                    protected[near[i]] = True
                    count -= 1
                    if count == 0:
                        break
            # 本批被替代的基与接收其系数的基不重叠；同一近邻可接收多份贡献。
            updated = coeff.copy()
            np.add.at(updated, near[~keep], coeff[~keep, None] * w[~keep])
            coeff, z, samples = updated[keep], z[keep], samples[keep]
        result.append(
            (
                as_tensor(coeff, device=c.device, dtype=c.dtype),
                as_tensor(z, device=centers.device, dtype=centers.dtype),
            )
        )
    return result[0][0], result[1][0], result[1][1], result[0][1]


@torch.no_grad()
def lasso_prune(
    pts,
    normals,
    rhs_phi,
    rhs_flux,
    model,
    weights,
    kappa,
    e_m,
    e_s,
    bd_pts=None,
    u_bd=None,
    boundary_weight=1.0,
    strength=0.002,
    width=96,
    indices=None,
):
    """固定中心及强基，对两侧弱基联合做列归一化 Lasso，再对非零支撑去偏。"""
    cm, cs = model.c_m.detach(), model.c_s.detach()
    # 每侧至少留一个基。小工作集使每 100 次更新无需形成全基 Gram 矩阵。
    if indices is None:
        im = cm.abs().argsort()[: min(width, len(cm) - 1)]
        js = cs.abs().argsort()[: min(width, len(cs) - 1)]
    else:
        im, js = indices
    if not (len(im) + len(js)):
        return cm, cs
    um, hm = compute_basis(pts, model.center_out[im], normals)
    us, hs = compute_basis(pts, model.center_in[js], normals, kappa)
    phi, flux = model(pts, normals)
    rows = [weights[0] * torch.cat((um, -us), 1), weights[1] * torch.cat((e_m * hm, -e_s * hs), 1)]
    residual = [weights[0] * (rhs_phi - phi), weights[1] * (rhs_flux - flux)]
    if bd_pts is not None:
        ub, _ = compute_basis(bd_pts, model.center_in[js], kappa=kappa)
        pred, _ = compute_basis_chunked(bd_pts, model.center_in, cs, kappa=kappa)
        rows.append(boundary_weight * torch.cat((ub.new_zeros(len(ub), len(im)), ub), 1))
        residual.append(boundary_weight * (u_bd - pred))
    a = torch.cat(rows)
    scale = a.norm(dim=0).clamp_min(1e-30)
    a.div_(scale)
    z = torch.cat((cm[im], cs[js])) * scale
    b = torch.cat(residual) + a @ z
    gram, corr = a.T @ a, a.T @ b
    # Gram 的绝对行和上界给出安全步长。热启动加速近端梯度迭代。
    h = gram.abs().sum(1).max().clamp_min(1).reciprocal()
    penalty = strength * torch.hypot(weights[0] * rhs_phi.norm(), weights[1] * rhs_flux.norm())
    y = z
    for k in range(48):
        trial = y + h * (corr - gram @ y)
        new = trial.sign() * (trial.abs() - h * penalty).clamp_min(0)
        y, z = new + (k / (k + 3)) * (new - z), new
    keep = z != 0
    if keep.all():
        return cm, cs
    # 去除 L1 收缩偏差；最小二乘只对小工作集求解。
    if keep.any():
        ak = a[:, keep]
        z[keep] = torch.linalg.lstsq(ak.cpu(), b.cpu(), driver="gelsy", rcond=1e-10).solution.to(z)
    out_m, out_s = cm.clone(), cs.clone()
    out_m[im], out_s[js] = (z / scale).split((len(im), len(js)))
    return out_m, out_s


def spaced_nms_indices(points, scores, count, radius=0.3):
    """按分数从高到低选择，并排除半径 radius 内的重复锚点。"""
    if count <= 0 or radius < 0:
        raise ValueError("count 必须为正，radius 不能为负")
    points = as_numpy(points, np.float64)
    scores = as_numpy(scores, np.float64)
    order = np.argsort(-scores, kind="stable")  # 先由大到小排序
    blocked = ~np.isfinite(scores)
    tree = cKDTree(points)  # 建立kdtree, 方便查找
    selected = []
    for i in order:  # 找当前最高分点 i, 选它, 然后把它半径 radius 内所有候选全部屏蔽
        if blocked[i]:
            continue
        selected.append(int(i))
        if len(selected) == count:
            break
        blocked[tree.query_ball_point(points[i], radius, p=2)] = True
    return np.asarray(selected, dtype=np.int64)
