"""高斯特解的系数更新与第三阶段联合优化。所有增基轮次共用满电荷时冻结的残差尺度。"""
import time, math
import numpy as np
import torch
from types import SimpleNamespace
from optim import fields
from optim import normal
from optim import joint
from optim import picard
from optim import residuals as eq
from optim.selection import dictionary, rank, pursue

BOX_POLES = 1176
RAMP = 4.0
MAX_MOLECULAR = 20000


def scales(s, p, f):
    # 重新定标前先撤销原来的溶剂分区权重，防止每档重复加权。
    if hasattr(p, "pde_weight"):
        f.r[3] /= p.pde_weight
    sc, zones, _ = eq.scale_problem(s, p, f)
    return sc, zones


def project(s, p, f, sc, pool):
    """冻结右端并先做正交投影。仅取支撑，避免直接写入很大的中间系数。"""
    z, w = dictionary(s, p, f, sc, pool)
    so, si = fields.grow(s, p, f, sc, s.limit)
    old = eq.snap(s)
    empty = s.src_in[:0]
    eq.append(s, empty, empty, z, w, empty)
    H, b = normal.projection(s, p, f, sc)
    E = sum((eq.rms(f.r[j]) / sc[j]) ** 2 for j in (3, 4))
    ids, remaining = pursue(H, b, E)
    del H, b
    eq.revert(s, old)
    eq.append(s, so, si, z[ids], w[ids], fields.box_sources(s, BOX_POLES))
    return dict(
        pool=len(w), retained=len(ids), rhs_initial=E, rhs_regularized=remaining, initial_pairs=len(so)
    )


def score_val(s, val, corner, sc, masks, zones):
    v = fields.fields(s, val)
    stats = eq.val_score(v, sc, masks, zones)
    c = fields.fields(s, corner)
    stats.update(corner_Iu=eq.rms(c.r[0]) / eq.rms(c.ref[0]), corner_Id=eq.rms(c.r[1]) / eq.rms(c.ref[1]))
    stats["loss"] += 0.5 * sum((eq.rms(c.r[j]) ** 2 - eq.rms(v.r[j]) ** 2) / sc[j] ** 2 for j in (0, 1))
    return stats


def loss(f, sc):
    return eq.measure(f, sc)["loss"]


def refit(s, p, f, sc):
    """全局系数步。固定几何，通过折半同时检查预测降幅与实际训练降幅。"""
    A = fields.active(s, p)
    saved = eq.snap(s)
    before = loss(f, sc)
    delta, linear, quad, info = normal.coefficient_step(s, p, f, A, sc)
    if not torch.isfinite(delta).all():
        raise ArithmeticError("nonfinite direction")
    for j in range(7):
        alpha = 2.0 ** (-j)
        predicted = alpha * (linear - alpha * quad)
        if predicted <= 0:
            continue
        eq.revert(s, saved)
        fields.apply(s, A, delta * alpha)
        new = fields.fields(s, p)
        actual = before - loss(new, sc)
        ratio = actual / predicted
        if np.isfinite(ratio) and ratio > 0:
            return new, dict(**info, rho=ratio, alpha=alpha, gain=actual, model_gain=predicted)
    eq.revert(s, saved)
    return f, dict(**info, rho=0.0, alpha=0.0, gain=0.0, model_gain=0.0)


def enrich(s, p, f, sc, pool, batch):
    # 溶剂强残差与两项界面跳跃的归一化范数决定分配比例。
    err = [eq.rms(v) / q for v, q in zip(f.r, sc)]
    source = math.hypot(*err[3:])
    interface = math.hypot(*err[:2])
    nz = max(1, min(batch - 2, round(batch * source / (source + interface))))
    z, w, info = rank(s, p, f, sc, pool, nz)
    so, si = fields.grow(s, p, f, sc, (batch - nz) // 2)
    eq.append(s, so, si, z, w, s.src_in[:0])
    return info


@torch.no_grad()
def fit(s, reused=False):
    start = time.perf_counter()
    s.initialize()
    s.screen_depth = 1.25 * float(np.median(s.mesh.edges_unique_length))
    mem = 0.64 * min(8_000_000_000, torch.cuda.get_device_properties(0).total_memory)
    cap = math.floor(math.sqrt(mem / (6 * 8)))
    extended_cap = math.floor(math.sqrt(mem / (3 * 8)))
    p = eq.points(s, eq.TRAIN_SEED, True)
    if len(p.x) < 3 * min(cap, len(s.coefficients)):
        eq._densify(s, p)
    eq.rebalance(p, len(s.mesh.vertices))
    val = eq.points(s, eq.VALIDATION_SEED, False)
    masks = eq.groups(s, val)
    x, n = eq.independent_corners(s)
    corner = SimpleNamespace(x=x, n=n, v=val.v[:1], b=val.b[:1], gb=val.gb[:1], ratio=p.ratio)
    corner.g, corner.dg = s._G(x, n)
    s.limit = math.ceil(math.sqrt(3 * len(p.x) + len(p.v) + len(p.b)))
    pool = (cap - 4 * s.limit - BOX_POLES) // 2
    if pool < 3:
        raise ValueError("Insufficient active budget")
    s.load = 1.0
    f = fields.fields(s, p)
    s.load = min(1.0, RAMP / max(float(f.v.abs().max()), 1.0))
    f = fields.fields(s, p)
    sc, zones = scales(s, p, f)
    history = []
    best = None
    checkpoint = None

    sweep_count = 0

    def update(s, p, f, sc, *, correct=False):
        """一次修正覆盖全部活动参数。正、反顺序交替，减少扫描顺序造成的偏差。"""
        nonlocal sweep_count
        f, meta = joint.block_lm(s, p, f, sc, sweep=levels + 1 + sweep_count)
        sweep_count += 1
        meta["sweep"] = sweep_count
        if correct:
            # 仅在一个中间载荷仍不足以推进到满载荷时，提前恢复跨块系数耦合。
            # 各分子共用此规则，不读算例名、APBS 或任何独立测试指标。
            f, _ = refit(s, p, f, sc)
        return f, meta

    def nfit():
        A = fields.active(s, p)
        return len(A.l) + len(A.r) + len(s.sphere_sources) + len(s.centers)

    def record(stage, extra=None, eligible=False):
        nonlocal best, checkpoint
        if s.lm_all:
            for points in (val, corner):
                vars(points).pop("frozen", None)
        stats = score_val(s, val, corner, sc, masks, zones)
        row = dict(
            stage=stage,
            load=s.load,
            seconds=time.perf_counter() - start,
            sources=eq.size(s),
            train=loss(f, sc),
            **stats,
        )
        if extra:
            row.update(extra)
        if not math.isfinite(row["loss"]) or not math.isfinite(row["train"]):
            raise ArithmeticError("Nonfinite physical residual at " + stage)
        if eligible and (best is None or row["loss"] < best["loss"]):
            best = row
            checkpoint = eq.snap(s)
        print(
            f"{stage:14s} t={s.load:.4f} N={eq.size(s)} G={len(s.centers)} "
            f"train={row['train']:.6g} val={row['loss']:.6g} Iu={row['Iu']:.5g} Id={row['Id']:.5g} "
            f"R2_RMS={row['R2_rms']:.6g} elapsed={row['seconds']:.1f}s",
            flush=True,
        )
        history.append(row)
        return row

    record("linear")
    record("project", project(s, p, f, sc, pool))
    # 继续加载非线性项。t=1 时对应原始 NPB，不缩放最终电势。
    levels = 0
    while s.load < 1.0:
        f, meta = picard.solve(s, p, f, sc, f"load{levels}")
        record(f"load{levels}", meta)
        t = min(1.0, s.load + RAMP / max(1.0, float(f.v.abs().max())))
        if t <= s.load or levels > 40:
            raise ArithmeticError("Continuation stalled")
        s.load = t
        f = fields.fields(s, p)
        sc, zones = scales(s, p, f)
        levels += 1
    strong = levels > 1
    f, meta = picard.solve(s, p, f, sc, "full")
    record("full", meta)
    sc, zones = scales(s, p, f)
    prev = record("start_growth", eligible=True)
    batch = 2 * s.limit
    max_total = history[0]["sources"] + min(2 * len(s.mesh.faces), MAX_MOLECULAR) + len(s.sphere_sources)
    stop = "capacity"
    # 两段共用选基和阻尼规则。第一段允许截短末批，扩容段仅在可容纳完整新批时进入。
    phases = (("growth", cap), ("extend", extended_cap))
    for phase, capacity in phases:
        if phase == "extend":
            if stop != "capacity" or prev is not best or prev.get("elasticity", 0) <= 1:
                break
            torch.cuda.empty_cache()
        j = 0
        while batch >= 4 and capacity - nfit() >= 4:
            room = capacity - nfit()
            if phase == "extend":
                if batch > min(room, max_total - eq.size(s)):
                    stop = "insufficient room for another block"
                    break
                torch.cuda.empty_cache()
            batch = min(batch, room)
            old = eq.size(s)
            info = enrich(s, p, f, sc, pool, batch)
            added = eq.size(s) - old
            if not added:
                stop = "no admissible source"
                break
            try:
                f, meta = update(s, p, f, sc, correct=strong)
            except torch.cuda.OutOfMemoryError:
                if phase != "extend":
                    raise
                stop = "insufficient device memory"
                print("Insufficient GPU memory to extend. Restoring the best full-load model.", flush=True)
                break
            j += 1
            now = record(phase + str(j), dict(**meta, **info), eligible=True)
            eta = (1 - now["loss"] / prev["loss"]) * old / added
            now.update(added=added, elasticity=eta)
            prev = now
            if eta <= 1:
                stop = "validation gain per added basis"
                break
            batch = round(2 * s.limit * eta / (1 + eta))
    # The Jacobian of a new Gaussian's center and width vanishes at zero amplitude.
    # One final full sweep lets even the very last batch move at nonzero amplitude.
    eq.revert(s, checkpoint)
    if s.lm_all:
        vars(p).pop("frozen", None)
    f = fields.fields(s, p)
    f, meta = update(s, p, f, sc)
    record("last_joint", meta, eligible=True)

    # 从验证最优的满载荷模型出发。固定所有位置和宽度，只校正活动系数。
    eq.revert(s, checkpoint)
    if s.lm_all:
        vars(p).pop("frozen", None)
    f = fields.fields(s, p)
    block_peak = torch.cuda.max_memory_reserved() / 2**30
    torch.cuda.empty_cache()
    print(f"  Coupled refit of {nfit()} active coefficients", flush=True)
    f, meta = refit(s, p, f, sc)
    record("global_refit", meta, eligible=True)
    eq.revert(s, checkpoint)
    torch.cuda.synchronize()
    s.nonlinear_seconds = time.perf_counter() - start
    scans = [r for r in history if "sweep" in r]
    s.optimization = dict(
        selected_stage=best["stage"],
        global_refit_selected=best["stage"] == "global_refit",
        joint_sweeps=len(scans),
        picard_steps=sum(r.get("picard_steps", 0) for r in history),
        picard_accepted=sum(r.get("picard_accepted", 0) for r in history),
        picard_seconds=sum(r.get("picard_seconds", 0.0) for r in history),
        max_block_columns=max(r["max_block_dim"] for r in scans),
        min_lm_batch=min(r["smallest_row_batch"] for r in scans),
        coefficient_batch=meta["coefficient_rows"],
        coefficient_count=meta["coefficient_count"],
        cholesky_device=meta["factor_device"],
        lm_peak_reserved_GiB=block_peak,
        nonlinear_peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        predictor_reused=reused,
    )
    s.save()
    print(f"Selected {best['stage']}, {stop}, N={eq.size(s)}", flush=True)
