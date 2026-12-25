"""复用正式版的 OFF 边交点求积、APBS 配置解析与 OpenDX 读写约定。"""
from pathlib import Path
from string import Template
import os
import math
import re
import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent


@njit(cache=os.name != "nt")
def _crossings(triangles, n):
    """沿每条 z 向网格线累计三角面有向交点。返回节点的内外掩码，以及每条 z 向网格边位于分子内部的长度分数；交换坐标轴后可处理 x、y。"""
    events = np.zeros((n, n, n), np.int8)
    partial = np.zeros((n, n, n), np.float32)
    for t in triangles:
        a, b, c = t
        u, v = b - a, c - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1e-12:
            continue
        sign = 1 if det < 0 else -1
        for i in range(max(0, math.ceil(t[:, 0].min() - 1e-7)), min(n, 1 + math.floor(t[:, 0].max()))):
            for j in range(max(0, math.ceil(t[:, 1].min() - 3e-8)), min(n, 1 + math.floor(t[:, 1].max()))):
                # Perturb the ray transversely to break shared-edge/vertex ties.
                x, y = i + 1e-7 - a[0], j + 3e-8 - a[1]
                s, r = (x * v[1] - y * v[0]) / det, (u[0] * y - u[1] * x) / det
                if s >= 0 and r >= 0 and r + s < 1:
                    z = a[2] + s * u[2] + r * v[2]
                    k = math.floor(z)
                    events[i, j, k] += sign
                    partial[i, j, k] += sign * (1 - (z - k))
    inside = np.empty_like(events)
    for i in range(n):
        for j in range(n):
            winding = 0
            for k in range(n):
                inside[i, j, k] = winding != 0
                partial[i, j, k] = min(1.0, abs(winding + partial[i, j, k]))
                winding += events[i, j, k]
            if winding != 0:
                raise ValueError("OFF ray did not exit the surface")
    return inside, partial


def material(mesh, axes, e1, e2):
    """按 OFF 三角面与网格边的交点计算节点分区和三个方向的介电常数。"""
    n = len(axes[0])
    origin = np.array([a[0] for a in axes])
    h = axes[0][1] - axes[0][0]
    tri = (mesh.triangles - origin) / h
    if tri.min() <= 0 or tri.max() >= n - 1:
        raise ValueError("The APBS box must strictly enclose the OFF surface")
    edges = []
    for axis in range(3):
        order = [(axis + 1) % 3, (axis + 2) % 3, axis]
        inside, fraction = _crossings(np.ascontiguousarray(tri[:, :, order]), n)
        dielectric = 1 / (fraction / e1 + (1 - fraction) / e2)
        edges.append(np.ascontiguousarray(dielectric.transpose(np.argsort(order))))
    return inside.astype(bool), edges


def write_dx(path, axes, values, shift_axis=None):
    """写 APBS 标量网格。介电系数的原点沿相应方向偏移半个网格间距，节点上的离子掩码使用原始网格原点。"""
    h = axes[0][1] - axes[0][0]
    origin = np.array([a[0] for a in axes])
    if shift_axis is not None:
        origin[shift_axis] += h / 2
    size = " ".join(map(str, values.shape))
    with path.open("wb") as f:
        header = [
            f"object 1 class gridpositions counts {size}",
            "origin " + " ".join(f"{x:.10f}" for x in origin),
        ]
        for step in h * np.eye(3):
            header.append("delta " + " ".join(f"{x:.10f}" for x in step))
        header += [
            f"object 2 class gridconnections counts {size}",
            f"object 3 class array type double rank 0 items {values.size} data follows",
        ]
        f.write(("\n".join(header) + "\n").encode())
        flat = values.ravel()
        for start in range(0, len(flat), 200000):
            block = flat[start : start + 200000]
            # Large solvent runs contain a single value. Only format it once.
            ends = np.r_[np.flatnonzero(block[:-1] != block[1:]) + 1, len(block)]
            begin = 0
            for end in ends:
                f.write((f"{block[begin]:.9g}\n".encode()) * int(end - begin))
                begin = end
        f.write(
            b'attribute "dep" string "positions"\nobject "material" class field\n'
            b'component "positions" value 1\ncomponent "connections" value 2\ncomponent "data" value 3\n'
        )


def final_residual(out):
    """从 APBS 的 io.mc 读取最后一个迭代相对残差，核对收敛后才允许复用溶液场。"""
    diagnostic = (out / "io.mc").read_text(errors="replace")
    result = re.findall(r"Vprtstp: relative residual = ([-+.\dEe]+)", diagnostic)
    if not result or not 0 <= float(result[-1]) <= 1e-6:
        raise RuntimeError(f"APBS solvent solve did not meet its tolerance. See {out}/io.mc")
    return float(result[-1])


def input_blocks(problem):
    """从输入模板展开共享溶剂与均质真空的两份输入。检查电解质价态、盐浓度及电荷离散方式，保证参考场与连续模型的参数可配对。"""
    d = problem["domain"]
    equation = {"linear": "lpbe", "nonlinear": "npbe"}[problem["config"]["pbe_model"]]
    template = (HERE / "apbs.in.template").read_text(encoding="utf8")
    deck = Template(template).substitute(
        MOLECULE=d["molecule"],
        PBE_EQUATION=equation,
        CONCENTRATION=d["concentration"],
        EPSILON_1=d["epsilon_1"],
        EPSILON_2=d["epsilon_2"],
        TEMPERATURE=d["T"],
    )
    deck = "\n".join(line.split("#")[0].rstrip() for line in deck.splitlines())
    deck = re.sub(r"(?m)^(\s*srad)\s+\S+", rf'\g<1> {problem["mesh"]["probe_radius"]}', deck)
    prefix = deck.split("elec name")[0]
    blocks = re.findall(r"(?ms)^elec name (\w+)\s*\n(.*?^end$)", deck)
    if [name for name, _ in blocks] != ["pbe", "vacuum"]:
        raise ValueError("Expected independent total and vacuum calculations")
    total_keywords = [line.split() for line in blocks[0][1].splitlines() if line.strip()]
    for required in ([equation], ["mg-manual"], ["bcfl", "mdh"], ["chgm", "spl2"]):
        if required not in total_keywords:
            raise ValueError(f"Unsupported {equation} APBS input. Expected {required}")
    ions = [(float(row[2]), float(row[4]), float(row[6])) for row in total_keywords if row[0] == "ion"]
    if sorted(ions) != [(-1.0, d["concentration"], 0.0), (1.0, d["concentration"], 0.0)]:
        raise ValueError("The two-region PB model requires symmetric monovalent salt and zero Stern radius")
    total, vacuum = (prefix + f"elec name {name}\n" + body + "\nquit\n" for name, body in blocks)
    shared = total.replace("\nend\n", "\n    diel dx ex.dx ey.dx ez.dx\n    kappa dx ion.dx\nend\n", 1)
    shared, n_use = re.subn(r"(?m)^(\s*mol 1)$", r"\1\n    usemap diel 1\n    usemap kappa 1", shared)
    shared, n_write = re.subn(r"write pot dx \S+", "write pot dx shared", shared)
    if n_use != 1 or n_write != 1 or "diel dx ex.dx ey.dx ez.dx" not in shared:
        raise ValueError("Could not configure shared OFF material maps in the APBS input")
    vacuum_rows = [line.split() for line in blocks[1][1].splitlines() if line.strip()]
    permittivities = [float(row[1]) for row in vacuum_rows if row[0] in ("pdie", "sdie")]
    if (
        permittivities != [d["epsilon_1"]] * 2
        or any(row[0] == "ion" for row in vacuum_rows)
        or ["chgm", "spl2"] not in vacuum_rows
        or ["lpbe"] not in vacuum_rows
    ):
        raise ValueError("Vacuum requires constant solute permittivity, spl2 charges and zero salt")
    return {"shared": shared, "vacuum": vacuum}


def box_from_deck(deck):
    """从 dime、grid、gcent 构造包含两端边界节点的三根坐标轴。坐标跨度等于 (N−1)h。"""

    def numbers(key):
        return np.fromstring(re.search(rf"(?m)^\s*{key}\s+(.+)$", deck)[1], sep=" ")

    counts, step, center = numbers("dime").astype(int), numbers("grid"), numbers("gcent")
    if any(len(v) != 3 for v in (counts, step, center)):
        raise ValueError("Expected three APBS grid dimensions")
    if min(counts) < 3 or min(step) <= 0 or len(set(counts)) != 1 or len(set(step)) != 1:
        raise ValueError("Expected an isotropic APBS cube")
    return tuple(c + (np.arange(n) - (n - 1) / 2) * h for c, n, h in zip(center, counts, step))


def dx_axes(stream):
    """从原始 DX 头读取三根坐标轴，流停在数据区起点。仅评估模型 PDE 时无需读取参考势。"""
    shape, origin, count = None, None, None
    deltas = []
    for line in stream:
        if b"class gridpositions counts" in line:
            shape = tuple(map(int, line.split()[-3:]))
        elif line.startswith(b"origin"):
            origin = np.fromstring(line[6:], sep=" ")
        elif line.startswith(b"delta"):
            deltas.append(np.fromstring(line[5:], sep=" "))
        elif b"data follows" in line:
            count = int(re.search(rb"items\s+(\d+)", line)[1])
            break
    if (
        shape is None
        or len(shape) != 3
        or min(shape) < 1
        or origin is None
        or len(origin) != 3
        or np.shape(deltas) != (3, 3)
        or count != math.prod(shape)
    ):
        raise ValueError(f"Invalid dimensions in {stream.name}")
    step = np.diag(deltas)
    if not np.array_equal(deltas, np.diag(step)) or min(step) <= 0:
        raise ValueError(f"Invalid DX axes in {stream.name}")
    return tuple(origin[i] + step[i] * np.arange(n) for i, n in enumerate(shape))
