"""Generate or reuse LPB and NPB APBS references on a fixed cube."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
from filelock import FileLock

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.inputs import load_config, digest, write_json as write
from Eval.grid import Case, options, parse, reference_dir
from Eval.off_maps import (
    material,
    write_dx,
    dx_axes,
    input_blocks,
    box_from_deck,
    final_residual,
)
from Eval.points import features, sample, check_sample, SURFACE_RULE


def decks(c):
    result = input_blocks(load_config(c.yaml, c.problem))
    for key, block in result.items():
        for word, val in (("dime", str(c.n)), ("grid", format(c.h, ".16g"))):
            block, count = re.subn(
                rf"(?m)^[ \t]*{word}[ \t]+[^\n]+$", "    " + word + (" " + val) * 3, block
            )
            if count != 1:
                raise ValueError(f"Cannot set {word}")
        for a, b in zip(box_from_deck(block), c.axes):
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)
        result[key] = block
    return result


def executable(a):
    name = a.apbs_exe or os.getenv("APBS_EXECUTABLE")
    exe = shutil.which(name or "apbs")
    if not exe:
        raise FileNotFoundError("Set APBS_EXECUTABLE, --apbs-exe or PATH")
    return Path(exe).resolve()


def convert(src, dest, c):
    """流式转换 DX 为可 mmap 的 .npy，避免在内存同时展开两套三维势。"""
    with src.open("rb") as f:
        header = f.read(512).lower()
        if b"potential" not in header or not (b"kt/e" in header or b"kbt/e" in header):
            raise ValueError(f"Missing thermal potential units {src}")
        f.seek(0)
        for a, b in zip(dx_axes(f), c.axes):
            np.testing.assert_allclose(a, b, rtol=0, atol=2e-5)
        field = np.lib.format.open_memmap(dest, mode="w+", dtype="<f8", shape=(c.n,) * 3)
        offset = 0
        peak = 0
        while offset < field.size:
            raw = f.read(4 << 20)
            if not raw:
                break
            raw += f.readline()
            end = re.search(rb"(?m)^(attribute|component|object|#)", raw)
            part = np.fromstring(raw[: end.start()] if end else raw, sep=" ")
            if not np.isfinite(part).all() or not part.size:
                raise ValueError(f"Invalid potential {src}")
            field.reshape(-1)[offset : offset + len(part)] = part
            peak = max(peak, float(abs(part).max()))
            offset += len(part)
        if offset != field.size or peak == 0:
            raise ValueError(f"Missing/empty field {src}")
        field.flush()
        del field


def energy(log):
    m = re.search(
        r"Total electrostatic energy\s*=\s*([-+.eE\d]+)\s*kJ/mol", log.read_text(errors="replace")
    )
    if not m or not np.isfinite(float(m[1])):
        raise ValueError(f"Invalid energy in {log}")
    return float(m[1])


def solve(c, a, blocks, tmp):
    inside, edges = material(c.mesh, c.axes, c.domain["epsilon_1"], c.domain["epsilon_2"])
    for axis, key in enumerate(("ex", "ey", "ez")):
        write_dx(tmp / (key + ".dx"), c.axes, edges[axis], axis)
    del edges
    write_dx(tmp / "ion.dx", c.axes, (inside == 0).astype(np.uint8))
    shutil.copyfile(c.pqr, tmp / (c.mol + ".pqr"))
    np.save(tmp / "inside.npy", inside.astype(bool, copy=False))
    del inside
    meta = {}
    for key in ("shared", "vacuum"):
        d = tmp
        log = d / (key + ".log")
        print("  APBS", key, flush=True)
        (d / (key + ".in")).write_text(blocks[key], encoding="ascii")
        env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
        env["PATH"] = str(a.exe.parent) + os.pathsep + env.get("PATH", "")
        with log.open("wb") as f:
            rc = subprocess.run(
                [str(a.exe), key + ".in"], cwd=d, stdout=f, stderr=subprocess.STDOUT, env=env
            )
        if rc.returncode or re.search(
            "not converged|failed to converge|out of memory|unable to allocate",
            log.read_text(errors="replace"),
            re.I,
        ):
            raise RuntimeError(f"APBS failed {key}, see {d}")
        if key == "shared":
            meta["relative_residual"] = final_residual(d)
            shutil.copyfile(d / "io.mc", tmp / "shared.mc")
        meta[key + "_kj_mol"] = energy(log)
        raw = d / (key + ".dx" if key == "shared" else "phi_vacuum_" + c.mol + ".dx")
        if not raw.exists() and (d / (raw.stem + "-PE0.dx")).exists():
            raw = d / (raw.stem + "-PE0.dx")
        convert(raw, tmp / ("wet.npy" if key == "shared" else "vacuum.npy"), c)
    meta["Gsolv_reference_kcal_mol"] = (meta["shared_kj_mol"] - meta["vacuum_kj_mol"]) / 4.184
    meta["source"] = str(a.exe)
    return meta


def build(c, a, blocks):
    import psutil

    nodes = c.n**3
    if nodes > 2**31 - 1:
        print("Warning: check APBS large-index support before using this grid.", flush=True)
    if psutil.virtual_memory().available < 20 * nodes:
        raise MemoryError("Insufficient host RAM even for material-map construction")
    if shutil.disk_usage(c.path).free < 55 * nodes:
        raise OSError("Insufficient space for APBS working files")
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=c.path, prefix="work_") as temp:
        tmp = Path(temp)
        try:
            meta = solve(c, a, blocks, tmp)
            for key in ("wet", "vacuum", "inside"):
                setattr(c, key, np.load(tmp / (key + ".npy"), mmap_mode="r"))
            if any(np.take(c.inside, [0, -1], axis=i).any() for i in range(3)):
                raise ValueError("Solute touches bounding box")
            print("  Recovering OFF and atomic potentials", flush=True)
            field_hash = {k: digest(tmp / (k + ".npy")) for k in ("wet", "vacuum", "inside")}
            ref_id = hashlib.sha256(
                (c.id + "".join(field_hash.values()) + SURFACE_RULE).encode()
            ).hexdigest()
            # 参考数据最后才原子发布，失败时旧目录不会获得“完成”标记。
            output = c.path
            c.path = tmp
            try:
                quality = features(c, ref_id)
            finally:
                c.path = output
            del c.inside, c.wet, c.vacuum
            keep = [
                "wet.npy",
                "vacuum.npy",
                "inside.npy",
                "sites.npz",
                "shared.in",
                "vacuum.in",
                "shared.log",
                "vacuum.log",
                "shared.mc",
            ]
            meta.update(
                pbe_model=c.problem,
                spec=c.spec,
                id=c.id,
                ref_id=ref_id,
                sha256=field_hash,
                sites_sha256=digest(tmp / "sites.npz"),
                reconstruction=quality,
                elapsed_seconds=time.perf_counter() - start,
            )
            for name in keep:
                (tmp / name).replace(c.path / name)
            write(c.path / "reference.json", meta)
        except Exception:
            for p in tmp.glob("*.log"):
                shutil.copyfile(p, c.path / ("failed_" + p.name))
            raise


def run(c, a):
    b = decks(c)
    print(c.problem, c.key, "V", len(c.mesh.vertices), "atoms", len(c.atoms), flush=True)
    if a.check:
        if (c.path / "reference.json").is_file():
            meta = c.load()
            if digest(c.path / "sites.npz") != meta["sites_sha256"]:
                raise ValueError("Reference sites have changed")
            if a.mode == "sample" and c.samples.is_file():
                check_sample(c, meta["ref_id"])
        print("  input OK", "cached" if (c.path / "reference.json").exists() else "pending")
        return
    c.path.mkdir(parents=True, exist_ok=True)
    with FileLock(str(c.path / "reference.lock"), timeout=0):
        if not (c.path / "reference.json").exists():
            build(c, a, b)
        meta = c.load()
        if digest(c.path / "sites.npz") != meta["sites_sha256"]:
            raise ValueError("Reference sites have changed")
        if a.verify:
            for name, h in meta["sha256"].items():
                if digest(c.path / (name + ".npy")) != h:
                    raise ValueError(f"Field hash mismatch {name}")
        if a.mode == "sample":
            if not c.samples.exists():
                sample(c, meta["ref_id"])
            check_sample(c, meta["ref_id"])
        print("  ready", c.path, f"G_solv = {meta['Gsolv_reference_kcal_mol']:.9f} kcal/mol", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument(
        "--problem",
        "--equation",
        type=str.lower,
        default="nonlinear",
        choices=("linear", "nonlinear", "both", "all", "lpb", "npb", "lpbe", "npbe"),
        help="PB equation (default nonlinear). Use all to run both equations.",
    )
    p.add_argument("--apbs-exe", help="APBS binary (default APBS_EXECUTABLE or PATH)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--verify", action="store_true", help="Verify hashes of cached 3D arrays")
    a = parse(p)
    if a.threads < 1:
        p.error("threads must be positive")
    if a.mode == "sample" and (a.n - 2) ** 2 < 10000:
        p.error("Too few non-edge nodes per face. Use --mode full or a finer grid.")
    if a.problem in ("both", "all"):
        problems = ("linear", "nonlinear")
    else:
        problems = ("linear",) if a.problem in ("linear", "lpb", "lpbe") else ("nonlinear",)
    jobs = [(key, problem) for key in a.cases for problem in problems]
    if not a.check and any(
        not (reference_dir(a.root, a.n, key, problem) / "reference.json").exists() for key, problem in jobs
    ):
        a.exe = executable(a)
    failures = []
    for i, (key, problem) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}]", end=" ", flush=True)
        try:
            run(Case(key, a, problem), a)
        except Exception as exc:
            print(f"FAILED {problem} {key} {type(exc).__name__}: {exc}", flush=True)
            failures.append(f"{problem}/{key}")
    if failures:
        raise SystemExit(f"Unfinished cases: {failures}")


if __name__ == "__main__":
    main()
