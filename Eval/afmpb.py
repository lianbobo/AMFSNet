"""LPB reference on the independent NanoShaper mesh, with decay at infinity."""
import argparse
import gzip
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from filelock import FileLock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.inputs import (
    ROOT,
    checked_inputs,
    digest,
    geometry,
    pqr_atoms,
    select_cases,
    KB,
    NA,
    load_config,
)
from Eval.grid import atomic_npz

MESH = ROOT / "Eval" / "mesh16"
RT = KB * NA * 300 / 4184


def format_pqr(source):
    # AFMPB reads from byte 30 of each 100-byte line and requires a final newline.
    # Preserve the exact five numeric fields and atom order, including neutral sites.
    lines = []
    for line in source.read_text().splitlines():
        row = line.split()
        if not row or row[0] not in ("ATOM", "HETATM"):
            continue
        values = list(map(float, row[-5:]))
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite input")
        numeric = " ".join(format(v, ".15g") for v in values)
        if list(map(float, numeric.split())) != values:
            raise ValueError("PQR precision loss")
        prefix = f"ATOM  {len(lines)+1:5d}  {row[2][:3]:3} {row[3][:3]:3} {row[-6][-5:]:>5}"
        record = prefix.ljust(31) + numeric
        if len(record) > 97 or list(map(float, record[30:].split())) != values:
            raise ValueError("Invalid PQR record")
        lines.append(record)
    if not lines:
        raise ValueError(source)
    return "\n".join(lines) + "\n"


def project(name, work, config):
    """Piecewise linear interpolation on the nearest refined triangle of each OFF vertex."""
    with np.load(MESH / (name + ".npz"), allow_pickle=False) as m:
        if digest(work / "surface.off") != str(m["fine_hash"]) or digest(geometry(config)[1]) != str(
            m["mesh_hash"]
        ):
            raise ValueError("Wrong mesh for the stored closest-face projection")
        face, w = m["faces"], m["weights"]
    with (work / "surface.off").open() as f:
        if f.readline().strip() != "OFF":
            raise ValueError("Expected an OFF file")
        nv, nf, _ = map(int, f.readline().split())
        xyz = np.loadtxt(f, max_rows=nv)
        tri = np.loadtxt(f, dtype=np.int32, max_rows=nf, usecols=(1, 2, 3))
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-10)
    if (face < 0).any() or (face >= nf).any() or (w < -1e-6).any():
        raise ValueError("Invalid barycentric coordinates")
    surface = np.loadtxt(work / "surface.dat", skiprows=2, max_rows=nv, ndmin=2)
    np.testing.assert_allclose(surface[:, 1:4], xyz, atol=5.1e-5, rtol=0)
    charge = np.loadtxt(work / "charges.txt", skiprows=1, ndmin=2)
    np.testing.assert_allclose(charge[:, 1:4], pqr_atoms(geometry(config)[0])[:, :3], atol=5.1e-5, rtol=0)
    total = np.sum(w * surface[tri[face], -1], axis=1) / RT
    if not np.isfinite(total).all() or not np.isfinite(charge).all():
        raise ValueError("Nonfinite AFMPB output")
    return total, charge[:, -1] / RT


def solve(name, config, dest, program, threads):
    hashes = checked_inputs(config)
    d = load_config(config)["domain"]
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "reference.npz"
    with FileLock(str(dest / "solve.lock"), timeout=0), tempfile.TemporaryDirectory(dir=dest) as tmp:
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                if str(data["mesh_hash"]) != hashes["off"] or str(data["pqr_hash"]) != hashes["pqr"]:
                    raise ValueError("Incompatible AFMPB cache")
                return float(data["energy"])
        exe = shutil.which(program or os.environ.get("AFMPB_EXECUTABLE", "afmpb"))
        if not exe:
            raise FileNotFoundError("Set --afmpb-exe or AFMPB_EXECUTABLE")
        work = Path(tmp)
        with gzip.open(MESH / (name + ".off.gz"), "rb") as src, (work / "surface.off").open("wb") as f:
            shutil.copyfileobj(src, f)
        (work / "molecule.pqr").write_text(format_pqr(geometry(config)[0]), encoding="ascii", newline="\n")
        deck = f"""epsmol {d['epsilon_1']}
epssol {d['epsilon_2']}
concentration {1000*d['concentration']:.15g}
temperature {d['T']}
pqr molecule.pqr
meshfile surface.off off
logfile out.log
threads {threads}
writeSurfacePotential surface.dat
writeReactionField charges.txt
"""
        (work / "input.txt").write_text(deck, encoding="ascii", newline="\n")
        start = time.perf_counter()
        with (dest / "console.log").open("wb") as log:
            subprocess.run(
                [str(Path(exe).resolve()), "input.txt"],
                cwd=work,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        elapsed = time.perf_counter() - start
        log = (work / "out.log").read_text(errors="replace")
        status = re.search(r"GMRES solver exits with status:\s*(\d+)", log)
        if not status or int(status[1]):
            raise ValueError("AFMPB did not converge")
        match = re.search(
            r"polar:\s*([+.\deE-]+)\s*kcal", (dest / "console.log").read_text(errors="replace")
        )
        energy = float((match or re.search(r"\bpolar part:\s*([+.\deE-]+)", log))[1])
        if not np.isfinite(energy):
            raise ValueError("Nonfinite energy")
        total, charge = project(name, work, config)
        atomic_npz(
            path,
            energy=energy,
            total=total,
            charge_reaction=charge,
            seconds=elapsed,
            mesh_hash=hashes["off"],
            pqr_hash=hashes["pqr"],
            boundary="decay_at_infinity",
        )
        return energy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", nargs="+", default=["all"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--afmpb-exe")
    p.add_argument("--root", type=Path, default=ROOT / "Eval/references")
    a = p.parse_args()
    if a.threads < 1:
        p.error("threads must be positive")
    for name, config in select_cases(a.case):
        print("AFMPB 16x", name, flush=True)
        print(solve(name, config, a.root / "afmpb" / name, a.afmpb_exe, a.threads), "kcal/mol", flush=True)


if __name__ == "__main__":
    main()
