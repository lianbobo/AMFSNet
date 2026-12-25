"""Evaluate either distributed or newly trained AMFSNet checkpoints."""
import argparse
import csv
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.inputs import ROOT, HALF, checked_inputs, digest, select_cases, write_json
from Eval.grid import Case
from Eval.points import SURFACE_RULE, blocks, check_sample


class Norm:
    """Accumulate a relative L2 norm without holding a full grid in GPU memory."""

    def __init__(self):
        self.count = 0
        self.sq = self.abs = self.peak = self.ref = 0.0

    def add(self, error, target):
        r, y = map(lambda a: np.asarray(a, dtype=np.float64).reshape(-1), (error, target))
        if r.shape != y.shape or not np.isfinite(r).all() or not np.isfinite(y).all():
            raise ValueError("Invalid model or reference data")
        self.count += len(r)
        self.sq += float(r @ r)
        self.abs += float(np.abs(r).sum())
        self.peak = max(self.peak, float(np.max(np.abs(r))))
        self.ref += float(y @ y)

    def result(self):
        if not self.count:
            raise ValueError("Empty test region")
        return dict(
            count=self.count,
            rms=(self.sq / self.count) ** 0.5,
            mse=self.sq / self.count,
            max_abs=self.peak,
            l2=self.sq**0.5,
            rhs_l2=self.ref**0.5,
            relative_l2=(self.sq / self.ref) ** 0.5 if self.ref else None,
            mae=self.abs / self.count,
        )


def reference(a, name, path, problem, backend):
    """Build only missing reference data when --build is requested."""
    if backend == "afmpb":
        from Eval.afmpb import solve

        folder = a.root / "afmpb" / name
        if a.build:
            solve(name, path, folder, a.afmpb_exe, a.threads)
        if not (folder / "reference.npz").is_file():
            raise FileNotFoundError(f"No AFMPB reference in {folder}. Use --build or supply --root.")
        with np.load(folder / "reference.npz", allow_pickle=False) as z:
            hashes = checked_inputs(path)
            if str(z["mesh_hash"]) != hashes["off"] or str(z["pqr_hash"]) != hashes["pqr"]:
                raise ValueError("AFMPB and model geometries disagree")
            return (
                None,
                dict(
                    method="afmpb",
                    energy=float(z["energy"]),
                    boundary="decay_at_infinity",
                    rule="closest_triangle_P1",
                    mesh="16x",
                ),
                dict(z),
            )
    args = SimpleNamespace(
        n=a.dime,
        h=2 * HALF / (a.dime - 1),
        seed=a.sample_seed,
        root=a.root,
        mode=a.mode,
        apbs_exe=a.apbs_exe,
        threads=a.threads,
        verify=False,
        check=False,
    )
    c = Case(path.stem, args, problem)
    if a.build:
        from Eval.apbs import executable, run

        if not (c.path / "reference.json").exists():
            args.exe = executable(args)
        run(c, args)
    if not (c.path / "reference.json").is_file():
        raise FileNotFoundError(f"No APBS reference in {c.path}. Use --build or supply --root.")
    meta = c.load()
    if digest(c.path / "sites.npz") != meta["sites_sha256"]:
        raise ValueError("APBS targets do not match the reference record")
    if a.mode == "sample":
        check_sample(c, meta["ref_id"])
    with np.load(c.path / "sites.npz", allow_pickle=False) as z:
        if str(z["ref_id"]) != meta["ref_id"] or str(z["rule"]) != SURFACE_RULE:
            raise ValueError("Mismatched interface reconstruction")
        np.testing.assert_array_equal(z["xyz"], c.mesh.vertices)
        np.testing.assert_array_equal(z["atom_xyz"], c.atoms[:, :3])
        targets = {k: z[k] for k in ("total", "charge_reaction", "G", "xyz")}
    return (
        c,
        dict(
            method="apbs",
            energy=meta["Gsolv_reference_kcal_mol"],
            ref_id=meta["ref_id"],
            rule=SURFACE_RULE,
            mode=a.mode,
            dime=a.dime,
            spacing_A=c.h,
            sample_seed=a.sample_seed if a.mode == "sample" else None,
        ),
        targets,
    )


def compare(model, targets, c, mode, batch, nonlinear):
    from utils.basis import as_tensor, as_numpy, exact_u_bg
    import torch

    scores = {}

    def add(name, pred, truth):
        scores.setdefault(name, Norm()).add(pred - truth, truth)

    x = targets.get("xyz", np.asarray(model.mesh.vertices))
    g = targets.get("G")
    if g is None:
        g = as_numpy(model._G(as_tensor(x), as_tensor(np.zeros_like(x)))[0])
    inside = as_numpy(model.predict(x, side="interior"))
    outside = as_numpy(model.predict(x))
    phi = (inside + g + outside) * 0.5
    add("interface_total", phi, targets["total"])
    add("interface_reaction", phi - g, targets["total"] - g)
    add(
        "charge_reaction",
        as_numpy(model.predict(model.atom_coords, side="interior")),
        targets["charge_reaction"],
    )

    if c is not None:
        expected = c.n**3 if mode == "full" else 160000 + int(np.count_nonzero(c.inside))
        done = 0
        next_report = 10
        for region, idx in blocks(c, mode, batch):
            ix = tuple(idx.T)
            wet = c.wet[ix]
            x = as_tensor(c.xyz(idx))
            if region == "interior":
                u = as_numpy(model.predict(x, side="interior"))
                vac = c.vacuum[ix]
                add("interior_reaction", u, wet - vac)
                add("interior_total", u + vac, wet)
            elif region == "boundary":
                v = as_numpy(model.predict(x))
                mdh = exact_u_bg(
                    x, model.atom_coords, model.boundary_charges, model.alpha, model.kappa, model.e_s
                )
                add("boundary_total", v, wet)
                add("grid_D2", v, as_numpy(mdh))
            else:
                v, _, q = model._exterior_values(x, None, model.coefficients[model.n_in :])
                add("exterior_total", as_numpy(v), wet)
                rhs = model.kappa**2 * (torch.sinh(v) if nonlinear else v)
                residual = q + rhs - model.kappa**2 * v
                scores.setdefault("grid_R2", Norm()).add(as_numpy(residual), as_numpy(rhs))
            done += len(idx)
            if done * 100 >= expected * next_report:
                print(f"  grid {done}/{expected} ({done/expected:.0%})", flush=True)
                next_report += 10
        if done != expected:
            raise ValueError("Incomplete APBS grid coverage")
    return {key: val.result() for key, val in scores.items()}


def evaluate(a, name, path, problem):
    import torch
    from utils.model import Gaussian
    from utils.metrics import diagnostics

    backend = a.reference if a.reference != "auto" else ("afmpb" if problem == "linear" else "apbs")
    nonlinear = problem == "nonlinear"
    model_file = "Final_model.npz" if nonlinear else "Adam_linear.npz"
    folder = a.models / problem / name
    if not (folder / model_file).exists():
        folder = a.models / name
    if a.update and (
        (folder / "metrics.json").resolve().is_relative_to(ROOT / "results")
        or (not nonlinear and (folder / "Final_model.npz").exists())
    ):
        raise ValueError("Refusing to replace archived or nonlinear metrics with an incompatible report.")
    with np.load(folder / model_file, allow_pickle=False) as state:
        seed = int(state["seed"])
    c, meta, targets = reference(a, name, path, problem, backend)
    start = time.perf_counter()
    model = Gaussian(path, folder, seed)
    if nonlinear:
        model.restore()
    else:
        model.initialize()
    with torch.no_grad():
        metrics = diagnostics(model, nonlinear)
        regions = compare(model, targets, c, a.mode, a.batch, nonlinear)
    for k in ("grid_D2", "grid_R2"):
        if k in regions:
            metrics[problem][k] = regions.pop(k)
    energy = metrics["polar_solvation_energy"]
    target = meta["energy"]
    error = abs(energy["kcal_mol"] - target)
    rel = error / abs(target) if target else None
    energy.update({backend + "_kcal_mol": target}, abs_error_kcal_mol=error, relative_error=rel)
    if backend == "apbs":
        energy.update(shared_off_kcal_mol=target, shared_off_relative_difference=rel)
    metrics["timing"]["test_seconds"] = time.perf_counter() - start
    out = a.output / problem / (f"apbs_n{a.dime}_{a.mode}" if c is not None else "afmpb16") / name
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", metrics)
    write_json(
        out / "regions.json",
        dict(
            case=name,
            problem=problem,
            reference=meta,
            units="kBT/e",
            model_sha256=digest(folder / model_file),
            lm_all=model.lm_all,
            regions=regions,
        ),
    )
    if a.update:
        write_json(folder / "metrics.json", metrics)
    print(f"  {out} | relative energy error {rel}", flush=True)
    return dict(
        case=name,
        problem=problem,
        reference=backend,
        Iu=metrics[problem]["Iu"]["relative_l2"],
        Id=metrics[problem]["Id"]["relative_l2"],
        R2_rms=metrics[problem]["R2"]["rms"],
        D2_rms=metrics[problem]["D2"]["rms"],
        grid_R2_rms=metrics[problem].get("grid_R2", {}).get("rms"),
        grid_D2_rms=metrics[problem].get("grid_D2", {}).get("rms"),
        **{k + "_relative_l2": v["relative_l2"] for k, v in regions.items()},
        kcal_mol=energy["kcal_mol"],
        reference_kcal_mol=target,
        energy_relative_error=rel,
        solve_seconds=metrics["timing"]["cumulative_solve_seconds"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", default=["BI"])
    parser.add_argument("--problem", choices=("linear", "nonlinear", "all"), default="nonlinear")
    parser.add_argument("--models", type=Path, default=ROOT / "results")
    parser.add_argument("--reference", choices=("auto", "apbs", "afmpb"), default="auto")
    parser.add_argument("--root", type=Path, default=ROOT / "Eval/references")
    parser.add_argument(
        "--build", action="store_true", help="Run external solvers when the cache is missing"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "Eval/reports")
    parser.add_argument(
        "--update", action="store_true", help="Also update metrics.json inside a new training directory"
    )
    parser.add_argument("--apbs-exe")
    parser.add_argument("--afmpb-exe")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dime", type=int, default=513)
    parser.add_argument("--sample-seed", type=int, default=2026)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--mode", choices=("sample", "full"), default="sample")
    a = parser.parse_args()
    if (
        a.batch < 1
        or a.batch > 512
        or a.threads < 1
        or a.dime < 33
        or (a.dime - 1) % 32
        or a.sample_seed < 0
    ):
        parser.error("Use 1..512 rows, positive threads, nonnegative sample seed, and dime=32k+1.")
    if (
        a.mode == "sample"
        and a.dime < 129
        and (a.reference == "apbs" or (a.reference == "auto" and a.problem != "linear"))
    ):
        parser.error("APBS sampling requires at least 129 nodes per axis. Use full for coarser grids.")
    if a.output.resolve().is_relative_to(ROOT / "results"):
        parser.error("Choose an output outside the distributed results directory.")
    if a.reference == "afmpb" and a.problem != "linear":
        parser.error("AFMPB is an LPB solver. Use --problem linear or --reference auto.")
    if a.update and (a.models.resolve().is_relative_to(ROOT / "results") or a.problem == "all"):
        parser.error("Use --update with a single problem and a new training root.")
    problems = ("linear", "nonlinear") if a.problem == "all" else (a.problem,)
    rows = []
    for problem in problems:
        for name, path in select_cases(a.case):
            print(problem, name, flush=True)
            rows.append(evaluate(a, name, path, problem))
    with (a.output / "summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
