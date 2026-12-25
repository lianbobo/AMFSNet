"""Train AMFSNet on the shared molecular surface and the 70.4 Å MDH cube."""
import argparse
import math
import gc
import os
from pathlib import Path
import shutil
import time

# Set library defaults before importing NumPy, PyTorch or CuPy.
for key, value in dict(
    OMP_NUM_THREADS="6", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="6", CUPY_CACHE_IN_MEMORY="1"
).items():
    os.environ.setdefault(key, value)

from utils.inputs import ROOT, checked_inputs, select_cases, write_json


def run_case(name, config, args):
    import torch
    from optim.linear import BoxPredictor, nonlinear_gpu_budget, joint_gpu_budget
    from optim.solver import fit
    from utils.model import Gaussian
    from utils.metrics import diagnostics

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch build and a compatible NVIDIA GPU are required.")
    targets = {p: args.output / p / name for p in ("linear", "nonlinear") if args.problem in (p, "all")}
    for folder in targets.values():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError(
                f"{folder} is not empty. Choose another --output to keep the existing run."
            )
    first = next(iter(targets.values()))
    with nonlinear_gpu_budget():
        if args.predictor_root:
            src = args.predictor_root / name / "Adam_linear.npz"
            model = Gaussian(config, src.parent, args.seed)
            model.initialize()
            del model
            shutil.copyfile(src, first / src.name)
        else:
            torch.set_num_threads(8)
            print(f"{name} | LPB predictor | {args.epochs} epochs", flush=True)
            start = time.perf_counter()
            BoxPredictor(config, first, args.seed, args.epochs, args.batch, args.lr, args.center_lr).run(
                start
            )
        for problem, folder in targets.items():
            if folder != first:
                shutil.copyfile(first / "Adam_linear.npz", folder / "Adam_linear.npz")
            gc.collect()
            torch.cuda.empty_cache()
            torch.set_num_threads(6)
            nonlinear = problem == "nonlinear"
            model = Gaussian(config, folder, args.seed, args.lm_all)
            if nonlinear:
                print(f"{name} | NPB | LM mode: {'all' if args.lm_all else 'paper'}", flush=True)
                torch.cuda.reset_peak_memory_stats()
                with joint_gpu_budget():
                    fit(model, reused=bool(args.predictor_root or folder != first))
            else:
                model.initialize()
            result = diagnostics(model, nonlinear, surface=True)
            write_json(folder / "metrics.json", result)
            print(
                f"Saved {folder} | polar energy {result['polar_solvation_energy']['kcal_mol']:.8g} kcal/mol",
                flush=True,
            )
            del model
            gc.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--case", nargs="+", default=["BI"], help="BI OCC ARG ADP 1V4Z 1pgb 9ant 1ubq 1lyz 1RMP or all"
    )
    p.add_argument("--problem", choices=["linear", "nonlinear", "all"], default="nonlinear")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=1000, help="LPB Adam epochs")
    p.add_argument(
        "--lr", type=float, default=2.4e-4, help="Base LPB coefficient step before scale adjustment"
    )
    p.add_argument("--center-lr", type=float, default=1.2e-3, help="Initial LPB center step")
    p.add_argument("--batch", type=int, default=4096, help="LPB interface points per Adam step")
    p.add_argument(
        "--lm-all",
        action="store_true",
        help="Move every pole and optimize all coefficients and Gaussian shapes in block LM",
    )
    p.add_argument("--predictor-root", type=Path, help="Reuse <root>/<case>/Adam_linear.npz and skip Adam")
    p.add_argument("--output", type=Path, default=ROOT / "runs", help="Write <output>/<problem>/<case>")
    p.add_argument(
        "--check", action="store_true", help="Validate benchmark inputs without starting training"
    )
    args = p.parse_args()
    if min(args.epochs, args.batch) < 1 or not 0 <= args.seed < 2**32 - 10000000:
        p.error("Use positive epochs and batch, and a valid non-negative seed.")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.center_lr)):
        p.error("Learning rates must be finite and positive.")
    if args.output.resolve().is_relative_to(ROOT / "results"):
        p.error("Choose an output outside the distributed results directory.")
    if args.lm_all and args.problem == "linear":
        p.error("--lm-all requires nonlinear or all")
    if args.predictor_root and args.problem == "linear":
        p.error("--predictor-root is for nonlinear or all")
    cases = select_cases(args.case)
    for i, (name, path) in enumerate(cases, 1):
        checked_inputs(path)
        print(f"[{i}/{len(cases)}] {name} {args.problem}", flush=True)
        if not args.check:
            run_case(name, path, args)


if __name__ == "__main__":
    main()
