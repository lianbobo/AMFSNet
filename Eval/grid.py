"""10 个固定 OFF/PQR 算例，坐标用 Å，数值势用 kBT/e。"""
from pathlib import Path
import hashlib
import json
import math
import os
import tempfile

import numpy as np
import trimesh
import yaml

HOME = Path(__file__).resolve().parent
from utils.inputs import DATA, HALF, checked_inputs, select_cases, pqr_atoms

SIDE = HALF * 2
UNITS = "kBT/e"


def options(p):
    p.add_argument("--molecule", "--case", nargs="+", default=["all"], help="Case names or all")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resolution", type=int, help="Intervals per axis, a multiple of 32 (default 512)")
    group.add_argument("--dime", "--apbs-dime", type=int, help="Nodes per axis including endpoints")
    group.add_argument(
        "--spacing",
        "--apbs-spacing",
        type=float,
        help="Target spacing in angstroms, rounded to preserve the cube",
    )
    p.add_argument("--root", type=Path, default=HOME / "references", help="Reference cache")
    p.add_argument("--mode", choices=("sample", "full"), default="sample")
    p.add_argument("--seed", type=int, default=2026, help="Test sample seed")
    p.add_argument("--check", action="store_true", help="Validate inputs without computing fields")


def parse(p):
    args = p.parse_args()
    if args.seed < 0:
        p.error("seed must be non-negative")
    if args.spacing is not None:
        h = args.spacing
        if not (math.isfinite(h) and 0 < h <= SIDE / 32 and math.isfinite(SIDE / h)):
            p.error("invalid spacing")
        k = max(1, math.floor(SIDE / h / 32))
        n = 32 * min((k, k + 1), key=lambda j: abs(SIDE / (32 * j) - h))
    elif args.dime is not None:
        n = args.dime - 1
    else:
        n = args.resolution if args.resolution is not None else 512
    if n < 32 or n % 32:
        p.error("mg-manual nlev=4 requires --resolution 32k or --dime 32k+1")
    args.n, args.h = n + 1, SIDE / n
    args.root = args.root.expanduser().resolve()
    print(
        f"Cube [-35.2,35.2]^3 A | {n} intervals | dime={n+1}^3 | h={args.h:.12g} A | "
        f"one float64 array {8*(n+1)**3/1e9:.3g} GB",
        flush=True,
    )
    if args.spacing is not None and not math.isclose(args.h, args.spacing):
        print(f"Requested {args.spacing:g} A, using {args.h:.12g} A to preserve the box.")
    args.cases = [p.stem for _, p in select_cases(args.molecule)]
    return args


def reference_dir(root, n, key, problem):
    """Keep the existing NPB cache and give LPB its own namespace."""
    if problem not in ("linear", "nonlinear"):
        raise ValueError(f"Unsupported PB problem {problem}")
    base = root / "linear" if problem == "linear" else root
    return base / f"n{n}" / key


class Case:
    def __init__(self, key, a, problem="nonlinear"):
        self.problem = problem
        self.key, self.n, self.h = key, a.n, a.h
        self.folder = DATA / key
        self.yaml = self.folder / (key + ".yaml")
        cfg = yaml.safe_load(self.yaml.read_bytes())
        self.domain = cfg["domain_properties"]
        self.mol = self.domain["molecule"]
        self.off, self.pqr = (self.folder / cfg[k] for k in ("off_file", "pqr_file"))
        self.hashes = checked_inputs(self.yaml)
        self.mesh = trimesh.load_mesh(self.off, process=False)
        self.atoms = pqr_atoms(self.pqr)
        if (
            not self.mesh.is_volume
            or abs(self.mesh.vertices).max() >= HALF
            or not len(self.atoms)
            or abs(self.atoms[:, :3]).max() >= HALF
            or cfg["phi_units"] != "kb_T_qe"
        ):
            raise ValueError(f"Invalid geometry or units {key}")
        self.path = reference_dir(a.root, self.n, key, problem)
        self.samples = self.path / f"sample_seed_{a.seed}.npz"
        self.seed = a.seed
        self.axes = (np.linspace(-HALF, HALF, self.n),) * 3
        self.spec = dict(
            case=key,
            inputs=self.hashes,
            domain=self.domain,
            units=UNITS,
            dime=self.n,
            spacing_A=self.h,
            bounds_A=[-HALF, HALF],
            protocol="shared_off_mdh_v1",
        )
        # The historical NPB spec must stay byte-for-byte hash-compatible.
        if self.problem == "linear":
            self.spec.update(pbe_model="linear", protocol="shared_off_mdh_lpb_v1")
        self.id = hashlib.sha256(json.dumps(self.spec, sort_keys=True).encode()).hexdigest()

    def xyz(self, ijk):
        return np.asarray(ijk, dtype=np.float64) * self.h - HALF

    def load(self):
        m = json.loads((self.path / "reference.json").read_bytes())
        if m["spec"] != self.spec or m["id"] != self.id or m.get("pbe_model", "nonlinear") != self.problem:
            raise ValueError("Mismatched reference")
        for key in ("wet", "vacuum", "inside"):
            x = np.load(self.path / (key + ".npy"), mmap_mode="r", allow_pickle=False)
            if x.shape != (self.n,) * 3 or x.dtype != (np.bool_ if key == "inside" else np.float64):
                raise ValueError(f"Invalid {key} array")
            setattr(self, key, x)
        return m


def atomic_npz(path, **data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez_compressed(f, **data)
    os.replace(f.name, path)
