"""PB 输入。各算例的 PQR 与 OFF 共用同一坐标系，长度单位 Å。"""
from pathlib import Path
import json, tempfile
import numpy as np
import yaml, trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HALF = 35.2
NAMES = ("BI", "OCC", "ARG", "ADP", "1V4Z", "1pgb", "9ant", "1ubq", "1lyz", "1RMP")
QE, EPS0, KB, NA, ANG = 1.60217663e-19, 8.8541878128e-12, 1.380649e-23, 6.02214076e23, 1e-10


def pqr_atoms(path):
    """Columns are x, y, z (Å), charge (e), and radius (Å), in PQR order."""
    with open(path, encoding="utf8") as stream:
        atoms = np.array(
            [list(map(float, line.split()[-5:])) for line in stream if line.startswith(("ATOM", "HETATM"))]
        )
    if atoms.ndim != 2 or atoms.shape[1] != 5 or not np.isfinite(atoms).all() or np.any(atoms[:, 4] < 0):
        raise ValueError(f"Invalid PQR atom records in {path}")
    return atoms


def write_json(path, data):
    path = Path(path)
    content = json.dumps(data, indent=2, ensure_ascii=False, default=str, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        f.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def geometry(yaml_file):
    cfg = load_config(yaml_file)["config"]
    return tuple((yaml_file.parent / cfg[k]).resolve(strict=True) for k in ("pqr_file", "off_file"))


def read_surface(path):
    """按预测器的 float32 顶点精度读取，保留原始顶点及面片顺序。"""
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError(f"Expected a closed, consistently oriented triangular surface: {path}")
    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32)
    return mesh


def load_config(yaml_file, pbe_model=None):
    """Select the APBS equation in memory, leaving the signed input files unchanged."""
    config = yaml.safe_load(Path(yaml_file).read_text(encoding="utf8"))
    if pbe_model is not None:
        config["pbe_model"] = pbe_model
    if config["pbe_model"] not in ("linear", "nonlinear") or config["equation"] != "regularized_scheme_2":
        raise ValueError("Expected linear or nonlinear PB with regularized_scheme_2")
    domain = dict(config["domain_properties"])
    if any(not np.isfinite(domain[k]) or domain[k] <= 0 for k in ("epsilon_1", "epsilon_2", "kappa", "T")):
        raise ValueError("Positive dielectric constants, kappa and temperature required")
    mesh = dict(probe_radius=1.4)
    mesh.update(config["mesh_properties"])
    units = config["phi_units"]
    if units == "qe_eps0_angs":
        to_v = QE / (EPS0 * ANG)
    elif units == "kb_T_qe":
        to_v = KB * domain["T"] / QE
    else:
        raise ValueError(f"未知 phi_units: {units}")
    domain["concentration"] = (
        (domain["kappa"] / ANG) ** 2
        * EPS0
        * domain["epsilon_2"]
        * KB
        * domain["T"]
        / (2 * QE**2 * NA)
        / 1000
    )
    return dict(
        config=config,
        domain=domain,
        mesh=mesh,
        phi_units=units,
        gamma=KB * domain["T"] / QE / to_v,
        to_V=to_v,
        alpha=QE / (EPS0 * ANG * to_v),
    )


def select_cases(labels):
    """Resolve the ten paper names in a stable order, with case-insensitive aliases."""
    catalog = {}
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    for key in manifest:
        yaml_path = DATA / key / (key + ".yaml")
        mol = load_config(yaml_path)["domain"]["molecule"]
        name = key.split("_")[0] if key.startswith(("BI_", "OCC_")) else mol
        catalog[name.lower()] = yaml_path
    chosen = []
    for label in labels:
        if label.lower() == "all":
            return [(name, catalog[name.lower()]) for name in NAMES]
        hits = [
            (n, catalog[n.lower()])
            for n in NAMES
            if label.lower() in (n.lower(), catalog[n.lower()].stem.lower())
        ]
        if not hits:
            raise ValueError(f"Unknown molecule {label}. Choose from {NAMES}.")
        if hits[0] not in chosen:
            chosen.append(hits[0])
    return chosen


def digest(path):
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(4194304), b""):
            h.update(buf)
    return h.hexdigest()


def checked_inputs(path):
    files = (path, *geometry(path))
    expected = json.loads((DATA / "manifest.json").read_bytes())[path.stem]
    for p in files:
        if digest(p) != expected[p.suffix[1:]]:
            raise ValueError(f"Benchmark file has changed: {p}")
    return expected
