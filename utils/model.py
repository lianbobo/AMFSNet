"""高斯密度特解、调和反应势和 Yukawa 齐次场。所有模型参数以 Å 及 kBT/e 为单位。"""
import json
import numpy as np
import torch
from utils.basis import as_tensor, as_numpy, MeshSDFQuery, G_dG_dn, exact_u_bg
from utils.inputs import (
    load_config,
    pqr_atoms,
    read_surface,
    geometry,
    checked_inputs,
    QE,
    EPS0,
    ANG,
    KB,
)
from utils.cube import Cube, mdh_charges

from optim.residuals import sample_exterior, residual_metrics, FIELDS, revert
from utils.kernels import features, rbf_parameters

FINAL_SEED_OFFSET = 1_000_003
FINAL_BOUNDARY_POINTS = 10000
FINAL_SOLVENT_POINTS = 20000
NEAR_PROPOSAL_FRACTION = 0.70


class Gaussian:
    def __init__(self, yaml, folder, seed=2026, lm_all=False):
        self.output_dir, self.yaml_file = folder, yaml
        self.seed, self.lm_all = seed, lm_all
        self.hashes = checked_inputs(yaml)
        self.pqr_file, off = geometry(yaml)
        self.mesh = read_surface(off)
        self.predictor = {}
        self.optimization = {}
        self.nonlinear_seconds = 0.0
        self.linear_seconds = 0.0
        problem = load_config(yaml)
        self.domain = cfg = problem["domain"]
        self.molecule = cfg["molecule"]
        self.e_m, self.e_s, self.kappa, self.T = map(
            float, (cfg["epsilon_1"], cfg["epsilon_2"], cfg["kappa"], cfg["T"])
        )
        self.alpha = QE**2 / (EPS0 * ANG * KB * self.T)
        self.gamma, self.phi_units = problem["gamma"], problem["phi_units"]
        self.cube = Cube()
        atoms = pqr_atoms(self.pqr_file)
        self.atom_coords, self.atom_charges = as_tensor(atoms[:, :3].copy()), as_tensor(atoms[:, 3].copy())
        self.boundary_charges = mdh_charges(self.pqr_file, self.atom_charges, self.kappa)
        self.query = MeshSDFQuery(self.mesh.vertices, self.mesh.faces)
        self.near_interface_distance = min(
            1.0, float(np.linalg.norm(self.mesh.vertices - self.mesh.vertices.mean(0), axis=1).max()) / 4
        )

    def _metadata(self, z):
        if str(z["case"]) != self.yaml_file.stem or any(
            str(z[k + "_hash"]) != self.hashes[suffix] for k, suffix in [("mesh", "off"), ("pqr", "pqr")]
        ):
            raise ValueError("Model and benchmark geometry disagree.")
        if self.seed != int(z["seed"]):
            raise ValueError("The requested seed differs from the checkpoint seed.")
        self.linear_seconds = float(z["linear_seconds"])
        self.sdf_min_dist = float(z["clearance"])
        self.epochs = int(z["epochs"])
        self.offset = float(z["offset"])

    def initialize(self):
        """Load the LPB model once, for evaluation or as the nonlinear starting point."""
        with np.load(self.output_dir / "Adam_linear.npz", allow_pickle=False) as z:
            self._metadata(z)
            cm, cs, self.src_in, self.src_out = [as_tensor(z[k]) for k in ("cm", "cs", "si", "so")]
        self.n_in = len(self.src_out)
        self.predictor = dict(
            source_out=self.n_in, source_in=len(self.src_in), source_distance=[self.offset]
        )
        self.coefficients = torch.cat((cm, cs))
        self.centers, self.sigma = self.src_in[:0], cm[:0]
        # The historical NPZ keys sphere_* denote external poles on an expanded cube.
        self.sphere_sources, self.sphere_coefficients = self.centers, self.sigma
        self.check_geometry()

    def check_geometry(self):
        if len(self.coefficients) != len(self.src_out) + len(self.src_in) + len(self.centers):
            raise ValueError("Invalid coefficient array")
        if len(self.centers) != len(self.sigma) or len(self.sphere_sources) != len(
            self.sphere_coefficients
        ):
            raise ValueError("Invalid Gaussian or box pole count")
        if any(not torch.isfinite(getattr(self, k)).all() for k in FIELDS) or (self.sigma <= 0).any():
            raise ValueError("Non-finite model or invalid width")
        for x, inside in ((self.src_in, True), (self.src_out, False)):
            if not self.query.valid(x, inside, self.sdf_min_dist)[0].all():
                raise ValueError("Singular source failed the molecular clearance check")
        if (self.cube.distance(self.sphere_sources) >= 0).any():
            raise ValueError("Auxiliary poles must stay outside the box")

    def save(self):
        self.check_geometry()
        np.savez_compressed(
            self.output_dir / "Final_model.npz",
            **{k: as_numpy(getattr(self, k)) for k in FIELDS},
            seed=self.seed,
            case=self.yaml_file.stem,
            mesh_hash=self.hashes["off"],
            pqr_hash=self.hashes["pqr"],
            offset=self.offset,
            clearance=self.sdf_min_dist,
            linear_seconds=self.linear_seconds,
            epochs=self.epochs,
            lm_all=self.lm_all,
            nonlinear_seconds=self.nonlinear_seconds,
            optimization=json.dumps(self.optimization),
        )

    def restore(self):
        with np.load(self.output_dir / "Final_model.npz", allow_pickle=False) as z:
            self._metadata(z)
            self.nonlinear_seconds = float(z["nonlinear_seconds"])
            self.optimization = json.loads(str(z["optimization"]))
            self.lm_all = bool(z["lm_all"])
            revert(self, tuple(as_tensor(z[k]) for k in FIELDS))
        self.check_geometry()

    def _interior_values(self, x, n, c):
        # 内部反应势是调和场，源必须全部位于分子外。库仑奇异项由调用者另行添加。
        from utils.cuda_field import evaluate_field

        return evaluate_field(x, self.src_out, c, n)

    def _exterior_values(self, x, n, c):
        """对给定溶剂点合成齐次与高斯特解场，同时给出法向导数和线性算子作用后的体源项。"""
        from utils.cuda_field import evaluate_field

        ny = len(self.src_in)
        v, d = evaluate_field(x, self.src_in, c[:ny], n, self.kappa)
        p, dp, q = self._solvent_correction(x, n, c[ny:])
        return v + p, None if n is None else d + dp, q

    @torch.no_grad()
    def predict(self, points, side="exterior", coefficients=None):
        """分块返回点势。interior 只含内部调和反应势；exterior 包含分子内源、盒外源及高斯特解的总贡献。"""
        c = self.coefficients if coefficients is None else coefficients
        x = as_tensor(points)
        result = []
        for i in range(0, len(x), 512):
            if side == "interior":
                value, _ = self._interior_values(x[i : i + 512], None, c[: self.n_in])
            elif side == "exterior":
                value, _, _ = self._exterior_values(x[i : i + 512], None, c[self.n_in :])
            else:
                raise ValueError("side must be interior/exterior")
            result.append(value)
        return torch.cat(result)

    def _solvent_correction(self, x, n, a):
        from utils.cuda_field import evaluate_field

        if not len(a) and not len(self.sphere_sources):
            zero = x.new_zeros(len(x))
            return zero, zero if n is not None else None, zero
        d, a = rbf_parameters(self.sigma, a)
        P, D, Q = features(x, self.centers, d, self.kappa, n, physical=True)
        v = P @ a
        h = None if n is None else D @ a
        if len(self.sphere_sources):
            y, dy = evaluate_field(x, self.sphere_sources, self.sphere_coefficients, n, self.kappa)
            v += y
            if n is not None:
                h += dy
        return v, h, Q @ a

    def _G(self, pts, normals):
        # Reuse the Coulomb implementation in small chunks for large molecules.
        result = [
            G_dG_dn(
                pts[i : i + 256],
                normals[i : i + 256],
                self.atom_coords,
                self.atom_charges,
                self.alpha,
                e_m=self.e_m,
                eps=0.0,
            )
            for i in range(0, len(pts), 256)
        ]
        return tuple(torch.cat([r[k] for r in result]) for k in (0, 1))

    @torch.no_grad()
    def evaluate(self, nonlinear):
        """Use every OFF vertex and independent boundary and volume samples."""
        seed = self.seed + FINAL_SEED_OFFSET
        coefficients = self.coefficients
        x, n = self.mesh.vertices, self.mesh.vertex_normals
        n_boundary, n_volume = FINAL_BOUNDARY_POINTS, FINAL_SOLVENT_POINTS
        x, n = as_tensor(x), as_tensor(n)
        g, dg = self._G(x, n)
        cm, ce = coefficients[: self.n_in], coefficients[self.n_in :]
        residuals = [[], [], [], []]
        for i in range(0, len(x), 512):
            take = slice(i, i + 512)
            u, d = self._interior_values(x[take], n[take], cm)
            vs, h, q = self._exterior_values(x[take], n[take], ce)
            residuals[0].append(u - vs + g[take])
            residuals[1].append(self.e_m / self.e_s * (d + dg[take]) - h)
            residuals[2].append(q + self.kappa**2 * ((torch.sinh(vs) if nonlinear else vs) - vs))
            residuals[3].append(self.kappa**2 * (torch.sinh(vs) if nonlinear else vs))
        rphi, flux, surface_pde, surface_scale = map(torch.cat, residuals)
        pts = as_tensor(
            sample_exterior(
                self.mesh, self.query, n_volume, self.cube, seed + 1, near_fraction=NEAR_PROPOSAL_FRACTION
            )
        )
        values, equations = [], []
        for points in pts.split(512):
            v, _, q = self._exterior_values(points, None, ce)
            values.append(v)
            equations.append(q + self.kappa**2 * ((torch.sinh(v) if nonlinear else v) - v))
        vv, pde = torch.cat(values), torch.cat(equations)
        bd = as_tensor(self.cube.sites(n_boundary, phase=(seed + 2) / 1000))
        target = exact_u_bg(bd, self.atom_coords, self.boundary_charges, self.alpha, self.kappa, self.e_s)
        bd_error = self.predict(bd, coefficients=coefficients) - target
        ionic_term = self.kappa**2 * (torch.sinh(vv) if nonlinear else vv)
        distance, _ = self.query.distance_inside(pts)
        near = distance.to(pde.device) <= self.near_interface_distance
        result = dict(
            Iu=residual_metrics(rphi, g),
            Id=residual_metrics(self.e_s * flux, self.e_m * dg),
            Id_over_epsilon_s=residual_metrics(flux, self.e_m / self.e_s * dg),
            R2=residual_metrics(pde, ionic_term),
            R2_surface=residual_metrics(surface_pde, surface_scale),
            D2=residual_metrics(bd_error, target),
            R1=dict(rms=0.0, max_abs=0.0, relative_l2=None, analytically_satisfied=True),
            max_abs_exterior_potential_kbt=float(vv.abs().max()),
        )
        for name, mask in [("R2_near", near), ("R2_bulk", ~near)]:
            result[name] = residual_metrics(pde[mask], ionic_term[mask]) if mask.any() else dict(count=0)
        return result

    def energy(self, nonlinear):
        from optim.residuals import polar_solvation_energy
        from utils.inputs import NA

        u = as_numpy(self.predict(self.atom_coords, side="interior"))
        half = 0.5 * KB * self.T * NA / 4184 * float(np.dot(as_numpy(self.atom_charges), u))
        return polar_solvation_energy(self, half) if nonlinear else {"kcal_mol": half}

    def save_surface(self):
        import pyvista as pv

        x = as_tensor(np.asarray(self.mesh.vertices))
        g, _ = self._G(x, torch.zeros_like(x))
        interior = self.predict(x, side="interior")
        exterior = self.predict(x)
        faces = np.column_stack((np.full(len(self.mesh.faces), 3), self.mesh.faces))
        surface = pv.PolyData(np.asarray(self.mesh.vertices), faces.ravel())
        surface["reaction"] = as_numpy(interior) * self.gamma
        surface["total_exterior"] = as_numpy(exterior) * self.gamma
        surface["interface_reaction"] = as_numpy((interior + exterior - g) / 2) * self.gamma
        surface["interface_total"] = as_numpy((interior + exterior + g) / 2) * self.gamma
        surface["jump_residual"] = as_numpy(interior + g - exterior) * self.gamma
        surface.save(self.output_dir / "potential.vtp")
