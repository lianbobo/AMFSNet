"""Geometry and multiple Debye–Hückel data for the molecular PB cube."""
import numpy as np
from utils.inputs import HALF, pqr_atoms


class Cube:
    """使用与 APBS 相同的盒心和半边长。边界配点与盒外齐次源共享六面参数化，源层使用大于 1 的缩放因子。"""

    def __init__(self):
        self.center = np.zeros(3)
        self.half = HALF

    def sites(self, count, phase=0.0):
        """Balanced samples on the six faces."""
        rng = np.random.default_rng(round(phase * 1000000))
        face = np.arange(count) % 6
        points = rng.uniform(-1, 1, (count, 3))
        points[np.arange(count), face // 2] = 2 * (face % 2) - 1
        return self.center + self.half * points

    def distance(self, xyz):
        """Signed distance to the nearest face from within the cube."""
        if isinstance(xyz, np.ndarray):
            return self.half - abs(xyz - self.center).max(axis=-1)
        return self.half - (xyz - xyz.new_tensor(self.center)).abs().amax(dim=-1)


def mdh_charges(pqr, charges, kappa):
    """Radius correction for the APBS multiple Debye–Hückel boundary."""
    a = charges.new_tensor(pqr_atoms(pqr)[:, 4]).reshape_as(charges)
    return charges * (kappa * a).exp() / (1 + kappa * a)
