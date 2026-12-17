import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("tke_budget", ROOT / "post" / "tke_budget.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

AXES = "xyz"
PAIRS = MODULE.PAIRS


def synthetic_samples(rng, samples=20000, nodes=5):
    """Correlated, non-Gaussian samples with nonzero means, like lattice units."""
    base = rng.standard_normal((samples, 10, nodes))
    u = {a: 0.02 * (i - 1) + 0.003 * (base[:, i] + 0.4 * base[:, i] ** 2) for i, a in enumerate(AXES)}
    u["y"] = u["y"] + 0.5 * u["x"]
    s = {pair: 1e-4 * (k + 1) + 2e-5 * (base[:, 3 + k] + 0.3 * u["x"] / 0.003) for k, pair in enumerate(PAIRS)}
    drho = 1e-3 + 2e-4 * (base[:, 9] - 0.2 * u["z"] / 0.003)
    return u, s, drho


def raw_means(u, s, drho):
    strain = lambda a, b: s[(a, b)] if (a, b) in s else s[(b, a)]
    uu = sum(u[b] ** 2 for b in AXES)
    fields = {f"u{a}": u[a].mean(0) for a in AXES}
    for a, b in PAIRS:
        fields[f"S{a}{b}"] = s[(a, b)].mean(0)
        name = f"u{a}2" if a == b else f"u{a}u{b}"
        fields[name] = (u[a] * u[b]).mean(0)
    fields["S2"] = sum((1 if a == b else 2) * s[(a, b)] ** 2 for a, b in PAIRS).mean(0)
    fields["drho"] = drho.mean(0)
    for a in AXES:
        fields[f"u{a}_drho"] = (u[a] * drho).mean(0)
        fields[f"u{a}_uu"] = (u[a] * uu).mean(0)
        fields[f"uS_{a}"] = sum(u[b] * strain(a, b) for b in AXES).mean(0)
    return fields, strain


class CentralMomentsTest(unittest.TestCase):
    def setUp(self):
        self.u, self.s, self.drho = synthetic_samples(np.random.default_rng(7))
        self.fields, self.strain = raw_means(self.u, self.s, self.drho)
        self.velocity = MODULE.mean_velocity(self.fields)
        self.fu = {a: self.u[a] - self.u[a].mean(0) for a in AXES}
        self.fs = {p: self.s[p] - self.s[p].mean(0) for p in PAIRS}
        self.nu = 1.3e-3

    def assertClose(self, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max())

    def test_turbulent_flux(self):
        uu = sum(self.fu[b] ** 2 for b in AXES)
        for a in AXES:
            self.assertClose(MODULE.turbulent_flux(self.fields, self.velocity, a), 0.5 * (self.fu[a] * uu).mean(0))

    def test_pressure_flux(self):
        fp = MODULE.CS2 * (self.drho - self.drho.mean(0))
        for a in AXES:
            self.assertClose(MODULE.pressure_flux(self.fields, self.velocity, a), (self.fu[a] * fp).mean(0) / MODULE.RHO_0)

    def test_viscous_flux(self):
        fs = lambda a, b: self.fs[(a, b)] if (a, b) in self.fs else self.fs[(b, a)]
        for a in AXES:
            expected = -2 * self.nu * sum(self.fu[b] * fs(a, b) for b in AXES).mean(0)
            self.assertClose(MODULE.viscous_flux(self.fields, self.velocity, a, self.nu), expected)

    def test_production_and_dissipation(self):
        stress = lambda a, b: (self.fu[a] * self.fu[b]).mean(0)
        expected = -sum((1 if a == b else 2) * stress(a, b) * self.s[(a, b)].mean(0) for a, b in PAIRS)
        self.assertClose(MODULE.production(self.fields, self.velocity), expected)
        expected = 2 * self.nu * sum((1 if a == b else 2) * self.fs[(a, b)] ** 2 for a, b in PAIRS).mean(0)
        self.assertClose(MODULE.dissipation(self.fields, self.nu), expected)

    def test_kinetic_energy(self):
        expected = 0.5 * sum(self.fu[a] ** 2 for a in AXES).mean(0)
        self.assertClose(MODULE.kinetic_energy(self.fields, self.velocity), expected)


class GeometryTest(unittest.TestCase):
    def test_divergence_of_a_quadratic_flux_is_exact(self):
        z, y, x = np.meshgrid(np.arange(6.0), np.arange(7.0), np.arange(8.0), indexing="ij")
        flux = {"x": x ** 2 * y, "y": y * z, "z": z ** 2 + x}
        np.testing.assert_allclose(MODULE.divergence(lambda a: flux[a]), 2 * x * y + z + 2 * z, atol=1e-12)

    def test_volume_average_is_trapezoidal(self):
        z, y, x = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
        profiles = {"term": MODULE.plane_averages(x * x + y * z)}
        # Trapezoidal rule on 7 points: integral of x^2 is 1/3 + h^2/6.
        expected = 1 / 3 + (1 / 6) ** 2 / 6 + 0.25
        self.assertAlmostEqual(MODULE.volume_averages(profiles)["term"], expected, places=12)

    def test_plane_averages_are_trapezoidal(self):
        z, y, x = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
        profiles = MODULE.plane_averages(x + y * z)
        np.testing.assert_allclose(profiles["x"], np.linspace(0, 1, 7) + 0.25, atol=1e-12)
        np.testing.assert_allclose(profiles["y"], 0.5 + 0.5 * np.linspace(0, 1, 9), atol=1e-12)
        np.testing.assert_allclose(profiles["z"], 0.5 + 0.5 * np.linspace(0, 1, 5), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
