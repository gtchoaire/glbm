import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "post"))
import correlation_time  # noqa: E402


def ar1_block_means(rng, time, dt, samples_per_block, blocks, points, mean=0.3, sigma=0.05):
    """Block means of an AR(1) series with integral time `time` (exponential correlation)."""
    rho = np.exp(-dt / time)
    total = samples_per_block * blocks
    x = np.empty((total, points))
    x[0] = rng.standard_normal(points)
    noise = rng.standard_normal((total, points)) * np.sqrt(1 - rho ** 2)
    for n in range(1, total):
        x[n] = rho * x[n - 1] + noise[n]
    u = mean + sigma * x
    shape = (blocks, samples_per_block, points)
    return u.reshape(shape).mean(axis=1), (u ** 2).reshape(shape).mean(axis=1)


class CorrelationTimeTest(unittest.TestCase):
    def test_recovers_the_integral_time_of_an_ar1_process(self):
        rng = np.random.default_rng(3)
        dt, samples_per_block = 0.003, 40  # t*, like the cases: blocks of 0.12 t*
        for time in (0.5, 2.0):
            series, square = ar1_block_means(rng, time, dt, samples_per_block, 4800, 64)
            times = correlation_time.correlation_times(series, square, dt * samples_per_block)
            # BMBC accepts groups of ~1.2 T_int, still correlated beyond lag 1, so
            # err^2, and with it T_int, comes out 15-25% low for this correlation.
            ratio = np.median(times) / time
            self.assertGreater(ratio, 0.7)
            self.assertLess(ratio, 0.95)
            self.assertLess(np.std(times) / time, 0.3)

    def test_variance_inflation(self):
        self.assertAlmostEqual(correlation_time.variance_inflation(0.5, 1.0), 1.0208, places=3)
        self.assertAlmostEqual(correlation_time.variance_inflation(1e-6, 1.0), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
