"""Integral time scale of the centerline velocities from bmbc_blocks.bin.

The BMBC error of a time average over a window T relates to the integral time
scale T_int of the sampled quantity:

    err^2 = 2 T_int sigma^2 / T   ->   T_int = T err^2 / (2 sigma^2)

with sigma^2 = <u'_a u'_a> (no sum) the variance at the point. The BMBC
criterion (lag-1 correlation of the groups <= 0.5) leaves groups of ~1.2 T_int,
so for an exponential correlation err^2, and T_int, come out 15-25% low
(tests/test_correlation_time.py); the probe autocorrelation gives 5-40% more. With samples
every dt, the variance of the mean grows by (dt / 2 T_int) coth(dt / 2 T_int)
over its continuous limit, 1.02 for dt = T_int / 2.

Run from the case directory. Prints T_int along both centerlines, the
recommended sampling interval and the number of independent samples of the
window; writes statistics/derived/data/correlation_time_<line>.dat (t*).
"""

from pathlib import Path

import numpy as np

import process_statistics as ps

STATISTICS_DIRECTORY = Path("statistics")
DATA_DIRECTORY = STATISTICS_DIRECTORY / "derived" / "data"
VELOCITIES = (("ux", "ux2"), ("uy", "uy2"), ("uz", "uz2"))
# Fraction of each line excluded next to the walls, where the variance vanishes.
WALL_FRACTION = 0.1
INTERVAL_FRACTION = 0.5


def correlation_times(series, square, block_duration):
    """series, square: block means of u and u^2 [block, point]."""
    window = series.shape[0] * block_duration
    variance = square.mean(axis=0) - series.mean(axis=0) ** 2
    _, error, _ = ps.batch_uncertainty(series)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(variance > 0, window * error ** 2 / (2 * variance), np.nan)


def variance_inflation(interval, time):
    x = interval / (2 * time)
    return x / np.tanh(x)


def main():
    metadata, lines = ps.read_bmbc_blocks(STATISTICS_DIRECTORY / "bmbc_blocks.bin")
    blocks = ps.usable_blocks(metadata["completed_blocks"])
    length = metadata["nx"] - 1
    steps_per_t_star = length / metadata["u_max"]
    block_duration = metadata["block_samples"] * metadata["sample_interval"] / steps_per_t_star
    window = blocks * block_duration
    print(f"window {window:.1f} t*, {blocks} blocks of {block_duration:.4f} t*")

    shortest, longest = np.inf, 0.0
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for line, _ in ps.LINES:
        data = lines[line][:blocks]
        size = data.shape[-1]
        core = slice(int(WALL_FRACTION * size), size - int(WALL_FRACTION * size))
        columns = [np.arange(size) / length]
        for first, square in VELOCITIES:
            times = correlation_times(data[:, ps.FIELD[first]], data[:, ps.FIELD[square]], block_duration)
            columns.append(times)
            inner = times[core][np.isfinite(times[core])]
            shortest, longest = min(shortest, inner.min()), max(longest, inner.max())
            print(f"{line:9s} {first}: T_int min {inner.min():6.2f}  median {np.median(inner):6.2f}  "
                  f"max {inner.max():6.2f} t*")
        path = DATA_DIRECTORY / f"correlation_time_{line}.dat"
        np.savetxt(path, np.column_stack(columns), header="s T_ux T_uy T_uz", comments="", fmt="%.10g")
        print(f"Wrote: {path}")

    interval = INTERVAL_FRACTION * shortest
    print(f"\nsampling interval <= {interval:.3f} t* = {int(interval * steps_per_t_star)} steps "
          f"(T_int / 2 at the shortest point; variance x{variance_inflation(interval, shortest):.3f})")
    current = metadata["sample_interval"] / steps_per_t_star
    print(f"current interval {current:.4f} t* = {metadata['sample_interval']} steps")
    print(f"independent samples T / (2 T_int): {window / (2 * longest):.0f} (longest T_int) "
          f"to {window / (2 * shortest):.0f} (shortest)")


if __name__ == "__main__":
    main()
