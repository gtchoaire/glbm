#!/usr/bin/env python3
"""Plot the triangle area of the secondary vortices against the span aspect ratio."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_statistics import GREEN, RED

SIZES = Path("statistics/derived/data/vortex_sizes.dat")
# Samantaray & Das, Phys. Fluids 30, 075107 (2018), Table III: LES at Re = 11800 (equivalent Re = 10030).
REFERENCE = {
    10000: {"sar": (0.5, 1.0, 1.5), "dsv": (0.0213, 0.0226, 0.0250), "usv": (0.0155, 0.0220, 0.0210)},
}


def read_areas(path: Path) -> dict[str, float]:
    with path.open() as file:
        names = file.readline().split()
        row = dict(zip(names, next(line for line in file if line.startswith("moments")).split()))
    return {vortex: float(row[f"{vortex}_height"]) * float(row[f"{vortex}_length"]) / 2 for vortex in ("usv", "dsv")}


def main() -> None:
    cases = defaultdict(dict)
    for path in Path().glob(f"re*_sar*/{SIZES}"):
        reynolds, aspect_ratio = path.parts[0][2:].split("_sar")
        cases[int(reynolds)][float(aspect_ratio)] = read_areas(path)
    for reynolds, areas in sorted(cases.items()):
        if len(areas) < 2:
            continue
        aspect_ratio = np.array(sorted(areas))
        figure, axis = plt.subplots()
        for vortex, color, marker in (("dsv", RED, "s"), ("usv", GREEN, "D")):
            axis.plot(
                aspect_ratio, [areas[value][vortex] for value in aspect_ratio], color=color,
                linestyle="-", marker=marker, markersize=3.5, label=vortex.upper(),
            )
            if reynolds in REFERENCE:
                axis.plot(
                    REFERENCE[reynolds]["sar"], REFERENCE[reynolds][vortex], color=color, linestyle="--",
                    marker=marker, markersize=3.5, markerfacecolor="none",
                    label=f"{vortex.upper()}, Samantaray & Das (2018)",
                )
        axis.set_xlim(0, 2)
        axis.ticklabel_format(axis="y", style="plain")
        axis.set_xlabel("SAR")
        axis.set_ylabel(r"$bh/(2L^2)$")
        axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
        figure.savefig(f"vortex_area_re{reynolds}.pdf")
        plt.close(figure)
        print(f"Wrote: vortex_area_re{reynolds}.pdf")


if __name__ == "__main__":
    main()
