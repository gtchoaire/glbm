"""Plot the TKE budget profiles written by tke_budget.py.

Run from the case directory. Top row: the four terms of the budget equation
and the residual; bottom row: the turbulent, pressure and viscous parts of the
transport. Output: statistics/derived/tke_budget.pdf (and .png).

A second figure compares the volume averages: the terms of the current window,
and <P>_V and <eps>_V against the window length, from the checkpoints already
processed. Output: statistics/derived/tke_budget_volume.pdf (and .png).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STATISTICS_DIRECTORY = Path("statistics")
DATA_DIRECTORY = STATISTICS_DIRECTORY / "derived" / "data"
OUTPUT = STATISTICS_DIRECTORY / "derived" / "tke_budget"
VOLUME_OUTPUT = STATISTICS_DIRECTORY / "derived" / "tke_budget_volume"

EQUATION = (
    ("production", r"$\langle\mathcal{P}\rangle$", "C0", "-"),
    ("dissipation", r"$-\langle\epsilon\rangle$", "C3", "-"),
    ("convection", r"$-\partial_\alpha\langle U_\alpha k\rangle$", "C2", "-"),
    ("transport", r"$-\partial_\alpha\langle T'_\alpha\rangle$", "C1", "-"),
    ("residual", "residual", "k", "--"),
)
TRANSPORT = (
    ("transport", r"$-\partial_\alpha\langle T'_\alpha\rangle$", "C1", "-"),
    ("turbulent_transport", r"$-\partial_\alpha\frac{1}{2}\langle u'_\alpha u'_\beta u'_\beta\rangle$", "C4", "-"),
    ("pressure_transport", r"$-\partial_\alpha\langle u'_\alpha p'\rangle/\rho$", "C5", "-"),
    ("viscous_transport", r"$\partial_\alpha 2\nu\langle u'_\beta s_{\alpha\beta}\rangle$", "C6", "-"),
)


def read_profiles(axis):
    path = DATA_DIRECTORY / f"tke_budget_{axis}.dat"
    with path.open() as file:
        names = file.readline().split()
    data = np.loadtxt(path, skiprows=1)
    return {name: data[:, index] for index, name in enumerate(names)}


def read_table(path):
    with path.open() as file:
        names = file.readline().split()
    data = np.atleast_2d(np.loadtxt(path, skiprows=1))
    return {name: data[:, index] for index, name in enumerate(names)}


def plot_volume_averages():
    current = read_table(DATA_DIRECTORY / "tke_budget_volume.dat")
    history = read_table(DATA_DIRECTORY / "tke_budget_history.dat")
    figure, (bars, evolution) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    names = [name for name, *_ in EQUATION]
    values = [current[name][0] for name in names]
    colors = [color for _, _, color, _ in EQUATION]
    labels = [label for _, label, _, _ in EQUATION]
    bars.bar(range(len(names)), values, color=colors)
    bars.set_xticks(range(len(names)), labels)
    bars.axhline(0.0, color="0.5", linewidth=0.5)
    bars.set_ylabel(r"volume average $\times L/U^3$")
    bars.set_title(f"window {current['window'][0]:.0f} t*: "
                   rf"$\langle\mathcal{{P}}\rangle_V/\langle\epsilon\rangle_V$ = {current['P_over_eps'][0]:.3f}")

    window = history["window"]
    evolution.plot(window, history["production"], "o-", color="C0", label=r"$\langle\mathcal{P}\rangle_V$")
    evolution.plot(window, -history["dissipation"], "s-", color="C3", label=r"$\langle\epsilon\rangle_V$")
    evolution.set_xlabel("averaging window (t*)")
    evolution.set_ylabel(r"$\times L/U^3$")
    ratio = evolution.twinx()
    ratio.plot(window, history["P_over_eps"], "k--", marker=".", label=r"$\langle\mathcal{P}\rangle_V/\langle\epsilon\rangle_V$")
    ratio.axhline(1.0, color="0.7", linewidth=0.5)
    ratio.set_ylabel(r"$\langle\mathcal{P}\rangle_V/\langle\epsilon\rangle_V$")
    lines = evolution.get_lines() + ratio.get_lines()[:1]
    evolution.legend(lines, [line.get_label() for line in lines], fontsize=8)
    evolution.set_title("convergence with the window (one point per checkpoint)")

    figure.savefig(VOLUME_OUTPUT.with_suffix(".pdf"))
    figure.savefig(VOLUME_OUTPUT.with_suffix(".png"), dpi=130)
    print(f"Wrote: {VOLUME_OUTPUT.with_suffix('.pdf')}")


def main():
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharex="col", constrained_layout=True)
    for column, axis in enumerate("xyz"):
        profiles = read_profiles(axis)
        for row, curves in enumerate((EQUATION, TRANSPORT)):
            ax = axes[row, column]
            for name, label, color, style in curves:
                ax.plot(profiles[axis], profiles[name], color=color, linestyle=style, linewidth=1.2, label=label)
            ax.axhline(0.0, color="0.7", linewidth=0.5)
        axes[1, column].set_xlabel(f"${axis}/L$")
    for row in range(2):
        axes[row, 0].set_ylabel(r"$\times L/U^3$")
        axes[row, 0].legend(fontsize=8)
    figure.savefig(OUTPUT.with_suffix(".pdf"))
    figure.savefig(OUTPUT.with_suffix(".png"), dpi=130)
    print(f"Wrote: {OUTPUT.with_suffix('.pdf')}")
    plot_volume_averages()


if __name__ == "__main__":
    main()
