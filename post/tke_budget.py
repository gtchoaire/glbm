"""Turbulent kinetic energy budget from statistics/budget_fields.bin.

    d_a <U_a k> + d_a <T'_a> = <P> - <eps>
    <T'_a> = 1/2 <u'_a u'_b u'_b> + <u'_a p'>/rho - 2 nu <u'_b s_ab>
    <P>    = -<u'_a u'_b> <S_ab>
    <eps>  = 2 nu (<S_ab S_ab> - <S_ab><S_ab>)

Every term is evaluated at each node from the time averages and then averaged
over planes (trapezoidal rule), giving profiles along x, y and z. Terms are
written as gains, so that the residual is the sum of the first four columns:

    residual = P - eps - d_a<U_a k> - d_a<T'_a>

The last three columns split -d_a<T'_a> into its turbulent, pressure and
viscous parts.

Run from the case directory. Output: statistics/derived/data/tke_budget_<axis>.dat,
coordinates over L and terms over U^3/L.
"""

from pathlib import Path

import numpy as np

STATISTICS_DIRECTORY = Path("statistics")
DATA_DIRECTORY = STATISTICS_DIRECTORY / "derived" / "data"
CS2 = 1.0 / 3.0
RHO_0 = 1.0
AXES = "xyz"
# Arrays are stored [z][y][x].
ARRAY_AXIS = {"x": 2, "y": 1, "z": 0}
PAIRS = (("x", "x"), ("y", "y"), ("z", "z"), ("x", "y"), ("x", "z"), ("y", "z"))
# "transport" = -d_a<T'_a>, the sum of its three parts, which follow it.
TERMS = (
    "production", "dissipation", "convection", "transport", "residual",
    "turbulent_transport", "pressure_transport", "viscous_transport",
)
TRANSPORT_PARTS = ("turbulent_transport", "pressure_transport", "viscous_transport")


def read_text_header(path: Path):
    header = {}
    with path.open("rb") as file:
        while True:
            line = file.readline()
            if not line:
                raise ValueError(f"Incomplete header: {path}")
            text = line.decode("ascii").strip()
            if text == "data":
                return header, file.tell()
            key, _, value = text.partition(" ")
            header[key] = value


def read_budget_fields(path: Path):
    header, offset = read_text_header(path)
    if header.get("GLBM_BUDGET_STATISTICS") != "1":
        raise ValueError("Unsupported budget statistics format")
    if header.get("precision") != "float64" or header.get("layout") != "field_major_zyx":
        raise ValueError("Unsupported budget storage")
    nx, ny, nz = map(int, header["dimensions"].split())
    names = header["field_names"].split()
    if path.stat().st_size != offset + len(names) * nx * ny * nz * 8:
        raise ValueError("Unexpected budget file size")
    data = np.memmap(path, mode="r", dtype="<f8", offset=offset, shape=(len(names), nz, ny, nx))
    fields = {name.removesuffix("_mean"): data[index] for index, name in enumerate(names)}
    return header, fields


def second(fields, a, b):
    return fields[f"u{a}2"] if a == b else fields[f"u{min(a, b)}u{max(a, b)}"]


def strain(fields, a, b):
    return fields[f"S{min(a, b)}{max(a, b)}"]


def mean_velocity(fields):
    return {a: np.asarray(fields[f"u{a}"]) for a in AXES}


def reynolds_stress(fields, velocity, a, b):
    return second(fields, a, b) - velocity[a] * velocity[b]


def kinetic_energy(fields, velocity):
    return 0.5 * sum(reynolds_stress(fields, velocity, a, a) for a in AXES)


def turbulent_flux(fields, velocity, a):
    """1/2 <u'_a u'_b u'_b> from raw moments."""
    uu = sum(second(fields, b, b) for b in AXES)
    speed2 = sum(velocity[b] ** 2 for b in AXES)
    cross = sum(velocity[b] * second(fields, a, b) for b in AXES)
    return 0.5 * (fields[f"u{a}_uu"] - velocity[a] * uu - 2.0 * cross + 2.0 * velocity[a] * speed2)


def pressure_flux(fields, velocity, a):
    """<u'_a p'>/rho with p = cs2 rho."""
    return CS2 * (fields[f"u{a}_drho"] - velocity[a] * fields["drho"]) / RHO_0


def viscous_flux(fields, velocity, a, viscosity):
    """-2 nu <u'_b s_ab>."""
    correlation = fields[f"uS_{a}"] - sum(velocity[b] * strain(fields, a, b) for b in AXES)
    return -2.0 * viscosity * correlation


def production(fields, velocity):
    return -sum(
        (1.0 if a == b else 2.0) * reynolds_stress(fields, velocity, a, b) * strain(fields, a, b)
        for a, b in PAIRS
    )


def dissipation(fields, viscosity):
    mean_square = sum((1.0 if a == b else 2.0) * strain(fields, a, b) ** 2 for a, b in PAIRS)
    return 2.0 * viscosity * (fields["S2"] - mean_square)


def divergence(flux):
    """flux(a) -> d_a flux_a, second order, one-sided at the walls (unit spacing)."""
    return sum(np.gradient(flux(a), axis=ARRAY_AXIS[a], edge_order=2) for a in AXES)


def trapezoidal_weights(size):
    weights = np.ones(size)
    weights[[0, -1]] = 0.5
    return weights


def plane_averages(term):
    """Trapezoidal averages over the planes normal to each axis."""
    nz, ny, nx = term.shape
    wx, wy, wz = trapezoidal_weights(nx), trapezoidal_weights(ny), trapezoidal_weights(nz)
    return {
        "x": np.einsum("zyx,z,y->x", term, wz, wy) / (wz.sum() * wy.sum()),
        "y": np.einsum("zyx,z,x->y", term, wz, wx) / (wz.sum() * wx.sum()),
        "z": np.einsum("zyx,y,x->z", term, wy, wx) / (wy.sum() * wx.sum()),
    }


def collapsed_budget(fields, viscosity):
    velocity = mean_velocity(fields)
    k = kinetic_energy(fields, velocity)
    terms = {
        "production": production(fields, velocity),
        "dissipation": -dissipation(fields, viscosity),
        "convection": -divergence(lambda a: velocity[a] * k),
        "turbulent_transport": -divergence(lambda a: turbulent_flux(fields, velocity, a)),
        "pressure_transport": -divergence(lambda a: pressure_flux(fields, velocity, a)),
        "viscous_transport": -divergence(lambda a: viscous_flux(fields, velocity, a, viscosity)),
    }
    terms["transport"] = sum(terms[name] for name in TRANSPORT_PARTS)
    terms["residual"] = sum(terms[name] for name in ("production", "dissipation", "convection", "transport"))
    return {name: plane_averages(value) for name, value in terms.items()}


def write_profiles(profiles, header):
    nx, ny, nz = map(int, header["dimensions"].split())
    length = nx - 1
    u_lid = float(header["u_max"])
    scale = length / u_lid ** 3
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for axis, size in zip(AXES, (nx, ny, nz)):
        path = DATA_DIRECTORY / f"tke_budget_{axis}.dat"
        coordinate = np.arange(size) / length
        columns = [coordinate] + [profiles[name][axis] * scale for name in TERMS]
        np.savetxt(path, np.column_stack(columns), header=" ".join((axis,) + TERMS), comments="", fmt="%.17g")
        print(f"Wrote: {path}")


def volume_averages(profiles):
    """Trapezoidal volume average of each term, from its profile along x."""
    averages = {}
    for name, profile in profiles.items():
        weights = trapezoidal_weights(profile["x"].size)
        averages[name] = float(np.sum(weights * profile["x"]) / weights.sum())
    return averages


def window(header):
    """Statistics window (t*) of the averages in the file."""
    nx = int(header["dimensions"].split()[0])
    steps_per_t_star = (nx - 1) / float(header["u_max"])
    start = int(header["start_step"]) / steps_per_t_star
    end = min(int(header["step"]), int(header["end_step"])) / steps_per_t_star
    return start, end


def write_volume_averages(profiles, header):
    """Volume averages over U^3/L: the current window, and a history by checkpoint.

    The divergence terms vanish in the volume average (no flux through the
    walls), so <P>_V = <eps>_V once the averages converge.
    """
    nx = int(header["dimensions"].split()[0])
    scale = (nx - 1) / float(header["u_max"]) ** 3
    averages = {name: value * scale for name, value in volume_averages(profiles).items()}
    start, end = window(header)
    step, samples = int(header["step"]), int(header["samples"])
    ratio = averages["production"] / -averages["dissipation"]

    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    names = ("step", "t_start", "t_end", "window", "samples") + TERMS + ("P_over_eps",)
    row = [step, start, end, end - start, samples] + [averages[name] for name in TERMS] + [ratio]
    path = DATA_DIRECTORY / "tke_budget_volume.dat"
    np.savetxt(path, np.array([row]), header=" ".join(names), comments="", fmt="%.10g")
    print(f"Wrote: {path}")

    # One line per checkpoint; running again on the same checkpoint replaces it.
    history = DATA_DIRECTORY / "tke_budget_history.dat"
    rows = {}
    if history.exists():
        for values in np.atleast_2d(np.loadtxt(history, skiprows=1)):
            rows[int(values[0])] = list(values)
    rows[step] = row
    np.savetxt(history, np.array([rows[key] for key in sorted(rows)]),
               header=" ".join(names), comments="", fmt="%.10g")
    print(f"Wrote: {history}")

    print(f"\nwindow {start:.1f}-{end:.1f} t* ({end - start:.1f} t*, {samples} samples), volume averages x L/U^3:")
    print(f"  <P>_V   = {averages['production']:.4e}")
    print(f"  <eps>_V = {-averages['dissipation']:.4e}")
    print(f"  <P>_V / <eps>_V = {ratio:.4f}")
    print(f"  convection {averages['convection']:+.2e}, transport {averages['transport']:+.2e}, "
          f"residual {averages['residual']:+.2e}")


def main():
    header, fields = read_budget_fields(STATISTICS_DIRECTORY / "budget_fields.bin")
    # The viscosity of the collision, nu = cs2 (tau - 1/2), as used for S_ab.
    viscosity = CS2 * (1.0 / float(header["omega"]) - 0.5)
    profiles = collapsed_budget(fields, viscosity)
    write_profiles(profiles, header)
    write_volume_averages(profiles, header)


if __name__ == "__main__":
    main()
