# Turbulent kinetic energy budget

```text
d_a <U_a k> + d_a <T'_a> = <P> - <eps>
<T'_a> = 1/2 <u'_a u'_b u'_b> + <u'_a p'>/rho - 2 nu <u'_b s_ab>
<P>    = -<u'_a u'_b> <S_ab>
<eps>  = 2 nu (<S_ab S_ab> - <S_ab><S_ab>)
```

`S_ab` comes from the moments, as in `turbulence_profiles.md`; `p = cs2 rho`.
Only the divergences need finite differences, of time averages, in
post-processing.

## Accumulation

The terms are nonlinear in the averages at each node, so the averages are kept
over the whole volume: 26 fields in double, in `statistics/budget_fields.bin`.

| Fields | Count |
|---|---|
| `u_a`, `S_ab`, `u_a u_b`, `S_ab S_ab` (as in `local_fields.bin`) | 16 |
| `drho = rho - rho_0`, `u_a drho` | 4 |
| `u_a u_b u_b` | 3 |
| `u_b S_ab` | 3 |

The averages live in host memory: at 512 x 512 x 1536 they take 84 GB, which
the GPUs cannot hold next to the solver. At each sample the moments are copied
to `h_moments` (pinned, shared by the two solver buffers of a GPU) and averaged
by a CPU thread while the GPUs advance. The GPUs only stop for the copy.

```toml
[budget]
budget_enabled = true
budget_sample_interval = 500   # steps; window from [statistics]
```

The window is `start_t_star` to `end_t_star` of `[statistics]`. With
`enabled = false` there the GPU volume statistics are off and only the budget
fields are averaged. The section is optional; without it the budget is off.
The run prints the time per sample spent copying (solver stopped), waiting for
the previous average, and averaging.

## Sampling interval

Samples closer than the integral time scale `T_int` add little information.
For an exponential correlation the variance of the mean with samples every
`dt` is `(dt / 2 T_int) coth(dt / 2 T_int)` times its continuous limit: 1.02
for `dt = T_int / 2`, 1.08 for `dt = T_int`. `T_int` follows from the BMBC
error of the line averages, `T_int = T err^2 / (2 sigma^2)`, with `sigma^2 = r_aa`
the variance at the point and `T` the window.

## Post-processing

From the case directory:

```bash
python3 ../../post/tke_budget.py
```

Each term is evaluated at every node, with second-order differences (one-sided
at the walls), and averaged over planes with the trapezoidal rule, giving
profiles along x, y and z in `statistics/derived/data/tke_budget_<axis>.dat`.
Terms are gains, over `U^3 / L`. Columns: production, dissipation,
convection, transport, residual (the sum of the first four), then the
turbulent, pressure and viscous parts of the transport:

```text
residual = P - eps - d_a<U_a k> - d_a<T'_a>
```

`nu = cs2 (1/omega - 1/2)`, the viscosity of the collision.
