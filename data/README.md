# Prepared figure data

`figure_data.npz` contains only the arrays required by `make_figures.py`.
Every entropy residual is expressed in units of `log(2)`.

## Boundary/domain-wall fields

| Field | Shape | Meaning |
|---|---:|---|
| `boundary_p` | `(25,)` | dephasing probabilities, including `p=0` and `p=0.5` |
| `boundary_r` | `(4,)` | subsystem sizes `r = 4, 5, 6, 7` |
| `boundary_P0_mean` | `(4, 25)` | mean P0 residual `delta_0` |
| `boundary_P0_sem` | `(4, 25)` | standard error of `delta_0` |
| `boundary_M1_mean` | `(4, 25)` | mean M1 residual `delta_1` |
| `boundary_M1_sem` | `(4, 25)` | standard error of `delta_1` |
| `boundary_record_counts` | `(4,)` | complete raw records used for each `r` |

The raw selection follows the frozen boundary analysis:

| `r` | batch | requested samples | complete records found |
|---:|---:|---:|---:|
| 4 | 100 | 400,000 | 6 |
| 5 | 50 | 50,000 | 101 |
| 6 | 50 | 10,000 | 128 |
| 7 | 10 | 1,000 | 268 |

The source files store the interior probability grid. The physical endpoints
are added explicitly: both residuals are zero at `p=0`; at `p=0.5`,
`delta_0=0` and `delta_1=1`.

## Uniform-bulk fields

| Field | Shape | Meaning |
|---|---:|---|
| `uniform_p` | `(20,)` | interior probabilities from `0.01` through `0.20` |
| `uniform_r` | `(4,)` | subsystem sizes `r = 2, 3, 4, 8` |
| `uniform_P0_mean` | `(4, 20)` | mean P0 residual |
| `uniform_P0_sem` | `(4, 20)` | plotted P0 standard error |
| `uniform_M1_mean` | `(4, 20)` | mean M1 residual |
| `uniform_M1_sem` | `(4, 20)` | plotted M1 standard error |
| `uniform_P0_record_counts` | `(4,)` | complete private records found |
| `uniform_M1_record_counts` | `(4,)` | complete private records found |

The original uniform calculation combines the four region terms `AB`, `BC`,
`ABC`, and `B` as

```text
CMI = -(AB + BC - ABC - B).
```

The frozen panel uses `(batch, samples, chi) = (50, 2000, 4)` for `r=2,3`,
`(20, 2000, 4)` for `r=4`, and combines the available `chi=10` and `chi=12`
records for `r=8`. The archived publication PDF is the authority for the
distributed curve and error-bar values because later calculations were added
to the same private data directory after that panel was finalized. The PDF is
vector output, so the stored coordinates map exactly back to the plotted
values.

The plotting code adds the exact zero endpoints at `p=0` and `p=0.5`.

## Fragile-boundary fields

| Field | Shape | Meaning |
|---|---:|---|
| `fragile_p` | `(28,)` | probabilities on the original split grid |
| `fragile_r` | `(5,)` | subsystem sizes `r = 3, 5, 8, 11, 16` |
| `fragile_M1_renyi2` | `(5, 28)` | Rényi-2 M1 violation divided by `log(2)` |

These curves are the selected rows `1, 3, 6, 9, 14` of the original
`CMI_renyi.npy` array, corresponding to `r = row + 2`.
