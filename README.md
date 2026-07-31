# Mixed-state topological phases: figures and calculations

This repository contains two complementary layers:

1. a lightweight, deterministic workflow that recreates the three manuscript
   figures from compact processed data; and
2. the tensor-contraction and sampling code used to calculate the underlying
   conditional-mutual-information (CMI) terms.

The large production simulations are **not** required to reproduce the PDFs.
Their original raw output remains in the private `mixed_topo_private`
workspace; only the small plot-ready summary is distributed here.

## Recreate the figures

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements-plot.txt
python make_figures.py
```

This writes the following files to `figures/`:

- `final_figure.pdf`: domain-wall P0 and M1 violations;
- `uniform_final_v3.pdf`: uniform-dephasing P0 and M1 violations; and
- `M1violation_fragile.pdf`: the fragile-boundary Renyi-2 M1 violation.

To choose another destination:

```bash
python make_figures.py --output-dir path/to/output
```

The supported Python entry point is:

```python
from make_figures import make_figures

paths = make_figures("figures")
```

`make_figures(...)` reads `data/figure_data.npz`. It does not launch JAX,
access private data, or rerun a simulation.

## Run the scientific calculations

Install the full numerical dependencies with:

```bash
python -m pip install -r requirements.txt
```

The retained calculation paths are:

- `ZN_exact/`: exact/direct contraction for small domain-wall systems;
- `TNR_general_ZN_all_r/`: scalable domain-wall HOTRG calculation;
- `TNR_uniform_scan/`: uniform-noise exact and HOTRG calculations, including
  delayed contraction of saved coarse tensors; and
- `tnr_shared/`: contraction strings, tensor construction, rescaling, and
  shared HOTRG scan loops.

These programs produce raw `.npy` arrays, by default under
`calculation_output/`. That directory is ignored by Git. The production
parameter sets can be expensive, so the documentation starts with small
validation commands and explains which region terms must be combined.

See [`CALCULATIONS.md`](CALCULATIONS.md) for the solver map, equations, output
conventions, and example commands.

## Quantities shown in the figures

The P0 and M1 panels use the CMI residuals

$$
\delta_0 = S_{ABD} + S_{BCD} - S_{BD} - S_{ABCD},
$$

$$
\delta_1 = S_{AB} + S_{BC} - S_B - S_{ABC}.
$$

For the stored contraction outputs these are assembled from four region
contributions as

```text
delta = -(AB + BC - ABC - B).
```

The domain-wall M1 convention adds the appropriate topological offset. The
exact field definitions, array shapes, sample selections, and endpoint
conventions for the distributed figure data are recorded in
[`data/README.md`](data/README.md).

## Repository layout

```text
.
├── make_figures.py             # deterministic plotting entry point
├── data/                       # compact processed figure data
├── figures/                    # generated manuscript PDFs
├── ZN_exact/                   # exact domain-wall contractions
├── TNR_general_ZN_all_r/       # scalable domain-wall HOTRG
├── TNR_uniform_scan/           # uniform exact/HOTRG calculations
├── tnr_shared/                 # shared contraction and HOTRG utilities
├── CALCULATIONS.md             # numerical workflow documentation
├── requirements-plot.txt       # plotting-only dependencies
└── requirements.txt            # full plotting + JAX dependencies
```

Exploratory notebooks, superseded solver copies, generated raw arrays, and
old intermediate plots are intentionally omitted. The pre-cleanup source is
still recoverable from Git history and from the separate local backup clone.
