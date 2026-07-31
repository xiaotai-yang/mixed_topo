# Mixed-state topological-phase figure reproduction

This repository contains the **minimal code and processed data needed to
reproduce the three numerical figures supplied with the manuscript**:

- `final_figure.pdf`: violations of **P0** and **M1** at a dephasing boundary;
- `uniform_final_v3.pdf`: the corresponding violations in a uniformly
  dephased bulk; and
- `M1violation_fragile.pdf`: the Rényi-2 **M1** violation for the fragile
  boundary.

The original project also contained large tensor-network solvers, Monte Carlo
drivers, exploratory notebooks, intermediate plots, and historical copies.
Those are intentionally omitted here. The expensive simulations do not need
to be rerun to reproduce the published plots.

## Quick start

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
python make_figures.py
```

The command writes all three PDFs to `figures/`. A different destination can
be selected with:

```bash
python make_figures.py --output-dir path/to/output
```

The plotting routine can also be called from Python:

```python
from make_figures import make_figures

paths = make_figures("figures")
```

`make_figures(...)` is the only public entry point. It reads
`data/figure_data.npz`; it does not access the private raw-data directory or
launch a simulation.

## What is plotted

For both the boundary and uniform-bulk calculations, the panels show two
conditional-mutual-information residuals:

$$
\delta_0 = S_{ABD} + S_{BCD} - S_{BD} - S_{ABCD},
$$

$$
\delta_1 = S_{AB} + S_{BC} - S_B - S_{ABC}.
$$

The middle panels plot these quantities against dephasing probability \(p\)
for several linear subsystem sizes \(r\). The right-hand panels use logarithmic
axes to expose their decay with \(r\), away from the transition. In the
boundary figure, the high-\(p\) **M1** residual is plotted as
\(\delta_1-1\), because \(\delta_1\) approaches one in that regime.

The fragile-boundary figure plots the Rényi-2 version of the **M1** violation
in units of \(\log 2\). It approaches one only at \(p=1/2\), while for every
displayed \(p<1/2\) it decreases rapidly as \(r\) grows.

## Data and provenance

`data/figure_data.npz` is a compact, plot-ready summary containing the
published means and standard errors. It is small enough to distribute with
the code and contains no raw Monte Carlo samples.

The boundary summary was aggregated from the matching records in the private
`domain_wall_m1_data/` directory. The fragile-boundary curves come from the
stored `CMI_renyi.npy` result. The private uniform-data directory continued to
receive later runs after the manuscript panel was frozen, so the uniform
summary is taken from the archived vector PDF that produced the submitted
figure. Because that PDF was exported by Matplotlib as vector paths, its curve
and error-bar coordinates preserve the plotted numerical values without
raster digitization.

The exact array names, shapes, sample selections, and endpoint conventions are
documented in [`data/README.md`](data/README.md).

## Repository layout

```text
.
├── make_figures.py          # one plotting entry point
├── data/
│   ├── README.md            # field-by-field data documentation
│   └── figure_data.npz      # compact processed data
├── figures/                 # generated manuscript PDFs
└── requirements.txt
```

The scientific computation that generated the raw data is deliberately
outside this reproduction repository. Git history retains the former public
code if a historical implementation is needed.
