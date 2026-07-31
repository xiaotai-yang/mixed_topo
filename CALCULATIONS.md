# Numerical calculation guide

The manuscript figures can be regenerated directly from `data/figure_data.npz`.
This document describes the retained source code that produced or validates
the underlying raw region contributions. Production calculations can require
substantial memory and accelerator time; the commands below intentionally use
small parameters for code-path validation.

## Common structure

All three solvers construct tensor networks for the four region terms entering
conditional mutual information. With the sign convention used by the stored
log-probabilities,

```text
CMI = -(AB + BC - ABC - B).
```

For P0, the `AB` contribution is built with the P0 boundary condition. For M1,
the domain-wall runner adds the model's topological offset after contraction.
The calculation runners save raw or aggregated NumPy arrays; they do not
modify `data/figure_data.npz`.

## 1. Exact domain-wall contraction

Entry point: `ZN_exact/domain_wall_m1.py`

This is the reference calculation for small domain-wall systems. It samples
plaquette configurations, constructs the ABC and BC tensor networks, contracts
them from both boundaries, and evaluates the AB, B, ABC, and BC contributions
for both P0 and M1.

Small validation run:

```bash
python ZN_exact/domain_wall_m1.py \
  --n 2 \
  --batch-size 1 \
  --num-samples 1 \
  --array-number 1 \
  --p-arr 0.10
```

The default output directory is `calculation_output/domain_wall_exact/`.
Each run writes the probability grid plus P0/M1 means and standard deviations.
Runtime and memory grow rapidly with `n`; the manuscript data used many more
independent seeds and samples than this validation command.

Important modules:

- `ZN_exact/tensor_contraction.py`: contraction strings and row/column folds;
- `ZN_exact/prob.py`: region-specific log-probability contractions;
- `ZN_exact/coord_index.py`: geometry-to-array index maps; and
- `ZN_exact/util.py`: tensor construction and configuration sampling.

## 2. Scalable domain-wall HOTRG

Entry point: `TNR_general_ZN_all_r/run_domain_wall_cmi.py`

This path applies recursive blocking and higher-order tensor renormalization
group (HOTRG) truncation before the final contraction. It evaluates all region
terms in one run and reports P0 and M1 estimates. `chi` controls the retained
bond dimension and therefore the cost/accuracy tradeoff.

Small validation run:

```bash
python TNR_general_ZN_all_r/run_domain_wall_cmi.py \
  --n 4 \
  --batch-size 1 \
  --num-samples 1 \
  --chi 4 \
  --p-arr 0.08 0.08
```

Outputs go to `calculation_output/domain_wall_hotrg/` unless `--output-dir` is
provided. This solver is the scalable comparison path; `ZN_exact/` remains the
small-system accuracy reference.

Important modules:

- `TNR_general_ZN_all_r/HOTRG.py`: projectors and x/y coarse-graining steps;
- `TNR_general_ZN_all_r/tensor_set.py`: region-specific tensor networks;
- `TNR_general_ZN_all_r/tensor_contraction.py`: final network contraction; and
- `tnr_shared/hotrg_scan.py`: shared scan-based HOTRG orchestration.

## 3. Uniform-dephasing calculation

Entry point: `TNR_uniform_scan/run_uniform_cmi.py`

Uniform P0 and M1 are assembled from separately calculated region files. For a
small lattice, set `--save-tensor False` to contract immediately. For example:

```bash
python TNR_uniform_scan/run_uniform_cmi.py \
  --n 2 \
  --batch-size 1 \
  --num-samples 1 \
  --chi 4 \
  --region AB_P0 \
  --save-tensor False \
  --p-arr 0.10
```

Repeat with the four P0 labels (`AB_P0`, `BC_P0`, `ABC_P0`, `B_P0`) or the four
M1 labels (`AB_M1`, `BC_M1`, `ABC_M1`, `B_M1`), then combine their arrays using
the CMI equation above.

For larger jobs the runner can save the coarse tensor first (the default):

```bash
python TNR_uniform_scan/run_uniform_cmi.py \
  --n 16 --chi 8 --region ABC_M1 --save-tensor True

python TNR_uniform_scan/contract_saved_tensors.py \
  --n 16 --chi 8 --region ABC_M1
```

Both commands must use identical sampling, bond-dimension, output-directory,
scratch-directory, and `--p-arr` arguments. Coarse tensors default to
`calculation_output/uniform_scratch/`; contracted values and RG scales default
to `calculation_output/uniform/`.

`TNR_uniform_scan/exact.py` supplies a direct small-system P0 reference without
HOTRG truncation.

## Shared tensor utilities

`tnr_shared/` contains only code used by more than one retained solver:

- generation of einsum strings for row/column contraction;
- stable tensor rescaling with accumulated logarithmic scale;
- materialization of lattice tensors from configuration labels; and
- the common alternating x/y HOTRG scan loop.

## Relation to the distributed figure data

- Domain-wall P0/M1 curves in `data/figure_data.npz` were aggregated from the
  exact calculation's matching private records.
- Uniform curves are the frozen manuscript values; later jobs were added to
  the same private directory, so the submitted vector figure remains the
  authority for that processed summary.
- The fragile Renyi-2 curves come from the private `CMI_renyi.npy` result. The
  public repository distributes those selected curves but does not include the
  large private workspace.

The exact selected records, shapes, and endpoint conventions are documented in
`data/README.md`.
