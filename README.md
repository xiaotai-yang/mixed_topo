# Mixed Topology Project Map

This repository contains several generations of tensor-network code for
computing conditional mutual information (CMI) in dephased toric-code style
models. The project has been cleaned up to make the main workflows easier to
find without deleting older experiments.

## Canonical Workflows

- `TNR_uniform_scan/`
  Uniform-dephasing CMI workflow. Main runners:
  `TNR_uniform_scan/run_uniform_cmi.py` and
  `TNR_uniform_scan/contract_saved_tensors.py`
- `TNR_general_ZN_all_r/`
  Scalable HOTRG domain-wall CMI workflow. Main runner:
  `TNR_general_ZN_all_r/run_domain_wall_cmi.py`
- `ZN_exact/`
  Exact domain-wall benchmark for small systems. Main runner:
  `ZN_exact/domain_wall_m1.py`

## Safety Backup

- `archive/code_backup_2026-04-19/`
  Code-only snapshot taken before the cleanup. Large generated datasets were
  intentionally excluded.

## Archived Legacy Code

- `archive/legacy_code/`
  Older or partial TNR branches kept for reference:
  `TNR_scan_ZN_all_r`, `TNR_uniform_ZN_all_r`, `TNR_2nd`, `TNR_general`,
  `TNR_scan_rec`, and `gilt_test`.
- `archive/legacy_domain_wall_z2/`
  Older `Z2` domain-wall direct-contraction and debug branches kept for
  historical reference:
  `M1_P0`, `M1_P0_correct`, `domain_wall_m1`, and
  `domain_wall_m1_sanity_check`.
- `archive/legacy_exact/`
  Older exact predecessor code kept for reference:
  `ZN_exact_naive`.

## Analysis And Figures

- `analysis/`
  Analysis scripts and notebooks.
- `figures/final/`
  Polished outputs that were previously in the project root.
- `figures/exploratory/`
  Intermediate or exploratory plots.
- `archive/legacy_notebooks/`
  Superseded or unrelated notebooks kept for reference.

## Additional Notes

- Large data directories such as `domain_wall_m1_data/`, `P0_data/`, and
  `TNR_uniform_scan/data/` were left in place in this first cleanup pass.
- The old `domain_wall_P0/` workspace has now been archived under
  `archive/legacy_domain_wall_z2/domain_wall_P0/` rather than kept as an active
  solver directory.
- `TNR_uniform_scan/exact.py` and the direct small-`n` contraction path in
  `TNR_uniform_scan/` apply only to the uniform-noise workflow. They are not a
  replacement for the domain-wall exact benchmark in `ZN_exact/`.
- `TNR_general_ZN_all_r/` is the main scalable domain-wall solver, but it is
  not exact. Use `ZN_exact/` when you need a small-system validation baseline.
- Domain-wall `P0` is already covered by the active domain-wall paths in
  `ZN_exact/` and `TNR_general_ZN_all_r/`; the archived `domain_wall_P0/`
  directory is preserved only for historical comparison and old outputs.
- A compatibility wrapper remains at the old `test.py` path in
  `TNR_general_ZN_all_r/`, and `tensor_computation.py` remains as the old
  contraction wrapper in `TNR_uniform_scan/`.
- A more detailed map is available in `docs/project_map.md`.
