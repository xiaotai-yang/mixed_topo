# Project Map

## Canonical Solvers

### Uniform-Dephasing Solver

- Directory: `TNR_uniform_scan/`
- Primary runner: `run_uniform_cmi.py`
- Follow-up contraction runner: `contract_saved_tensors.py`
- Exact small-system helper: `exact.py`
- Legacy compatibility wrapper:
  - `tensor_computation.py`

This is the canonical code path for uniform dephasing. It supports region-based
execution and a two-stage workflow where coarse tensors can be saved first and
contracted later. Its direct-contraction helpers are for the uniform problem
only.

### Domain-Wall Solver

- Directory: `TNR_general_ZN_all_r/`
- Primary runner: `run_domain_wall_cmi.py`
- Legacy compatibility wrapper:
  - `test.py`

This is the canonical domain-wall workflow. It computes the full set of region
log-probabilities needed for `M1` and `P0` CMI estimates. It is a scalable
HOTRG solver, not an exact benchmark.

### Exact Domain-Wall Benchmark

- Directory: `ZN_exact/`
- Primary runner: `domain_wall_m1.py`

This directory remains active as the exact benchmark/reference solver for
small-system domain-wall checks. Use it to validate `TNR_general_ZN_all_r`
qualitatively on tractable cases.

## Non-Canonical / Archived Branches

- `archive/legacy_code/TNR_scan_ZN_all_r/`
  Partial or experimental scan branch. Not the main domain-wall solver.
- `archive/legacy_code/TNR_uniform_ZN_all_r/`
  Older uniform `Z_N` branch.
- `archive/legacy_code/TNR_2nd/`
  Second-generation experimental branch.
- `archive/legacy_code/TNR_general/`
  Older general branch.
- `archive/legacy_code/TNR_scan_rec/`
  Recursive scan experiment.
- `archive/legacy_code/gilt_test/`
  GILT-focused experiment.
- `archive/legacy_domain_wall_z2/M1_P0/`
  Older `Z2` domain-wall predecessor. Superseded by later exact/debug branches
  and by the scalable TNR workflow.
- `archive/legacy_domain_wall_z2/M1_P0_correct/`
  Historical exact `Z2` baseline retained for comparison, but not an active
  public workflow.
- `archive/legacy_domain_wall_z2/domain_wall_m1/`
  Exploratory predecessor with hand-built direct-contraction logic and debug
  plotting.
- `archive/legacy_domain_wall_z2/domain_wall_m1_sanity_check/`
  Debug fork of `domain_wall_m1`. See the archive note for the preserved frozen
  sanity-check seed.
- `archive/legacy_domain_wall_z2/domain_wall_P0/`
  Older `Z2`-specific `P0` and mixed `M1` workspace, including historical code,
  notebooks, and preserved output data. Superseded by `ZN_exact/` for exact
  domain-wall checks and by `TNR_general_ZN_all_r/` for scalable `P0`/`M1`
  estimates.
- `archive/legacy_exact/ZN_exact_naive/`
  Older exact predecessor that is less general than `ZN_exact/`.

## Shared Helpers

- `tnr_shared/tensor_contraction_common.py`
  Shared contraction-string and column-contraction helpers.
- `tnr_shared/tensor_set_common.py`
  Shared helpers for constructing tensor-template arrays.
- `tnr_shared/hotrg_scan.py`
  Shared scan-first HOTRG loop helpers used by the canonical runners.

## Safety / Recovery

- `archive/code_backup_2026-04-19/`
  Code-only snapshot created before reorganization.

Excluded from the backup:

- `.venv/`
- `__pycache__/`
- `jax_ir_dumps/`
- `record/`
- `domain_wall_m1_data/`
- `domain_wall_P0/` at the repository root before it was later archived under
  `archive/legacy_domain_wall_z2/domain_wall_P0/`
- `P0_data/`
- `TNR_uniform_scan/data/`
- generated binary assets such as `.npy`, `.png`, `.pdf`, `.gif`, `.jpg`,
  `.key`, `.pages`, and `.prof`
