# Scalable Domain-Wall Solver

`TNR_general_ZN_all_r/` is the canonical scalable domain-wall solver.

- Main runner: `run_domain_wall_cmi.py`
- Method: HOTRG / tensor RG
- Output: `M1` and `P0` CMI estimates

This directory is the main production workflow for large system sizes, but it
is not exact. Use `ZN_exact/` for small-system validation checks.
