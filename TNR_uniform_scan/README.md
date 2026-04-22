# Uniform Solver

`TNR_uniform_scan/` is the canonical solver for the uniform-dephasing problem.

- Main runner: `run_uniform_cmi.py`
- Delayed contraction runner: `contract_saved_tensors.py`
- Exact small-system helper: `exact.py`

The exact/direct-contraction path here is only for the uniform workflow. It is
not a replacement for the domain-wall exact benchmark in `ZN_exact/`.
