# Uniform-dephasing tensor-network solver

`run_uniform_cmi.py` calculates one region contribution at a time for the
uniform-dephasing problem. Small networks can be contracted directly. Larger
networks can be coarse-grained and saved first, then completed with
`contract_saved_tensors.py`. `exact.py` is the untruncated small-system P0
reference.

The four required region outputs are combined as
`CMI = -(AB + BC - ABC - B)`. P0 and M1 use their corresponding region labels.

Run `python TNR_uniform_scan/run_uniform_cmi.py --help` from the repository
root for all parameters. See `../CALCULATIONS.md` for direct and two-stage
examples.
