# Scalable domain-wall HOTRG solver

`run_domain_wall_cmi.py` computes the AB, B, ABC, BC, and P0-modified AB region
terms for a domain wall. It samples plaquette configurations with JAX, reduces
the lattice using HOTRG at bond dimension `chi`, performs the remaining tensor
contraction, and saves P0/M1 means and standard deviations.

Use this path for scalable calculations. Use `../ZN_exact/` as the untruncated
small-system reference. Shared scan and contraction helpers live in
`../tnr_shared/`.

Run `python TNR_general_ZN_all_r/run_domain_wall_cmi.py --help` from the
repository root for all parameters. See `../CALCULATIONS.md` for a small
validation command and the output conventions.
