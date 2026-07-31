# Exact domain-wall reference calculation

`domain_wall_m1.py` is the direct-contraction reference for small domain-wall
systems. It samples configurations, contracts the ABC and BC networks from
both ends, evaluates the AB and B insertions, and saves P0/M1 estimates.

The contraction cost grows rapidly with lattice size. Use this implementation
for validation and the `../TNR_general_ZN_all_r/` HOTRG path for scalable runs.

Run `python ZN_exact/domain_wall_m1.py --help` from the repository root for all
parameters. See `../CALCULATIONS.md` for a minimal validation command and a map
of the supporting modules.
