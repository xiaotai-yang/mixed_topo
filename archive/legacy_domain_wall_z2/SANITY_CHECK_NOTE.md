# Preserved Sanity-Check Note

The archived `domain_wall_m1_sanity_check/` branch contains one useful
deterministic debug setup that was preserved as a note instead of as active
code.

- Source: `archive/legacy_domain_wall_z2/domain_wall_m1_sanity_check/domain_wall_m1.py`
- Frozen key used in place of random batch keys:
  `jnp.array([[[2734240918, 1641363161]]], dtype=jnp.uint32)`

Purpose of the old sanity-check run:

- force a deterministic plaquette configuration
- compare `w_B`, `w_BC`, `w_AB`, `w_ABC`, and `w_AB_P0`
- inspect the resulting `CMI_M1` and `CMI_P0` values from the old direct
  contraction pipeline

If a future regression test is needed, use this frozen key for a small-system
comparison against `ZN_exact/` rather than reviving the full archived branch as
active workflow.
