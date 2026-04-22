from __future__ import annotations

import jax.numpy as jnp
from jax import lax


def run_xy_scan(A, B, C, D, rg_scale, num_steps, x_step, y_step):
    """Apply repeated HOTRG x/y steps using `lax.scan`."""
    if num_steps <= 0:
        return A, B, C, D, rg_scale

    def body(carry, _):
        A_, B_, C_, D_, rg_scale_ = carry
        A_, B_, C_, D_, rg = x_step(A_, B_, C_, D_)
        rg_scale_ = rg_scale_ + rg
        A_, B_, C_, D_, rg = y_step(A_, B_, C_, D_)
        rg_scale_ = rg_scale_ + rg
        return (A_, B_, C_, D_, rg_scale_), None

    (A, B, C, D, rg_scale), _ = lax.scan(
        body,
        (A, B, C, D, rg_scale),
        xs=None,
        length=num_steps,
    )
    return A, B, C, D, rg_scale


def run_hotrg_pipeline(
    coarse_lattice,
    rg_scale,
    *,
    split_quad,
    first_x_step,
    first_y_step,
    x_step,
    y_step,
    combine_quad,
    num_xy_steps,
    final_x_step,
):
    """Shared scan-first HOTRG loop for the canonical runners."""
    A0, B0, C0, D0, rg = split_quad(coarse_lattice)
    rg_scale = rg_scale + rg

    A, B, C, D, rg = first_x_step(A0, B0, C0, D0)
    rg_scale = rg_scale + rg

    A, B, C, D, rg = first_y_step(A, B, C, D)
    rg_scale = rg_scale + rg

    A, B, C, D, rg_scale = run_xy_scan(
        A,
        B,
        C,
        D,
        rg_scale,
        num_xy_steps,
        x_step,
        y_step,
    )

    if final_x_step is not None:
        A, B, C, D, rg = final_x_step(A, B, C, D)
        rg_scale = rg_scale + rg

    return combine_quad(A, B, C, D), rg_scale


def recursive_coarse_grain_scan(
    arr_,
    *,
    num_steps,
    split_quad,
    four_to_one,
):
    """Apply repeated coarse-graining steps with `lax.scan`."""
    if num_steps <= 0:
        return arr_, jnp.zeros((), dtype=arr_.dtype)

    def body(carry, _):
        A0, B0, C0, D0, scale = split_quad(carry)
        return four_to_one(A0, B0, C0, D0), scale

    coarse_lattice, scales = lax.scan(body, arr_, xs=None, length=num_steps)
    return coarse_lattice, jnp.sum(scales, axis=0)
