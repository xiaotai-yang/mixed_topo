from __future__ import annotations

import string
from functools import partial

import jax
import jax.numpy as jnp


def einsum_strs_initial(n: int) -> tuple[str, ...]:
    """Build the left-to-right contraction strings for the first row."""
    lbl = string.ascii_letters
    subs = []
    term = f"{lbl[n]}{lbl[0]}"
    for i in range(1, n - 1):
        term2 = f"{lbl[n]}{lbl[n + 1]}{lbl[i]}"
        out = f"{lbl[: i + 1]}{lbl[n + 1]}"
        subs.append(f"{term},{term2}->{out}")
        term = f"{lbl[: i + 1]}{lbl[n]}"
    term2 = f"{lbl[n]}{lbl[n - 1]}"
    out = f"{lbl[:n]}"
    subs.append(f"{term},{term2}->{out}")
    return tuple(subs)


def einsum_strs_column(n: int) -> tuple[str, ...]:
    """Build the per-column contraction strings for the running tensor."""
    lbl = string.ascii_letters
    subs = []
    term1 = lbl[:n]
    term2 = f"{lbl[0]}{lbl[n + 1]}{lbl[n]}"
    out = f"{lbl[n]}{lbl[n + 1]}{lbl[1:n]}"
    subs.append(f"{term1},{term2}->{out}")
    term1 = f"{lbl[0]}{lbl[n]}{lbl[1:n]}"
    for j in range(1, n - 1):
        term2 = f"{lbl[n]}{lbl[j]}{lbl[n + 2]}{lbl[n + 1]}"
        out = f"{lbl[:j]}{lbl[n + 1]}{lbl[n + 2]}{lbl[j + 1:n]}"
        subs.append(f"{term1},{term2}->{out}")
        term1 = f"{lbl[: j + 1]}{lbl[n]}{lbl[j + 1:n]}"
    term2 = f"{lbl[n]}{lbl[n - 1]}{lbl[n + 1]}"
    out = f"{lbl[: n - 1]}{lbl[n + 1]}"
    subs.append(f"{term1},{term2}->{out}")
    return tuple(subs)


@jax.jit
def rescale_tensor(t: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Rescale a tensor by its max absolute value and accumulate log-scale."""
    max_abs_val = jnp.max(jnp.abs(t))
    safe_max_abs_val = jnp.maximum(max_abs_val, 1e-50)
    return t / safe_max_abs_val, jnp.log(safe_max_abs_val)


@partial(jax.jit, static_argnums=(2,))
def process_col(
    tensor: jnp.ndarray,
    t_arr: tuple[jnp.ndarray, ...],
    einsum_strs: tuple[str, ...],
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fold a single column into the running tensor network contraction."""
    log_scale = 0.0
    for sub, tpl in zip(einsum_strs, t_arr):
        tensor = jnp.einsum(sub, tensor, tpl)
        tensor, log_scale_step = rescale_tensor(tensor)
        log_scale += log_scale_step
    return tensor, log_scale
