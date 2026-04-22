from __future__ import annotations

import jax.numpy as jnp


def materialize_tensor_array(full_tensor_fn, p: jnp.ndarray, config_init: jnp.ndarray) -> jnp.ndarray:
    """Build all local templates once and index them with the given config."""
    num_states = p.shape[0] + 1
    templates = jnp.stack([full_tensor_fn(m, p) for m in range(num_states)], axis=0)
    return templates[config_init]
