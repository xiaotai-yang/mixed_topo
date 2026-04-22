import jax
from functools import partial
from util import *
from jax.random import PRNGKey, split, uniform, randint, bernoulli

def tensor_set_bulk(n, p, config_init, use_BC):
    N = p.shape[0] + 1
    # 2) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        config_init = config_init[n:4*n, :2*n]

    # 3) build our two‐state template and index it
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)

    return tensor_arr


batch_tensor_set_bulk = vmap(tensor_set_bulk, (None, None, 0, None))
