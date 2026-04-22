import jax
from functools import partial
from util import *
from jax.random import PRNGKey, split, uniform, randint, bernoulli


@partial(jax.jit, static_argnums=(0, -1))
def tensor_set_bulk(n, p, config_init, use_BC):
    N = p.shape[0] + 1
    # 2) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        config_init = config_init[n:4*n, :2*n]

    # 3) build our two‐state template and index it
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)
    return tensor_arr

@partial(jax.jit, static_argnums=(0,))
def tensor_set_AB(n, p, config_init):
    N = p.shape[0] + 1
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]
    loop = (jnp.sum(config_init[2*n-1:3*n+1, :n+1]) - config_init[2*n-1, n] - config_init[3*n, n]) % N
    tensor_arr = tensor_arr.at[2*n-1, 0].set(inner_edge_tensor_left_top(loop, p)) # left top
    tensor_arr = tensor_arr.at[2*n-1, 1:n-1].set(jnp.tile(inner_edge_tensor_left(0, p), (n-2 , 1, 1, 1, 1))) # left
    tensor_arr = tensor_arr.at[2*n-1, n-1].set(inner_edge_corner_tensor_left(0, p))
    tensor_arr = tensor_arr.at[2*n : 3*n, 0].set(jnp.tile(void_top(p), (n, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n : 3*n, 1:n].set(jnp.tile(void_tensor(p), (n, n - 1 , 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n+1 : 3*n-1, n].set(jnp.tile(inner_edge_tensor_bottom(0, p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n, n].set(inner_edge_corner_tensor_left(0, p))
    tensor_arr = tensor_arr.at[3*n-1, n].set(inner_edge_corner_tensor_right(0, p))
    tensor_arr = tensor_arr.at[2*n, n-1].set(void_bottom_left_AB(p))
    tensor_arr = tensor_arr.at[3*n-1, n-1].set(void_bottom_right_AB(p))
    tensor_arr = tensor_arr.at[3*n, 0].set(inner_edge_tensor_right_top(0, p))
    tensor_arr = tensor_arr.at[3*n, 1:n-1].set(jnp.tile(inner_edge_tensor_right(0, p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[3*n, n-1].set(inner_edge_corner_tensor_right(0, p))
    return tensor_arr

@partial(jax.jit, static_argnums=(0, -1))
def tensor_set_B(n, p, config_init, use_BC):
    N = p.shape[0] + 1
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)
    tensor_arr = tensor_arr.at[2*n-1, 0].set(inner_B_left_top(p))
    tensor_arr = tensor_arr.at[2*n-1, 1:n-1].set(jnp.tile(inner_B_left(p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n-1, n-1].set(inner_B_left_bottom(p))
    tensor_arr = tensor_arr.at[2*n:3*n, 0].set(jnp.tile(void_zero_boundary(p), (n, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n:3*n, 1:n].set(jnp.tile(void_tensor(p), (n, n-1, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n, n].set(inner_B_left_bottom(p))
    tensor_arr = tensor_arr.at[2*n+1:3*n-1, n].set(jnp.tile(inner_B_bottom(p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[3*n-1, n].set((inner_B_right_bottom(p)))
    tensor_arr = tensor_arr.at[3*n, 0].set(inner_B_right_top(p))
    tensor_arr = tensor_arr.at[3*n, 1:n-1].set(jnp.tile(inner_B_right(p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[3*n, n-1].set(inner_B_right_bottom(p))
    if use_BC:
        return tensor_arr[n:4*n, :2*n]
    else:
        return tensor_arr


batch_tensor_set_bulk = vmap(tensor_set_bulk, (None, None, 0, None))
batch_tensor_set_AB = vmap(tensor_set_AB, (None, None, 0))
batch_tensor_set_B = vmap(tensor_set_B, (None, None, 0, None))
