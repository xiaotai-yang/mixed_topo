import jax
from functools import partial
from coord_index import *
from util import *
from jax.random import PRNGKey, split, uniform, randint, bernoulli

def tensor_set_bulk(n, p, config_init, use_BC):
    # 1) build full config_init of shape (5n × 3n)


    # 2) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        config_init = config_init[n:4*n, :2*n]

    # 3) build our two‐state template and index it
    T0 = full_tensor(0, p)     # → shape (2,2,2,2)
    T1 = full_tensor(1, p)     # → shape (2,2,2,2)
    templates = jnp.stack([T0, T1], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)

    return tensor_arr

def tensor_set_AB(n, p, config_init):
    T0 = full_tensor(0, p)     # → shape (2,2,2,2)
    T1 = full_tensor(1, p)     # → shape (2,2,2,2)
    templates = jnp.stack([T0, T1], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)
    loop = jnp.sum(config_init[2*n:3*n, :n]) % 2
    tensor_arr = tensor_arr.at[2*n, 0].set(inner_edge_tensor_left_boundary(loop, p)) # left top
    tensor_arr = tensor_arr.at[2*n, 1:n-1].set(jnp.tile(inner_edge_tensor_left(0, p), (n -2 , 1, 1, 1, 1))) # left
    tensor_arr = tensor_arr.at[2*n, n-1].set(inner_edge_corner_tensor_left(0, p))
    tensor_arr = tensor_arr.at[2*n+1 : 3*n-1, 0].set(jnp.tile(void_top(p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n+1 : 3*n-1, 1:n-1].set(jnp.tile(void_tensor(), (n - 2, n - 2 , 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n+1 : 3*n-1, n-1].set(jnp.tile(inner_edge_tensor_bottom(0, p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[3*n-1, 0].set(inner_edge_tensor_right_top(0, p))
    tensor_arr = tensor_arr.at[3*n-1, 1:n-1].set(jnp.tile(inner_edge_tensor_right(0, p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[3*n-1, n-1].set(inner_edge_corner_tensor_right(0, p))
    return tensor_arr

def tensor_set_B(n, p, config_init, use_BC):
    T0 = full_tensor(0, p)     # → shape (2,2,2,2)
    T1 = full_tensor(1, p)     # → shape (2,2,2,2)
    templates = jnp.stack([T0, T1], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)
    tensor_arr = tensor_arr.at[2*n, 0].set(inner_B_left_top(p))
    tensor_arr = tensor_arr.at[2*n, 1:n-1].set(jnp.tile(inner_B_left(p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n, n-1].set(inner_B_left_bottom(p))
    tensor_arr = tensor_arr.at[2*n+1:3*n-1, 0].set(jnp.tile(void_one_boundary(p), (n-2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n+1:3*n-1, 1:n-1].set(jnp.tile(void_tensor(), (n-2, n-2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n+1:3*n-1, n-1].set(jnp.tile(inner_B_bottom(p), (n-2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[3*n-1, 0].set(inner_B_right_top(p))
    tensor_arr = tensor_arr.at[3*n-1, 1:n-1].set(jnp.tile(inner_B_right(p), (n-2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[3*n-1, n-1].set(inner_B_right_bottom(p))
    if use_BC:
        return tensor_arr[n:4*n, :2*n]
    else:
        return tensor_arr

def corner_tensor(L):
    # top-left, top-right, bottom-left, bottom-right
    a = jnp.sum(L[0:2, 0:2], axis = (-3, -4)) # sum over left and top leg
    b = jnp.sum(L[0:2, -2:], axis = (-3, -2)) # sum over rifht and top leg
    c = jnp.sum(L[-2:, 0:2], axis = (-4, -1)) # sum over left and bottom leg
    d = jnp.sum(L[-2:, -2:], axis = (-2, -1)) # sum over right and bottom leg
    return a, b, c, d

def edge_tensor(L):
    # left, top, right, bottom
    left = jnp.sum(L[2:-2, 0:2], axis = -4) # sum over the left leg (a batch dimension in the beginning so axis = 1)
    top = jnp.sum(L[0:2, 2:-2], axis = -3) # sum over the top leg
    right = jnp.sum(L[2:-2, -2:], axis = -2) # sum over the right leg
    bottom = jnp.sum(L[-2:, 2:-2], axis = -1) # sum over the bottom leg
    return left, top, right, bottom
batch_tensor_set_bulk = vmap(tensor_set_bulk, (None, None, 0, None))
batch_tensor_set_AB = vmap(tensor_set_AB, (None, None, 0))
batch_tensor_set_B = vmap(tensor_set_B, (None, None, 0, None))
