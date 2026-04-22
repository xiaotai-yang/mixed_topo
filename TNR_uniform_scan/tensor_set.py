import jax
from functools import partial
from util import *
from jax.random import PRNGKey, split, uniform, randint, bernoulli

from tnr_shared.tensor_set_common import materialize_tensor_array

def tensor_set_bulk(n, p, config_init, use_BC):
    N = p.shape[0] + 1
    # 2) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        config_init = config_init[n:4*n, n:4*n]

    # 3) build our two‐state template and index it
    return materialize_tensor_array(full_tensor, p, config_init)

def tensor_set_AB(n, p, config_init, type):

    if type == "AB_P0":
        a = 2 * n; b = 3 * n; c = 3 * n
    elif type == "B_P0":
        config_init = config_init[n:4*n, n:4*n]
        a = n ; b = 2*n ; c = 2*n

    N = p.shape[0] + 1
    tensor_arr = materialize_tensor_array(full_tensor, p, config_init)
    loop = (jnp.sum(config_init[a - 1: c + 1, a - 1:b + 1]) - config_init[a - 1, a - 1]
            - config_init[a - 1, b] - config_init[c, a - 1] - config_init[c, b]) % N

    #bulk
    tensor_arr = tensor_arr.at[a: c, a:b].set(jnp.tile(void_tensor(p), (c - a , b - a, 1, 1, 1, 1)))

    # edge
    tensor_arr = tensor_arr.at[a + 1:c - 1, a - 1].set(jnp.tile(edge_left(0, p), (c - a - 2, 1, 1, 1, 1)))  # left
    tensor_arr = tensor_arr.at[a - 1, a + 1:b - 1].set(jnp.tile(edge_top(0, p), (b - a - 2, 1, 1, 1, 1)))  # top
    tensor_arr = tensor_arr.at[a + 1:c - 1, b].set(jnp.tile(edge_right(0, p), (c - a - 2, 1, 1, 1, 1)))  # right
    tensor_arr = tensor_arr.at[c, a + 1:b - 1].set(jnp.tile(edge_bot(0, p), (b - a - 2, 1, 1, 1, 1)))  # bot

    # corner top left
    tensor_arr = tensor_arr.at[a, a - 1].set(corner_topleft(loop, p))
    tensor_arr = tensor_arr.at[a - 1, a].set(corner_topleft(0, p))
    tensor_arr = tensor_arr.at[a, a].set(idx_topleft(p))

    # corner top right
    tensor_arr = tensor_arr.at[a-1, b-1].set(corner_topright(0, p))
    tensor_arr = tensor_arr.at[a, b].set(corner_topright(0, p))
    tensor_arr = tensor_arr.at[a, b - 1].set(idx_topright(p))

    # corner bottome left
    tensor_arr = tensor_arr.at[c-1, a-1].set(corner_botleft(0, p))
    tensor_arr = tensor_arr.at[c, a].set(corner_botleft(0, p))
    tensor_arr = tensor_arr.at[c-1, a].set(idx_botleft(p))

    # corner bottom right
    tensor_arr = tensor_arr.at[c-1, b].set(corner_botright(0, p))
    tensor_arr = tensor_arr.at[c, b-1].set(corner_botright(0, p))
    tensor_arr = tensor_arr.at[c-1, b-1].set(idx_botright(p))

    return tensor_arr

def _apply_prime_ab_hole(tensor_arr, p, config_init, a, b, c):
    N = p.shape[0] + 1
    loop = (jnp.sum(config_init[a - 1: c + 1, a - 1:b + 1]) - config_init[a - 1, a - 1]
            - config_init[a - 1, b] - config_init[c, a - 1] - config_init[c, b]) % N

    # bulk
    tensor_arr = tensor_arr.at[a:c, a:b].set(jnp.tile(void_tensor(p), (c - a, b - a, 1, 1, 1, 1)))

    # edge
    tensor_arr = tensor_arr.at[a + 1:c - 1, a - 1].set(jnp.tile(edge_left(0, p), (c - a - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[a - 1, a + 1:b - 1].set(jnp.tile(edge_top(0, p), (b - a - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[a + 1:c - 1, b].set(jnp.tile(edge_right(0, p), (c - a - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[c, a + 1:b - 1].set(jnp.tile(edge_bot(0, p), (b - a - 2, 1, 1, 1, 1)))

    # corner top left
    tensor_arr = tensor_arr.at[a, a - 1].set(corner_topleft(loop, p))
    tensor_arr = tensor_arr.at[a - 1, a].set(corner_topleft(0, p))
    tensor_arr = tensor_arr.at[a, a].set(idx_topleft(p))

    # corner top right
    tensor_arr = tensor_arr.at[a - 1, b - 1].set(corner_topright(0, p))
    tensor_arr = tensor_arr.at[a, b].set(corner_topright(0, p))
    tensor_arr = tensor_arr.at[a, b - 1].set(idx_topright(p))

    # corner bottom left
    tensor_arr = tensor_arr.at[c - 1, a - 1].set(corner_botleft(0, p))
    tensor_arr = tensor_arr.at[c, a].set(corner_botleft(0, p))
    tensor_arr = tensor_arr.at[c - 1, a].set(idx_botleft(p))

    # corner bottom right
    tensor_arr = tensor_arr.at[c - 1, b].set(corner_botright(0, p))
    tensor_arr = tensor_arr.at[c, b - 1].set(corner_botright(0, p))
    tensor_arr = tensor_arr.at[c - 1, b - 1].set(idx_botright(p))

    return tensor_arr


def _apply_prime_outer_shell(tensor_arr, p, config_init, c):
    tensor_arr = tensor_arr.at[1:c, 0].set(
        vmap(full_tensor_right, in_axes=(0, None))(config_init[1:c, 0], p)
    )
    tensor_arr = tensor_arr.at[0, 1:c].set(
        vmap(full_tensor_bot, in_axes=(0, None))(config_init[0, 1:c], p)
    )
    tensor_arr = tensor_arr.at[1:c, -1].set(
        vmap(full_tensor_left, in_axes=(0, None))(config_init[1:c, -1], p)
    )
    tensor_arr = tensor_arr.at[-1, 1:c].set(
        vmap(full_tensor_top, in_axes=(0, None))(config_init[-1, 1:c], p)
    )
    tensor_arr = tensor_arr.at[0, 0].set(full_tensor_null(0, p))
    tensor_arr = tensor_arr.at[0, -1].set(full_tensor_null(0, p))
    tensor_arr = tensor_arr.at[c, 0].set(full_tensor_null(0, p))
    tensor_arr = tensor_arr.at[c, -1].set(full_tensor_null(0, p))

    return tensor_arr


def tensor_set_P0_prime(n, p, config_init, type):
    # Region A is not decohered
    a = n ; b = 2 * n ; c = 3 * n 

    tensor_arr = materialize_tensor_array(full_tensor, p, config_init)
    if type == "AB_P0_prime":
        tensor_arr = _apply_prime_ab_hole(tensor_arr, p, config_init, a, b, c)
    elif type != "ABC_P0_prime":
        raise ValueError(f"Unsupported prime region type: {type}")

    return _apply_prime_outer_shell(tensor_arr, p, config_init, c)



def tensor_set_B_M1_block1(n, p, config_init):
    ### ### ### ### ###
    ### ### ### ### ###
    ### ### ### ### ###
    ### ###     ### ###
    ### ###     ### ###
    ### ###     ### ###
    ### ###     ### ###
    ### ###     ### ###
    ### ###     ### ###

    config_init = config_init[n:4*n, n:4*n]
    a = n; b = 2 * n; c = 3 * n

    N = p.shape[0] + 1
    tensor_arr = materialize_tensor_array(full_tensor, p, config_init)
    #bulk
    tensor_arr = tensor_arr.at[a: c , a: b].set(jnp.tile(void_tensor(p), (c-a, b-a, 1, 1, 1, 1)))

    # edge
    tensor_arr = tensor_arr.at[a + 1:c, a - 1].set(jnp.tile(void_left(p), (c - a - 1, 1, 1, 1, 1)))  # left
    tensor_arr = tensor_arr.at[a - 1, a + 1:b - 1].set(jnp.tile(void_top(p), (b - a - 2, 1, 1, 1, 1)))  # top
    tensor_arr = tensor_arr.at[a + 1:c , b].set(jnp.tile(void_right(p), (c - a - 1, 1, 1, 1, 1)))  # right
    #tensor_arr = tensor_arr.at[c - 1, a : b].set(jnp.tile(void_invbot(p), (b - a, 1, 1, 1, 1)))  # bot

    # corner top left
    tensor_arr = tensor_arr.at[a, a - 1].set(void_top_left(p))
    tensor_arr = tensor_arr.at[a - 1, a].set(void_top_left(p))

    # corner top right
    tensor_arr = tensor_arr.at[a-1, b-1].set(void_top_right(p))
    tensor_arr = tensor_arr.at[a, b].set(void_top_right(p))

    return tensor_arr

def tensor_set_AB_prime_M1_block1(n, p, config_init):
    config_init = config_init[n:4*n, n:4*n]
    a = n; b = 2 * n; c = 3 * n

    N = p.shape[0] + 1
    tensor_arr = materialize_tensor_array(full_tensor, p, config_init)
    #bulk
    tensor_arr = tensor_arr.at[a: c , a: b].set(jnp.tile(void_tensor(p), (c-a, b-a, 1, 1, 1, 1)))

    # edge
    tensor_arr = tensor_arr.at[a + 1:c, a - 1].set(jnp.tile(void_left(p), (c - a - 1, 1, 1, 1, 1)))  # left
    tensor_arr = tensor_arr.at[a - 1, a + 1:b - 1].set(jnp.tile(void_top(p), (b - a - 2, 1, 1, 1, 1)))  # top
    tensor_arr = tensor_arr.at[a + 1:c , b].set(jnp.tile(void_right(p), (c - a - 1, 1, 1, 1, 1)))  # right
    #tensor_arr = tensor_arr.at[c - 1, a : b].set(jnp.tile(void_invbot(p), (b - a, 1, 1, 1, 1)))  # bot

    # corner top left
    tensor_arr = tensor_arr.at[a, a - 1].set(void_top_left(p))
    tensor_arr = tensor_arr.at[a - 1, a].set(void_top_left(p))

    # corner top right
    tensor_arr = tensor_arr.at[a-1, b-1].set(void_top_right(p))
    tensor_arr = tensor_arr.at[a, b].set(void_top_right(p))

    return tensor_arr


def tensor_set_BC_M1_block1(n, p, config_init):
    config_init = config_init[n:4*n, n:4*n]
    a = n; b = 2 * n; c = 3 * n
    N = p.shape[0] + 1
    tensor_arr = materialize_tensor_array(full_tensor, p, config_init)
    #bulk
    tensor_arr = tensor_arr.at[b: c, a: b].set(jnp.tile(void_tensor(p), (c - b, b - a, 1, 1, 1, 1)))

    # edge
    tensor_arr = tensor_arr.at[b + 1:c , a - 1].set(jnp.tile(void_left(p), (c - b - 1, 1, 1, 1, 1)))  # left
    tensor_arr = tensor_arr.at[b - 1, a + 1:b - 1].set(jnp.tile(void_top(p), (b - a - 2, 1, 1, 1, 1)))  # top
    tensor_arr = tensor_arr.at[b + 1:c , b].set(jnp.tile(void_right(p), (c - b - 1, 1, 1, 1, 1)))  # right
    #tensor_arr = tensor_arr.at[c - 1, a : b].set(jnp.tile(void_invbot(p), (b - a, 1, 1, 1, 1)))  # bot

    # corner top left
    tensor_arr = tensor_arr.at[b, a - 1].set(void_top_left(p))
    tensor_arr = tensor_arr.at[b - 1, a].set(void_top_left(p))

    # corner top right
    tensor_arr = tensor_arr.at[b-1, b-1].set(void_top_right(p))
    tensor_arr = tensor_arr.at[b, b].set(void_top_right(p))

    return tensor_arr


def tensor_set_ABC_M1_block1(n, p, config_init, type):
    if type == "ABC_M1":
        ay = 3*n ; ax = 2*n ; b = 3*n ; c = 4*n
    elif type == "AB_M1":
        ay = 2*n ; ax = 2*n ; b = 3*n ; c = 4*n
    N = p.shape[0] + 1
    tensor_arr = materialize_tensor_array(full_tensor, p, config_init)
    loop = (jnp.sum(config_init[ay - 1: c + 1, ax - 1:b + 1]) - config_init[ay - 1, ax - 1]
            - config_init[ay - 1, b] - config_init[c, ax - 1] - config_init[c, b]) % N

    #bulk
    tensor_arr = tensor_arr.at[ay: c, ax:b].set(jnp.tile(void_tensor(p), (c - ay , b - ax, 1, 1, 1, 1)))

    # edge
    tensor_arr = tensor_arr.at[ay + 1:c - 1, ax - 1].set(jnp.tile(edge_left(0, p), (c - ay - 2, 1, 1, 1, 1)))  # left
    tensor_arr = tensor_arr.at[ay - 1, ax + 1:b - 1].set(jnp.tile(edge_top(0, p), (b - ax - 2, 1, 1, 1, 1)))  # top
    tensor_arr = tensor_arr.at[ay + 1:c - 1, b].set(jnp.tile(edge_right(0, p), (c - ay - 2, 1, 1, 1, 1)))  # right
    tensor_arr = tensor_arr.at[c, ax + 1:b - 1].set(jnp.tile(edge_bot(0, p), (b - ax - 2, 1, 1, 1, 1)))  # bot

    # corner top left
    tensor_arr = tensor_arr.at[ay, ax - 1].set(corner_topleft(loop, p))
    tensor_arr = tensor_arr.at[ay - 1, ax].set(corner_topleft(0, p))
    tensor_arr = tensor_arr.at[ay, ax].set(idx_topleft(p))

    # corner top right
    tensor_arr = tensor_arr.at[ay-1, b-1].set(corner_topright(0, p))
    tensor_arr = tensor_arr.at[ay, b].set(corner_topright(0, p))
    tensor_arr = tensor_arr.at[ay, b - 1].set(idx_topright(p))

    # corner bottome left
    tensor_arr = tensor_arr.at[c-1, ax-1].set(corner_botleft(0, p))
    tensor_arr = tensor_arr.at[c, ax].set(corner_botleft(0, p))
    tensor_arr = tensor_arr.at[c-1, ax].set(idx_botleft(p))

    # corner bottom right
    tensor_arr = tensor_arr.at[c-1, b].set(corner_botright(0, p))
    tensor_arr = tensor_arr.at[c, b-1].set(corner_botright(0, p))
    tensor_arr = tensor_arr.at[c-1, b-1].set(idx_botright(p))

    return tensor_arr

batch_tensor_set_bulk = vmap(tensor_set_bulk, (None, None, 0, None))
batch_tensor_set_AB = vmap(tensor_set_AB, (None, None, 0, None))
batch_tensor_set_P0_prime = vmap(tensor_set_P0_prime, (None, None, 0, None))
batch_tensor_set_M1_prime = vmap(tensor_set_M1_prime, (None, None, 0, None))
batch_tensor_set_B_M1_block1 = vmap(tensor_set_B_M1_block1, (None, None, 0))
batch_tensor_set_BC_M1_block1 = vmap(tensor_set_BC_M1_block1, (None, None, 0))
batch_tensor_set_ABC_M1_block1 = vmap(tensor_set_ABC_M1_block1, (None, None, 0, None))
