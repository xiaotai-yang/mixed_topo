import jax
from functools import partial
from util import *
from jax.random import PRNGKey, split, uniform, randint, bernoulli

def tensor_set_bulk(n, p, config_init, use_BC):
    N = p.shape[0] + 1
    # 2) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        config_init = config_init[n:4*n, n:4*n]

    # 3) build our two‐state template and index it
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)

    return tensor_arr

def tensor_set_AB(n, p, config_init, type):

    if type == "AB_P0":
        a = 2 * n; b = 3 * n; c = 3 * n
    elif type == "B_P0":
        config_init = config_init[n:4*n, n:4*n]
        a = n ; b = 2*n ; c = 2*n
    elif type == "AB_M1_bloch1":
        a = 2*n ; b = 3*n ; c = 4*n
    elif type == "ABC_M1_bloch3-1":
        a = 2 * n; b = 4 * n; c = 4 * n

    N = p.shape[0] + 1
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]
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
    tensor_arr = tensor_arr.at[a-1, b].set(idx_topright(p))

    # corner bottome left
    tensor_arr = tensor_arr.at[c-1, a-1].set(corner_botleft(0, p))
    tensor_arr = tensor_arr.at[c, a].set(corner_botleft(0, p))
    tensor_arr = tensor_arr.at[c-1, a].set(idx_botleft(p))

    # corner bottom right
    tensor_arr = tensor_arr.at[c-1, b].set(corner_botright(0, p))
    tensor_arr = tensor_arr.at[c, b-1].set(corner_botright(0, p))
    tensor_arr = tensor_arr.at[c-1, b-1].set(idx_botright(p))

    return tensor_arr


def tensor_set_ABC_M1_bloch1(n, p, config_init):
    ya = 3 * n; xa = 2*n ; b = 2 * n; c = 4 * n

    N = p.shape[0] + 1
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]
    loop = (jnp.sum(config_init[ya: c + 1, xa - 1:b + 1]) - config_init[c, xa - 1] - config_init[c, b]) % N

    # bulk
    tensor_arr = tensor_arr.at[ya + 1: c, xa : b].set(jnp.tile(void_tensor(p), (c - ya - 1, b - xa, 1, 1, 1, 1)))

    # edge
    tensor_arr = tensor_arr.at[ya + 1:c - 1, xa - 1].set(jnp.tile(edge_left(0, p), (c - ya - 2, 1, 1, 1, 1)))  # left
    tensor_arr = tensor_arr.at[ya, xa :b ].set(jnp.tile(edge_top(0, p), (b - xa, 1, 1, 1, 1)))  # top
    tensor_arr = tensor_arr.at[ya + 1:c - 1, b].set(jnp.tile(edge_right(0, p), (c - ya - 2, 1, 1, 1, 1)))  # right
    tensor_arr = tensor_arr.at[c, xa + 1:b - 1].set(jnp.tile(edge_bot(0, p), (b - xa - 2, 1, 1, 1, 1)))  # bot

    # corner top left
    tensor_arr = tensor_arr.at[ya, xa - 1].set(corner_topleft(loop, p))

    # corner top right
    tensor_arr = tensor_arr.at[ya, b].set(corner_topright(0, p))

    # corner bottome left
    tensor_arr = tensor_arr.at[c - 1, xa - 1].set(corner_botleft(0, p))
    tensor_arr = tensor_arr.at[c, xa].set(corner_botleft(0, p))
    tensor_arr = tensor_arr.at[c - 1, xa].set(idx_botleft(p))

    # corner bottom right
    tensor_arr = tensor_arr.at[c - 1, b].set(corner_botright(0, p))
    tensor_arr = tensor_arr.at[c, b - 1].set(corner_botright(0, p))
    tensor_arr = tensor_arr.at[c - 1, b - 1].set(idx_botright(p))

    return tensor_arr


def tensor_set_B_M1_bloch1(n, p, config_init):
    config_init = config_init[n:4*n, n:4*n]
    a = n; b = 2 * n; c = 3 * n
    N = p.shape[0] + 1
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]
    #bulk
    tensor_arr = tensor_arr.at[a: c - 1, a: b].set(jnp.tile(void_tensor(p), (c-1-a, b-a, 1, 1, 1, 1)))

    # edge
    tensor_arr = tensor_arr.at[a + 1:c - 1, a - 1].set(jnp.tile(void_left(0, p), (c - a - 2, 1, 1, 1, 1)))  # left
    tensor_arr = tensor_arr.at[a - 1, a + 1:b - 1].set(jnp.tile(void_top(0, p), (b - a - 2, 1, 1, 1, 1)))  # top
    tensor_arr = tensor_arr.at[a + 1:c - 1, b].set(jnp.tile(void_right(0, p), (c - a - 2, 1, 1, 1, 1)))  # right
    tensor_arr = tensor_arr.at[c - 1, a : b].set(jnp.tile(void_invbot(0, p), (b - a, 1, 1, 1, 1)))  # bot

    # corner top left
    tensor_arr = tensor_arr.at[a, a - 1].set(void_top_left(0, p))
    tensor_arr = tensor_arr.at[a - 1, a].set(void_top_left(0, p))

    # corner top right
    tensor_arr = tensor_arr.at[a-1, b-1].set(corner_topright(0, p))
    tensor_arr = tensor_arr.at[a, b].set(corner_topright(0, p))

    # corner bottome left
    tensor_arr = tensor_arr.at[c-1, a-1].set(void_invbot_left(0, p))

    # corner bottom right
    tensor_arr = tensor_arr.at[c-1, b].set(void_invbot_right(0, p))

    return tensor_arr


def tensor_set_BC_M1_bloch1(n, p, config_init):
    config_init = config_init[n:4 * n, n:4 * n]
    ya = 3 * n; xa = 2*n ; b = 2 * n; c = 3 * n
    N = p.shape[0] + 1
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]
    # bulk
    tensor_arr = tensor_arr.at[ya + 1: c - 1, xa: b].set(jnp.tile(void_tensor(p), (c - ya - 2, b - xa, 1, 1, 1, 1)))

    # edge
    tensor_arr = tensor_arr.at[ya + 1 : c - 1, xa - 1].set(jnp.tile(void_left(0, p), (c - ya - 2, 1, 1, 1, 1)))  # left
    tensor_arr = tensor_arr.at[ya, xa : b].set(jnp.tile(void_top(0, p), (b - xa, 1, 1, 1, 1)))  # top
    tensor_arr = tensor_arr.at[ya + 1:c - 1, b].set(jnp.tile(void_right(0, p), (c - ya - 2, 1, 1, 1, 1)))  # right
    tensor_arr = tensor_arr.at[c - 1, xa: b].set(jnp.tile(void_invbot(0, p), (b - xa, 1, 1, 1, 1)))  # bot

    # corner top left
    tensor_arr = tensor_arr.at[ya, xa - 1].set(void_top_left(0, p))

    # corner top right
    tensor_arr = tensor_arr.at[ya, b].set(corner_topright(0, p))

    # corner bottome left
    tensor_arr = tensor_arr.at[c - 1, xa - 1].set(void_invbot_left(0, p))

    # corner bottom right
    tensor_arr = tensor_arr.at[c - 1, b].set(void_invbot_right(0, p))

    return tensor_arr

batch_tensor_set_bulk = vmap(tensor_set_bulk, (None, None, 0, None))
batch_tensor_set_AB = vmap(tensor_set_AB, (None, None, 0, None))
batch_tensor_set_ABC_M1_bloch1 = vmap(tensor_set_ABC_M1_bloch1, (None, None, 0))
batch_tensor_set_B_M1_bloch1 = vmap(tensor_set_B_M1_bloch1, (None, None, 0))
batch_tensor_set_BC_M1_bloch1 = vmap(tensor_set_BC_M1_bloch1, (None, None, 0))

