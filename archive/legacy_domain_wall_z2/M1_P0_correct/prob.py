from tensor_contraction import *
from coord_index import *
from util import *
from jax.random import PRNGKey, split, uniform, randint, bernoulli


def _bulk_step(p, str_col):
    """
    Returns a lax.scan step function that
    does one row of the 'bulk' contraction.
    Closes over `p` and `str_col` (both static).
    """
    def step(carry, row):
        tensor, log_s = carry
        # row[0] is the first slice, row[-1] the last
        t_ini = jnp.einsum("abcd, de->abce", row[0], inverse_boundary_T(p))[..., 0]
        t_end = jnp.einsum("abcd, d->abc", row[-1],   boundary_T_tensor(p))
        t_arr = (t_ini, *row[1:-1], t_end)
        new_tensor, step_scale = process_col(tensor, t_arr, str_col)
        return (new_tensor, log_s + step_scale), None
    return step

@partial(jax.jit, static_argnums=(0, 3, 4, 5))
def log_Pr_bulk_pre_func(n, p, config_init, str_ini, str_col, use_BC):
    # 1) build full config_init of shape (5n × 3n)

    # 2) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        config_init = config_init[n:4*n, :2*n]
        x, y = n, 2*n
    else:
        x, y = 2*n, 3*n

    # 3) build our two‐state template and index it
    T0 = full_tensor(0, p)     # → shape (2,2,2,2)
    T1 = full_tensor(1, p)     # → shape (2,2,2,2)
    templates = jnp.stack([T0, T1], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)

    # 4) do the “ABC” contraction loop
    tensor, log_scale = process_initial(p, tensor_arr[0], str_ini)
    step_fn = _bulk_step(p, str_col)
    (tensor, log_scale), _ = lax.scan(step_fn, (tensor, log_scale), tensor_arr[1:x])

    tensor_end, log_scale_end = process_initial(p, tensor_arr[-1], str_ini)
    (tensor_end, log_scale_end), _ = lax.scan(step_fn, (tensor_end, log_scale_end), tensor_arr[-2:-x-1:-1])
    return tensor, log_scale, tensor_end, log_scale_end

@partial(jax.jit, static_argnums=(0, 3, 4))
def log_Pr_bulk_func(n, p, config_init, str_col, use_BC, tensor, log_scale, tensor_end, log_scale_end):
    # 1) build full config_init of shape (5n × 3n)

    # 2) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        config_init = config_init[n:4*n, :2*n]
        init_x = n
    else:
        init_x = 2*n

    # 3) build our two‐state template and index it
    T0 = full_tensor(0, p)     # → shape (2,2,2,2)
    T1 = full_tensor(1, p)     # → shape (2,2,2,2)
    templates = jnp.stack([T0, T1], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)

    step_fn = _bulk_step(p, str_col)
    (tensor, log_scale), _ = lax.scan(step_fn, (tensor, log_scale), tensor_arr[init_x:-init_x])

    Pr  = jnp.sum(tensor * tensor_end)
    log_scale += log_scale_end
    return jnp.log(Pr) + log_scale


def ab_step(p, str_AB_col):
    """
    Returns a scan‐compatible step function for the AB‐only
    middle‐column contraction (the “n-2” loop).
    """
    bt = boundary_T_tensor(p)
    def step(carry, elems):
        tensor, log_scale = carry
        mid_elem, row2 = elems
        # build the t_arr just like in your loop
        t_end = jnp.einsum("abcd, d -> abc", row2[-1], bt)
        t_arr = (mid_elem, *tuple(row2[:-1]), t_end)
        new_tensor, step_scale = process_col(tensor, t_arr, str_AB_col)
        return (new_tensor, log_scale + step_scale), None
    return step

@partial(jax.jit, static_argnums=(0, 3, 4, 5))
def log_Pr_AB_func(n, p, plaq_active, str_shrink, str_AB_col, str_expand, tensor, log_scale_total, tensor_end, log_scale_end):
    '''
    t_1: first (2n-1)*(3n-1) tensor
    t_col1: following (2n) tensor
    t_2: following n*(2n-1) tensor
    t_col2: following (2n) tensor
    t_3: following (2n-1)*(3n-1) tensor
    '''

    num_plaq_main = 14*n**2
    num_middle = 3 * (n - 1) - 1
    num_corner = 2

    T0 = full_tensor(0, p); T1 = full_tensor(1, p)
    main_templates = jnp.stack([T0, T1], axis=0)  # shape (2, 2,2,2,2)
    IE0 = inner_edge_tensor(0, p); IE1 = inner_edge_tensor(1, p)
    mid_templates = jnp.stack([IE0, IE1], axis=0)
    C0 = inner_edge_corner_tensor(0, p); C1 = inner_edge_corner_tensor(1, p)
    corner_templates = jnp.stack([C0, C1], axis=0)

    loop = jnp.sum(plaq_active[2*n:3*n, :n]) % 2
    plaq_active = plaq_active.at[2*n:3*n, :n].set(0)
    plaq_active = plaq_active.at[2*n, 0].set(loop)

    #jax.debug.print("plaq_active:{}", plaq_active)

    plaq_index = jnp.arange(num_plaq_main + num_middle + num_corner)
    plaq_coord = batch_index_to_coord_AB(n, plaq_index, num_plaq_main, num_middle)

    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]
    tensor_arr = main_templates[config_init[:num_plaq_main]]
    t_middle = mid_templates[config_init[num_plaq_main:num_plaq_main+num_middle]]
    t_corner = corner_templates[config_init[num_plaq_main+num_middle:]]

    t_col1 = tensor_arr[(2*n)*(3*n):(2*n)*(3*n)+2*n]
    t_2 = tensor_arr[(2*n)*(3*n)+2*n:(2*n)*(3*n)+2*n+(n-2)*(2*n)].reshape((n-2, 2*n, 2, 2, 2, 2))
    t_col2 = jnp.flip(tensor_arr[(2*n)*(3*n)+2*n+(n-2)*(2*n):(2*n)*(3*n)+2*n+(n-2)*(2*n)+2*n], axis = 0)

    # shrinking column
    t_end = jnp.einsum("abcd, d -> abc", t_col1[-1], boundary_T_tensor(p))
    t_arr = tuple(t_middle[:n-1]) + (t_corner[0],) + tuple(t_col1[:-1]) + (t_end, )
    tensor, log_scale_step = process_col(tensor, t_arr, str_shrink)
    log_scale_total += log_scale_step

    # n - 2 column on AB only
    mid_slice = t_middle[n - 1: n - 1 + (n - 2)]
    t2_slice = t_2[: (n - 2)]

    # build the scan step and run it
    step_fn = ab_step(p, str_AB_col)
    (tensor, log_scale_total), _ = lax.scan(step_fn, (tensor, log_scale_total), (mid_slice, t2_slice))

    # expanding column (reversing order)
    t_ini = jnp.einsum("abcd, d -> abc", t_col2[0], boundary_T_tensor(p))
    t_arr = (t_ini, ) + tuple(t_col2[1:]) + (t_corner[1], ) + tuple(t_middle[2*n-3:])
    tensor, log_scale_step = process_col(tensor, t_arr, str_expand)
    log_scale_total += log_scale_step


    # Final 2n column
    Pr = jnp.sum(tensor * tensor_end)
    log_Pr = jnp.log(Pr) + log_scale_total + log_scale_end

    return log_Pr


def bulk_step_B(p, str_col):
    """
    Returns a scan-compatible step function that
    folds one “row” tensor into (tensor, log_scale).
    """
    def step(carry, row):
        tensor, log_scale = carry
        # pull off the first and last subtensors
        t_ini = jnp.einsum("abcd, d -> abc", row[0], boundary_T_tensor(p))
        t_end = jnp.einsum("abcd, d -> abc", row[-1], boundary_T_tensor(p))
        # assemble the list
        t_arr = (t_ini, *row[1:-1], t_end)
        # delegate to your shared contraction routine
        new_tensor, step_scale = process_col(tensor, t_arr, str_col)
        return (new_tensor, log_scale + step_scale), None
    return step

@partial(jax.jit, static_argnums=(0, 3))
def log_Pr_B_func(n, p, plaq_active, str_B_col, tensor, log_scale_total, tensor_end, log_scale_end):
    num_plaq = 5 * n ** 2
    # 2) build the two “templates” for m=0 or m=1
    T0 = full_tensor(0, p)  # shape (2,2,2,2)
    T1 = full_tensor(1, p)  # shape (2,2,2,2)
    # 3) stack them along a new “m” axis:
    templates = jnp.stack([T0, T1], axis=0)

    plaq_active = plaq_active[n:4*n, :2*n]
    plaq_index = jnp.arange(num_plaq)
    plaq_coord = batch_index_to_coord_B(plaq_index, n)
    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]
    tensor_arr = templates[config_init]

    t_2 = tensor_arr[(n-1)*(2*n)+(2*n):(n-1)*(2*n)+(2*n)+n**2].reshape((n, n, 2, 2, 2, 2))

    revision_vec_end = n_tensor_product_shape_2(n, p)
    tensor = jnp.tensordot(tensor, revision_vec_end, axes=(list(range(n)), list(range(n))))
    tensor_end = jnp.tensordot(tensor_end, revision_vec_end, axes=(list(range(n)), list(range(n))))
    #t_2
    step_fn = bulk_step_B(p, str_B_col)
    (tensor, log_scale_total), _ = lax.scan(step_fn,(tensor, log_scale_total), t_2)

    Pr = jnp.sum(tensor*tensor_end)
    log_Pr = jnp.log(Pr) + log_scale_total + log_scale_end
    return log_Pr

@partial(jax.jit, static_argnums=(0, 3))
def log_Pr_AB_func_P0(n, p, plaq_active, str_B_col, tensor, log_scale_total, tensor_end, log_scale_end):
    num_plaq = 14 * n ** 2
    # 2) build the two “templates” for m=0 or m=1
    T0 = full_tensor(0, p)  # shape (2,2,2,2)
    T1 = full_tensor(1, p)  # shape (2,2,2,2)
    # 3) stack them along a new “m” axis:
    templates = jnp.stack([T0, T1], axis=0)

    plaq_index = jnp.arange(num_plaq)
    plaq_coord = batch_index_to_coord_AB_P0(plaq_index, n)
    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]
    tensor_arr = templates[config_init]

    t_2 = tensor_arr[(2*n-1)*(3*n) + 3*n : (2*n-1)*(3*n) + 3*n + n*(2*n)].reshape((n, 2*n, 2, 2, 2, 2))

    revision_vec_end = n_tensor_product_shape_2(n, p)
    tensor = jnp.tensordot(tensor, revision_vec_end, axes=(list(range(n)), list(range(n))))
    tensor_end = jnp.tensordot(tensor_end, revision_vec_end, axes=(list(range(n)), list(range(n))))
    #t_2
    step_fn = bulk_step_B(p, str_B_col)
    (tensor, log_scale_total), _ = lax.scan(step_fn,(tensor, log_scale_total), t_2)

    Pr = jnp.sum(tensor*tensor_end)
    log_Pr = jnp.log(Pr) + log_scale_total + log_scale_end
    return log_Pr

batch_log_Pr_bulk_pre = vmap(vmap(log_Pr_bulk_pre_func, (None, None, 0, None, None, None)), (None, 0, 0, None, None, None))
batch_log_Pr_bulk = vmap(vmap(log_Pr_bulk_func, (None, None, 0, None, None, 0, 0, 0, 0)), (None, 0, 0, None, None, 0, 0, 0, 0))
batch_log_Pr_AB = vmap(vmap(log_Pr_AB_func, (None, None, 0, None, None, None, 0, 0, 0, 0)), (None, 0, 0, None, None, None, 0, 0, 0, 0))
batch_log_Pr_B = vmap(vmap(log_Pr_B_func, (None, None, 0, None, 0, 0, 0, 0)), (None, 0, 0, None, 0, 0, 0, 0))
batch_log_Pr_AB_P0 = vmap(vmap(log_Pr_AB_func_P0, (None, None, 0, None, 0, 0, 0, 0)), (None, 0, 0, None, 0, 0, 0, 0))
