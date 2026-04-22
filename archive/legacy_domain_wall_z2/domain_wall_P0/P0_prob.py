from P0_tensor_contraction import *
from jax.random import PRNGKey, split, uniform, randint, bernoulli
from jax import vmap
from P0_coord_index import *

@partial(jax.jit, static_argnums=(0, 1, 4, 5))
def log_Pr_bulk_func(x, y, p, key, str_ini, str_col):
    key, key_h, key_v, key_rest = split(key, 4)
    h_active = bernoulli(key_h, p, (x + 1, y)).astype(jnp.int32)
    v_active = bernoulli(key_v, p, (x, y + 1)).astype(jnp.int32)
    config_init = (h_active[:-1, :] + h_active[1:, :] + v_active[:, :-1] + v_active[:, 1:]) % 2

    # 2) build the two “templates” for m=0 or m=1
    T0 = full_tensor(0, p)  # shape (2,2,2,2)
    T1 = full_tensor(1, p)  # shape (2,2,2,2)
    # 3) stack them along a new “m” axis:
    templates = jnp.stack([T0, T1], axis=0)
    # 4) index into that template with your random mask:
    tensor_arr = templates[config_init]

    tensor, log_scale_total = process_initial(p, tensor_arr[0] ,str_ini)
    for i in range(1, x):
        t_ini = jnp.einsum("abcd, d -> abc", tensor_arr[i][0], boundary_T_tensor(p))
        t_end = jnp.einsum("abcd, d -> abc", tensor_arr[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(tensor_arr[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step
    revision_vec = n_tensor_product_shape_2(y, p)
    Pr = jnp.sum(tensor*revision_vec)
    log_Pr = jnp.log(Pr) + log_scale_total
    #jax.debug.print("log_scale:{}", log_scale_total)
    return log_Pr

@partial(jax.jit, static_argnums=(0, 1, 4, 5, 6, 7, 8))
def log_Pr_annulus_func(m, l, p, key, str_ini, str_col, str_shrink, str_AB_col, str_expand):
    num_plaq_main = (2 * l + m) ** 2 - m ** 2
    num_middle = 4 * (m - 2)
    num_corner = 4
    middle_coords, corner_coords = get_middle_and_corner_coords_annulus(l, m)

    T0 = full_tensor(0, p)
    T1 = full_tensor(1, p)
    main_templates = jnp.stack([T0, T1], axis=0)  # shape (2, 2,2,2,2)
    IE0 = inner_edge_tensor(0, p)
    IE1 = inner_edge_tensor(1, p)
    mid_templates = jnp.stack([IE0, IE1], axis=0)  # shape (2, 2, 2)
    CE0 = inner_edge_corner_tensor(0, p)
    CE1 = inner_edge_corner_tensor(1, p)
    corner_templates = jnp.stack([CE0, CE1], axis=0)

    key, key_h, key_v, key_rest = split(key, 4)
    h_active = bernoulli(key_h, p, (2 * l + m + 1, 2 * l + m)).astype(jnp.int32)
    v_active = bernoulli(key_v, p, (2 * l + m, 2 * l + m + 1)).astype(jnp.int32)
    plaq_active = (h_active[1:, :] + h_active[:-1, :] + v_active[:, 1:] + v_active[:, :-1]) % 2
    loop = jnp.sum(plaq_active[l:l+m, l:l+m]) % 2
    plaq_active = plaq_active.at[l:l+m, l:l+m].set(0)
    plaq_active = plaq_active.at[l, l].set(loop)

    plaq_index = jnp.arange(num_plaq_main + num_middle + num_corner)
    plaq_coord = batch_get_coord_from_index_annulus(plaq_index, l, m, num_plaq_main, num_middle, middle_coords, corner_coords)
    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]

    tensor_ = main_templates[config_init[:num_plaq_main]]
    t_middle = mid_templates[config_init[num_plaq_main:num_plaq_main + num_middle]]
    #jax.debug.print("plaq_middle:{}", config_init[num_plaq_main:num_plaq_main + num_middle])
    t_corner = corner_templates[config_init[num_plaq_main + num_middle:]]

    t_1 = tensor_[:l*(2*l+m)].reshape((l, (2*l+m), 2, 2, 2, 2))
    t_2 = tensor_[l*(2*l+m):-l*(2*l+m)].reshape((m, 2*l, 2, 2, 2, 2))
    t_3 = tensor_[-l*(2*l+m):].reshape((l, (2*l+m), 2, 2, 2, 2))
    #Initial column
    tensor, log_scale_total = process_initial(p, t_1[0] ,str_ini)

    # first l*n column
    for i in range(1, l):
        t_ini = jnp.einsum("abcd, d -> abc", t_1[i][0], boundary_T_tensor(p))
        t_end = jnp.einsum("abcd, d -> abc", t_1[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_1[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step
    # shrinking column
    t_ini = jnp.einsum("abcd, d -> abc", t_2[0][0], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, d -> abc", t_2[0][-1], boundary_T_tensor(p))
    t_arr = (t_ini, ) + tuple(t_2[0][1:l])  + (t_corner[0], ) + tuple(t_middle[:m-2]) + (t_corner[1], ) + tuple(t_2[0][l:2*l-1]) + (t_end, )
    tensor, log_scale_step = process_col(tensor, t_arr, str_shrink)
    log_scale_total += log_scale_step

    # middle m*n-2 column
    for i in range(1, m-1):
        t_ini = jnp.einsum("abcd, d -> abc", t_2[i][0], boundary_T_tensor(p))
        t_end = jnp.einsum("abcd, d -> abc", t_2[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_2[i][1:l]) + (t_middle[m-2+(i-1)], ) + (t_middle[2*m-4 + i -1], ) + tuple(t_2[i][l:2*l-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_AB_col)
        log_scale_total += log_scale_step
    # expanding column
    t_ini = jnp.einsum("abcd, d -> abc", t_2[-1][0], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, d -> abc", t_2[-1][-1], boundary_T_tensor(p))
    t_arr = (t_ini, ) + tuple(t_2[-1][1:l])  + (t_corner[2], ) + tuple(t_middle[-(m-2):]) + (t_corner[3], ) + tuple(t_2[-1][l:2*l-1]) + (t_end, )
    tensor, log_scale_step = process_col(tensor, t_arr, str_expand)
    log_scale_total += log_scale_step

    # Final l*n column
    for i in range(l):
        t_ini = jnp.einsum("abcd, d -> abc", t_3[i][0], boundary_T_tensor(p))
        t_end = jnp.einsum("abcd, d -> abc", t_3[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_3[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step
    revision_vec_end = n_tensor_product_shape_2((2*l+m), p)
    Pr = jnp.sum(tensor*revision_vec_end)
    log_Pr = jnp.log(Pr) + log_scale_total
    return log_Pr

batch_log_Pr_bulk = vmap(vmap(log_Pr_bulk_func, in_axes=(None, None, None, 0, None, None)), (None, None, 0, 0, None, None))
batch_log_Pr_annulus = vmap(vmap(log_Pr_annulus_func, in_axes=(None, None, None, 0, None, None, None, None, None)), (None, None, 0, 0, None, None, None, None, None))

