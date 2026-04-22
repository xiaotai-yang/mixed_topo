from M1_tensor_contraction import *
from M1_coord_index import *
from util_M1 import *
from jax.random import PRNGKey, split, uniform, randint, bernoulli

@partial(jax.jit, static_argnums=(0, 3, 4, 5))
def log_Pr_bulk_func(n, p, config_init, str_ini, str_col, use_BC):
    # 1) build full config_init of shape (5n × 3n)


    # 2) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        config_init = config_init[n:4*n, :2*n]
        x, y = 3*n, 2*n
    else:
        x, y = 5*n, 3*n

    # 3) build our two‐state template and index it
    T0 = full_tensor(0, p)     # → shape (2,2,2,2)
    T1 = full_tensor(1, p)     # → shape (2,2,2,2)
    templates = jnp.stack([T0, T1], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)

    # 4) do the “ABC” contraction loop
    tensor, log_scale = process_initial(p, tensor_arr[0], str_ini)
    for i in range(1, x):
        t_ini = jnp.einsum(
            "abcd, de -> abce",
            tensor_arr[i][0],
            inverse_boundary_T(p)
        )[..., 0]
        t_end = jnp.einsum(
            "abcd, d -> abc",
            tensor_arr[i][-1],
            boundary_T_tensor(p)
        )
        t_arr = (t_ini, *tensor_arr[i][1:-1], t_end)
        tensor, step_scale = process_col(tensor, t_arr, str_col)
        log_scale += step_scale

    # 5) final contraction & log‐prob
    rev = n_tensor_product_shape_2(y, p)
    Pr  = jnp.sum(tensor * rev)
    return jnp.log(Pr) + log_scale


@partial(jax.jit, static_argnums=(0, 3, 4, 5, 6, 7, 8, 9))
def log_Pr_AB_func(n, p, plaq_active, str_ini, str_col, str_shrink, str_AB_col_ini, str_AB_col, str_AB_col_end, str_expand):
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
    #jax.debug.print("plaq_coord:{}", plaq_coord)

    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]
    #jax.debug.print("config_init:{}", config_init)
    tensor_arr = main_templates[config_init[:num_plaq_main]]
    t_middle = mid_templates[config_init[num_plaq_main:num_plaq_main+num_middle]]
    t_corner = corner_templates[config_init[num_plaq_main+num_middle:]]

    t_1 = tensor_arr[:(2*n)*(3*n)].reshape((2*n, 3*n, 2, 2, 2, 2))
    t_col1 = tensor_arr[6*n**2:6*n**2+2*n]
    t_2 = tensor_arr[6*n**2+2*n:6*n**2+2*n+(n-2)*2*n].reshape((n-2, 2*n, 2, 2, 2, 2))
    t_col2 = jnp.flip(tensor_arr[6*n**2+2*n+(n-2)*2*n:6*n**2+2*n+(n-1)*2*n], axis = 0)
    t_3 = tensor_arr[6*n**2+2*n+(n-1)*2*n:].reshape((2*n, 3*n, 2, 2, 2, 2))
    #Initial column
    tensor, log_scale_total = process_initial(p, t_1[0] ,str_ini)

    # 2n-1 column contraction
    for i in range(1, 2*n):
        t_ini = jnp.einsum("abcd, de -> abce", t_1[i][0], inverse_boundary_T(p))[:, :, :, 0]
        t_end = jnp.einsum("abcd, d -> abc", t_1[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_1[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step
    # shrinking column
    t_end = jnp.einsum("abcd, d -> abc", t_col1[-1], boundary_T_tensor(p))
    t_arr = tuple(t_middle[:n-1]) + (t_corner[0],) + tuple(t_col1[:-1]) + (t_end, )

    tensor, log_scale_step = process_col(tensor, t_arr, str_shrink)
    log_scale_total += log_scale_step

    # n column on AB only
    for i in range(n-2):
        t_end = jnp.einsum("abcd, d -> abc", t_2[i][-1], boundary_T_tensor(p))
        t_arr = (t_middle[n-1+i], ) + tuple(t_2[i][:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_AB_col)
        log_scale_total += log_scale_step

    # expanding column (reversing order)
    t_ini = jnp.einsum("abcd, d -> abc", t_col2[0], boundary_T_tensor(p))
    t_arr = (t_ini, ) + tuple(t_col2[1:]) + (t_corner[1], ) + tuple(t_middle[2*n-3:])
    tensor, log_scale_step = process_col(tensor, t_arr, str_expand)
    log_scale_total += log_scale_step

    # Final 2n-1 column
    for i in range(2*n):
        t_ini = jnp.einsum("abcd, de -> abce", t_3[i][0], inverse_boundary_T(p))[:, :, :, 0]
        t_end = jnp.einsum("abcd, d -> abc", t_3[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_3[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step

    revision_vec_end = n_tensor_product_shape_2(3*n, p)
    Pr = jnp.sum(tensor*revision_vec_end)
    log_Pr = jnp.log(Pr) + log_scale_total
    return log_Pr


@partial(jax.jit, static_argnums=(0, 3, 4, 5, 6, 7, 8, 9))
def log_Pr_B_func(n, p, plaq_active, str_ini, str_col, str_shrink_B, str_B_col_ini, str_B_col,  str_B_col_end, str_expand_B):
    num_plaq = 2 * (2 * n) * n + n ** 2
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

    t_1 = tensor_arr[:(n-1)*(2*n)].reshape((n-1, 2*n, 2, 2, 2, 2))
    t_shrink = tensor_arr[(n-1)*(2*n):(n-1)*(2*n)+2*n].reshape((2*n, 2, 2, 2, 2))
    t_2 = tensor_arr[(n-1)*(2*n)+(2*n):(n-1)*(2*n)+(2*n)+n**2].reshape((n, n, 2, 2, 2, 2))
    t_expand = jnp.flip(tensor_arr[(n-1)*(2*n)+(2*n)+n**2:(n-1)*(2*n)+(2*n)+n**2+(2*n)].reshape((2*n, 2, 2, 2, 2)), axis = 0)
    t_3 = tensor_arr[(n-1)*(2*n)+(2*n)+n**2+(2*n):].reshape((n-1, 2*n, 2, 2, 2, 2))

    tensor, log_scale_total = process_initial(p, t_1[0] ,str_ini)
    for i in range(1, n-1):
        t_ini = jnp.einsum("abcd, de -> abce", t_1[i][0], inverse_boundary_T(p))[:, :, :, 0]
        t_end = jnp.einsum("abcd, d -> abc", t_1[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_1[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step

    # shrink B
    t_ini = jnp.einsum("abcd, ce, d -> abe", t_shrink[0], inverse_boundary_T(p), boundary_T_tensor(p))[:, :, 0]
    t_shr = jnp.einsum("abcde, e -> abcd", t_shrink[1:n], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, d -> abc", t_shrink[-1], boundary_T_tensor(p))
    t_arr = (t_ini,) + tuple(t_shr) + tuple(t_shrink[n:2*n-1]) +(t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_shrink_B)
    log_scale_total += log_scale_step

    #t_2
    for i in range(n):
        t_ini = jnp.einsum("abcd, d -> abc", t_2[i][0], boundary_T_tensor(p))
        t_end = jnp.einsum("abcd, d -> abc", t_2[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_2[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_B_col)
        log_scale_total += log_scale_step

    #Expand B (reverse order)
    t_ini = jnp.einsum("abcd, d -> abc", t_expand[0], boundary_T_tensor(p))
    t_epd = jnp.einsum("abcde, e -> abcd", t_expand[n:2*n-1], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, ce, d -> abe", t_expand[-1], inverse_boundary_T(p), boundary_T_tensor(p))[:, :, 0]
    t_arr = (t_ini,) + tuple(t_expand[1:n]) + tuple(t_epd)  + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_expand_B)
    log_scale_total += log_scale_step

    #t3
    for i in range(n-1):
        t_ini = jnp.einsum("abcd, de -> abce", t_3[i][0], inverse_boundary_T(p))[:, :, :, 0]
        t_end = jnp.einsum("abcd, d -> abc", t_3[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_3[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step

    revision_vec_end = n_tensor_product_shape_2(2*n, p)
    Pr = jnp.sum(tensor*revision_vec_end)
    log_Pr = jnp.log(Pr) + log_scale_total
    return log_Pr

@partial(jax.jit, static_argnums=(0, 3, 4, 5, 6, 7, 8, 9))
def log_Pr_AB_func_P0(n, p, plaq_active, str_ini, str_col, str_shrink_B, str_B_col_ini, str_B_col,  str_B_col_end, str_expand_B):
    num_plaq = 2 * 2 * n * (3*n) + 2*n**2
    # 2) build the two “templates” for m=0 or m=1
    T0 = full_tensor(0, p)  # shape (2,2,2,2)
    T1 = full_tensor(1, p)  # shape (2,2,2,2)
    # 3) stack them along a new “m” axis:
    templates = jnp.stack([T0, T1], axis=0)

    plaq_index = jnp.arange(num_plaq)
    plaq_coord = batch_index_to_coord_AB_P0(plaq_index, n)
    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]
    tensor_arr = templates[config_init]

    t_1 = tensor_arr[:(2*n-1)*3*n].reshape((2*n-1, 3*n, 2, 2, 2, 2))
    t_shrink = tensor_arr[(2*n-1)*3*n : 6*n**2].reshape((3*n, 2, 2, 2, 2))
    t_2 = tensor_arr[6*n**2: 8*n**2].reshape((n, 2*n, 2, 2, 2, 2))
    t_expand = jnp.flip(tensor_arr[8*n**2 : 8*n**2+3*n].reshape((3*n, 2, 2, 2, 2)), axis = 0)
    t_3 = tensor_arr[8*n**2+3*n:].reshape((2*n-1, 3*n, 2, 2, 2, 2))

    tensor, log_scale_total = process_initial(p, t_1[0] ,str_ini)
    for i in range(1, 2*n - 1):
        t_ini = jnp.einsum("abcd, de -> abce", t_1[i][0], inverse_boundary_T(p))[:, :, :, 0]
        t_end = jnp.einsum("abcd, d -> abc", t_1[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_1[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step

    # shrink B
    t_ini = jnp.einsum("abcd, ce, d -> abe", t_shrink[0], inverse_boundary_T(p), boundary_T_tensor(p))[:, :, 0]
    t_shr = jnp.einsum("abcde, e -> abcd", t_shrink[1:n], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, d -> abc", t_shrink[-1], boundary_T_tensor(p))
    t_arr = (t_ini,) + tuple(t_shr) + tuple(t_shrink[n:3*n-1]) +(t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_shrink_B)
    log_scale_total += log_scale_step

    #t_2
    for i in range(n):
        t_ini = jnp.einsum("abcd, d -> abc", t_2[i][0], boundary_T_tensor(p))
        t_end = jnp.einsum("abcd, d -> abc", t_2[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_2[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_B_col)
        log_scale_total += log_scale_step

    #Expand B (reverse order)
    t_ini = jnp.einsum("abcd, d -> abc", t_expand[0], boundary_T_tensor(p))
    t_epd = jnp.einsum("abcde, e -> abcd", t_expand[2*n:3*n-1], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, ce, d -> abe", t_expand[-1], inverse_boundary_T(p), boundary_T_tensor(p))[:, :, 0]
    t_arr = (t_ini,) + tuple(t_expand[1:2*n]) + tuple(t_epd)  + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_expand_B)
    log_scale_total += log_scale_step

    #t3
    for i in range(2*n-1):
        t_ini = jnp.einsum("abcd, de -> abce", t_3[i][0], inverse_boundary_T(p))[:, :, :, 0]
        t_end = jnp.einsum("abcd, d -> abc", t_3[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_3[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step

    revision_vec_end = n_tensor_product_shape_2(3*n, p)
    Pr = jnp.sum(tensor*revision_vec_end)
    log_Pr = jnp.log(Pr) + log_scale_total
    return log_Pr



batch_log_Pr_bulk = vmap(vmap(log_Pr_bulk_func, (None, None, 0, None, None, None)), (None, 0, 0, None, None, None))
batch_log_Pr_AB = vmap(vmap(log_Pr_AB_func, (None, None, 0, None, None, None, None, None, None, None)), (None, 0, 0, None, None, None, None, None, None, None))
batch_log_Pr_B = vmap(vmap(log_Pr_B_func, (None, None, 0, None,  None, None, None, None, None, None)), (None, 0, 0, None, None, None, None, None, None, None))
batch_log_Pr_AB_P0 = vmap(vmap(log_Pr_AB_func_P0, (None, None, 0, None,  None, None, None, None, None, None)), (None, 0, 0, None, None, None, None, None, None, None))
