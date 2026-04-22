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

    num_plaq_main = 15*n**2 - 5*n - n*(n+2) + 2 + (2*n - 1)*2
    num_middle = 3 * (n - 1) - 1
    num_corner = 4

    T0 = full_tensor(0, p); T1 = full_tensor(1, p)
    main_templates = jnp.stack([T0, T1], axis=0)  # shape (2, 2,2,2,2)
    IE0 = inner_edge_tensor(0, p); IE1 = inner_edge_tensor(1, p)
    mid_templates = jnp.stack([IE0, IE1], axis=0)
    C0 = inner_edge_corner_tensor(0, p); C1 = inner_edge_corner_tensor(1, p)
    corner_templates = jnp.stack([C0, C1], axis=0)

    loop = (jnp.sum(plaq_active[2*n-1:3*n+1, :n+1]) - plaq_active[2*n-1, n] - plaq_active[3*n, n]) % 2
    plaq_active = plaq_active.at[2*n-1:3*n+1, :n].set(0)
    plaq_active = plaq_active.at[2*n:3*n, n].set(0)
    plaq_active = plaq_active.at[2*n-1, 0].set(loop)

    #jax.debug.print("plaq_active:{}", plaq_active)

    plaq_index = jnp.arange(num_plaq_main + num_middle + num_corner)
    plaq_coord = batch_index_to_coord_AB(n, plaq_index, num_plaq_main, num_middle)
    #jax.debug.print("plaq_coord:{}", plaq_coord)

    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]
    #jax.debug.print("config_init:{}", config_init)
    tensor_arr = main_templates[config_init[:num_plaq_main]]
    t_middle = mid_templates[config_init[num_plaq_main:num_plaq_main+num_middle]]
    t_corner = corner_templates[config_init[num_plaq_main+num_middle:]]

    t_1 = tensor_arr[:(2*n-1)*(3*n)].reshape((2*n-1, 3*n, 2, 2, 2, 2))
    t_col1 = tensor_arr[(2*n-1)*(3*n):(2*n-1)*(3*n)+2*n]
    t_2 = tensor_arr[(2*n-1)*(3*n)+2*n:(2*n-1)*(3*n)+2*n+n*(2*n-1)].reshape((n, 2*n-1, 2, 2, 2, 2))
    t_col2 = jnp.flip(tensor_arr[(2*n-1)*(3*n)+2*n+n*(2*n-1):(2*n-1)*(3*n)+2*n+n*(2*n-1)+2*n], axis = 0)
    t_3 = tensor_arr[(2*n-1)*(3*n)+2*n+n*(2*n-1)+2*n:].reshape((2*n-1, 3*n, 2, 2, 2, 2))
    #Initial column
    tensor, log_scale_total = process_initial(p, t_1[0] ,str_ini)

    # 2n-2 column contraction
    for i in range(1, 2*n - 1):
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

    #first column in AB
    t_end = jnp.einsum("abcd, d -> abc", t_2[0][-1], boundary_T_tensor(p))
    t_arr = (t_corner[1], ) + tuple(t_2[0][:-1]) + (t_end, )
    tensor, log_scale_step = process_col(tensor, t_arr, str_AB_col_ini)
    log_scale_total += log_scale_step

    # n column on AB only
    for i in range(1, n-1):
        t_end = jnp.einsum("abcd, d -> abc", t_2[i][-1], boundary_T_tensor(p))
        t_arr = (t_middle[n-2+i], ) + tuple(t_2[i][:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_AB_col)
        log_scale_total += log_scale_step

    t_end = jnp.einsum("abcd, d -> abc", t_2[-1][-1], boundary_T_tensor(p))
    t_arr = (t_corner[2], ) + tuple(t_2[-1][:-1]) + (t_end, )
    tensor, log_scale_step = process_col(tensor, t_arr, str_AB_col_end)
    log_scale_total += log_scale_step


    # expanding column (reversing order)
    t_ini = jnp.einsum("abcd, d -> abc", t_col2[0], boundary_T_tensor(p))
    t_arr = (t_ini, ) + tuple(t_col2[1:]) + (t_corner[3], ) + tuple(t_middle[2*n-3:])
    tensor, log_scale_step = process_col(tensor, t_arr, str_expand)
    log_scale_total += log_scale_step

    # Final 2n-1 column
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


@partial(jax.jit, static_argnums=(0, 3, 4, 5, 6, 7, 8, 9))
def log_Pr_B_func(n, p, plaq_active, str_ini, str_col, str_shrink_B, str_B_col_ini, str_B_col,  str_B_col_end, str_expand_B):
    num_plaq = 2 * (2 * n) * (n - 1) + (n + 2) * (n - 1) + 2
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

    t_1 = tensor_arr[:(n-2)*(2*n)].reshape((n-2, 2*n, 2, 2, 2, 2))
    t_shrink = tensor_arr[(n-2)*(2*n):(n-2)*(2*n)+2*n].reshape((2*n, 2, 2, 2, 2))
    t_B_ini = tensor_arr[(n-2)*(2*n)+(2*n):(n-2)*(2*n)+(2*n)+n].reshape((n, 2, 2, 2, 2))
    t_2 = tensor_arr[(n-2)*(2*n)+(2*n)+n:(n-2)*(2*n)+(2*n)+n+n*(n-1)].reshape((n, n-1, 2, 2, 2, 2))
    t_B_end = jnp.flip(tensor_arr[(n-2)*(2*n)+(2*n)+n+n*(n-1):(n-2)*(2*n)+(2*n)+n+n*(n-1)+n].reshape((n, 2, 2, 2, 2)), axis = 0)
    t_expand = jnp.flip(tensor_arr[(n-2)*(2*n)+(2*n)+n+n*(n-1)+n:(n-2)*(2*n)+(2*n)+n+n*(n-1)+n+(2*n)].reshape((2*n, 2, 2, 2, 2)), axis = 0)
    t_3 = tensor_arr[(n-2)*(2*n)+(2*n)+n+n*(n-1)+n+(2*n):].reshape((n-2, 2*n, 2, 2, 2, 2))

    tensor, log_scale_total = process_initial(p, t_1[0] ,str_ini)
    #jax.debug.print("scale_B:{}", (jnp.log(jnp.sum(tensor)) + log_scale_total) / jnp.log(2))

    for i in range(1, n-2):
        t_ini = jnp.einsum("abcd, de -> abce", t_1[i][0], inverse_boundary_T(p))[:, :, :, 0]
        t_end = jnp.einsum("abcd, d -> abc", t_1[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_1[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step
        #jax.debug.print("scale_B:{}", (jnp.log(jnp.sum(tensor)) + log_scale_total) / jnp.log(2))

    # shrink B
    t_ini = jnp.einsum("abcd, ce, d -> abe", t_shrink[0], inverse_boundary_T(p), boundary_T_tensor(p))[:, :, 0]
    t_shr = jnp.einsum("abcde, e -> abcd", t_shrink[1:n], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, d -> abc", t_shrink[-1], boundary_T_tensor(p))
    t_arr = (t_ini,) + tuple(t_shr) + tuple(t_shrink[n:2*n-1]) +(t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_shrink_B)
    log_scale_total += log_scale_step
    #jax.debug.print("scale_B:{}", (jnp.log(jnp.sum(tensor))+log_scale_total)/jnp.log(2))

    # t_B_ini
    t_ini = jnp.einsum("abcd, c, d -> ab", t_B_ini[0], boundary_T_tensor(p), boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, d -> abc", t_B_ini[-1], boundary_T_tensor(p))
    t_arr = (t_ini,) + tuple(t_B_ini[1:n-1]) + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_B_col_ini)
    log_scale_total += log_scale_step
    #jax.debug.print("scale_B:{}", (jnp.log(jnp.sum(tensor)) + log_scale_total)/jnp.log(2))
    #t_2
    for i in range(n):
        t_ini = jnp.einsum("abcd, d -> abc", t_2[i][0], boundary_T_tensor(p))
        t_end = jnp.einsum("abcd, d -> abc", t_2[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_2[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_B_col)
        log_scale_total += log_scale_step
        #jax.debug.print("scale_B:{}", (jnp.log(jnp.sum(tensor)) + log_scale_total)/jnp.log(2))

    #t_2_end (reverse order)
    t_ini = jnp.einsum("abcd, d -> abc", t_B_end[0], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, c, d -> ab", t_B_end[-1], boundary_T_tensor(p), boundary_T_tensor(p))
    t_arr = (t_ini, ) + tuple(t_B_end[1:n-1]) + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_B_col_end)
    log_scale_total += log_scale_step
    #jax.debug.print("scale_B:{}", (jnp.log(jnp.sum(tensor)) + log_scale_total) / jnp.log(2))

    #Expand B (reverse order)
    t_ini = jnp.einsum("abcd, d -> abc", t_expand[0], boundary_T_tensor(p))
    t_epd = jnp.einsum("abcde, e -> abcd", t_expand[n:2*n-1], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, ce, d -> abe", t_expand[-1], inverse_boundary_T(p), boundary_T_tensor(p))[:, :, 0]
    t_arr = (t_ini,) + tuple(t_expand[1:n]) + tuple(t_epd)  + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_expand_B)
    log_scale_total += log_scale_step
    #jax.debug.print("scale_B:{}", (jnp.log(jnp.sum(tensor)) + log_scale_total) / jnp.log(2))

    #t3
    for i in range(n-2):
        t_ini = jnp.einsum("abcd, de -> abce", t_3[i][0], inverse_boundary_T(p))[:, :, :, 0]
        t_end = jnp.einsum("abcd, d -> abc", t_3[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_3[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step
        #jax.debug.print("scale_B:{}", (jnp.log(jnp.sum(tensor)) + log_scale_total) / jnp.log(2))

    revision_vec_end = n_tensor_product_shape_2(2*n, p)
    Pr = jnp.sum(tensor*revision_vec_end)
    log_Pr = jnp.log(Pr) + log_scale_total
    return log_Pr

@partial(jax.jit, static_argnums=(0, 3, 4, 5, 6, 7, 8, 9))
def log_Pr_AB_func_P0(n, p, plaq_active, str_ini, str_col, str_shrink_B, str_B_col_ini, str_B_col,  str_B_col_end, str_expand_B):
    y = 3*n ; x_left = 2*n - 2
    num_plaq = 2 * y * (x_left + 1) + (n + 2) * (2 * n - 1) + 2
    # 2) build the two “templates” for m=0 or m=1
    T0 = full_tensor(0, p)  # shape (2,2,2,2)
    T1 = full_tensor(1, p)  # shape (2,2,2,2)
    # 3) stack them along a new “m” axis:
    templates = jnp.stack([T0, T1], axis=0)

    plaq_index = jnp.arange(num_plaq)
    plaq_coord = batch_index_to_coord_AB_P0(plaq_index, n)
    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]
    tensor_arr = templates[config_init]

    t_1 = tensor_arr[:x_left * y].reshape((x_left, y, 2, 2, 2, 2))
    t_shrink = tensor_arr[x_left*y : x_left*y + y].reshape((y, 2, 2, 2, 2))
    t_B_ini = tensor_arr[x_left*y + y : x_left*y + y + 2*n].reshape((2*n, 2, 2, 2, 2))
    t_2 = tensor_arr[x_left*y + y + 2*n : x_left * y + y + 2*n + n*(2*n-1)].reshape((n, 2*n-1, 2, 2, 2, 2))
    t_B_end = jnp.flip(tensor_arr[x_left*y+y+2*n+n*(2*n-1) : x_left*y+y+2*n+n*(2*n-1)+2*n].reshape((2*n, 2, 2, 2, 2)), axis = 0)
    t_expand = jnp.flip(tensor_arr[x_left*y+y+2*n+n*(2*n-1)+2*n : x_left*y+y+2*n+n*(2*n-1)+2*n+y].reshape((y, 2, 2, 2, 2)), axis = 0)
    t_3 = tensor_arr[x_left*y+y+2*n+n*(2*n-1)+2*n+y:].reshape((x_left, 3*n, 2, 2, 2, 2))

    tensor, log_scale_total = process_initial(p, t_1[0] ,str_ini)
    for i in range(1, x_left):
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

    # t_B_ini
    t_ini = jnp.einsum("abcd, c, d -> ab", t_B_ini[0], boundary_T_tensor(p), boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, d -> abc", t_B_ini[-1], boundary_T_tensor(p))
    t_arr = (t_ini,) + tuple(t_B_ini[1:2*n-1]) + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_B_col_ini)
    log_scale_total += log_scale_step

    #t_2
    for i in range(n):
        t_ini = jnp.einsum("abcd, d -> abc", t_2[i][0], boundary_T_tensor(p))
        t_end = jnp.einsum("abcd, d -> abc", t_2[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_2[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_B_col)
        log_scale_total += log_scale_step

    #t_2_end (reverse order)
    t_ini = jnp.einsum("abcd, d -> abc", t_B_end[0], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, c, d -> ab", t_B_end[-1], boundary_T_tensor(p), boundary_T_tensor(p))
    t_arr = (t_ini, ) + tuple(t_B_end[1:2*n-1]) + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_B_col_end)
    log_scale_total += log_scale_step

    #Expand B (reverse order)
    t_ini = jnp.einsum("abcd, d -> abc", t_expand[0], boundary_T_tensor(p))
    t_epd = jnp.einsum("abcde, e -> abcd", t_expand[2*n:3*n-1], boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, ce, d -> abe", t_expand[-1], inverse_boundary_T(p), boundary_T_tensor(p))[:, :, 0]
    t_arr = (t_ini,) + tuple(t_expand[1:2*n]) + tuple(t_epd)  + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_expand_B)
    log_scale_total += log_scale_step

    #t3
    for i in range(x_left):
        t_ini = jnp.einsum("abcd, de -> abce", t_3[i][0], inverse_boundary_T(p))[:, :, :, 0]
        t_end = jnp.einsum("abcd, d -> abc", t_3[i][-1], boundary_T_tensor(p))
        t_arr = (t_ini, ) + tuple(t_3[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_col)
        log_scale_total += log_scale_step

    revision_vec_end = n_tensor_product_shape_2(y, p)
    Pr = jnp.sum(tensor*revision_vec_end)
    log_Pr = jnp.log(Pr) + log_scale_total
    return log_Pr

batch_log_Pr_bulk = vmap(vmap(log_Pr_bulk_func, (None, None, 0, None, None, None)), (None, 0, 0, None, None, None))
batch_log_Pr_AB = vmap(vmap(log_Pr_AB_func, (None, None, 0, None, None, None, None, None, None, None)), (None, 0, 0, None, None, None, None, None, None, None))
batch_log_Pr_B = vmap(vmap(log_Pr_B_func, (None, None, 0, None,  None, None, None, None, None, None)), (None, 0, 0, None, None, None, None, None, None, None))
batch_log_Pr_AB_P0 = vmap(vmap(log_Pr_AB_func_P0, (None, None, 0, None,  None, None, None, None, None, None)), (None, 0, 0, None, None, None, None, None, None, None))

def void_tensor():

    T = jnp.zeros((2, 2, 2, 2)) + uniform(PRNGKey(5), (2, 2, 2, 2))*1e-9
    T = T.at[0, 0, 0, 0].set(1.0)
    return T

def void_bottom_left_AB():
    T = jnp.zeros((2, 2, 2, 2)) + uniform(PRNGKey(4), (2, 2, 2, 2))*1e-9
    T = T.at[0, :, :, 0].set(jnp.eye(2))
    return T

def void_bottom_right_AB():
    T = jnp.zeros((2, 2, 2, 2)) + uniform(PRNGKey(3), (2, 2, 2, 2))*1e-9
    T = T.at[0, 0, :, :].set(jnp.eye(2))
    return T

def void_zero_boundary(p):
    T = jnp.zeros((2, 2, 2, 2)) + uniform(PRNGKey(2), (2, 2, 2, 2))*1e-9
    T = T.at[:, 0, 0, 0].set(jnp.sqrt(jnp.array([1 - p, p])))
    return T

def void_top(p):
    idx = jnp.eye(2)
    T = jnp.zeros((2, 2, 2, 2)) + uniform(PRNGKey(6), (2, 2, 2, 2))*1e-9
    T = T.at[0, :, 0, :].set(idx*jnp.sqrt(1 - p))

    return T

def inner_B_left_top(p):
    T = jnp.zeros((2, 2, 2, 2))+ uniform(PRNGKey(13), (2, 2, 2, 2)) * 1e-9
    M = jnp.sqrt(jnp.array([[(1 - p) ** 2, (1 - p) * p], [p * (1 - p), p**2]]))
    T = T.at[:, : , 0, 0].set(M)
    return T

def inner_B_left(p):
    T = jnp.zeros((2, 2, 2, 2))+ uniform(PRNGKey(7), (2, 2, 2, 2))*1e-9
    T = T.at[0, :, 0, 0].set(jnp.sqrt(jnp.array([1 - p, p])))
    return T

def inner_B_left_bottom(p):
    T = jnp.zeros((2, 2, 2, 2))+ uniform(PRNGKey(13), (2, 2, 2, 2)) * 1e-9
    M = jnp.sqrt(jnp.array([[(1 - p) ** 2, (1 - p) * p], [p * (1 - p), p**2]]))
    T = T.at[0, : , :, 0].set(M)
    return T

def inner_B_bottom(p):
    T = jnp.zeros((2, 2, 2, 2)) + uniform(PRNGKey(9), (2, 2, 2, 2))*1e-9
    T = T.at[0, 0, :, 0].set(jnp.sqrt(jnp.array([1 - p, p])))
    return T

def inner_B_right_top(p):
    T = jnp.zeros((2, 2, 2, 2))+ uniform(PRNGKey(13), (2, 2, 2, 2)) * 1e-9
    M = jnp.sqrt(jnp.array([[(1 - p) ** 2, (1 - p) * p], [p * (1 - p), p**2]]))
    T = T.at[:, 0 , 0, :].set(M)
    return T

def inner_B_right(p):
    T = jnp.zeros((2, 2, 2, 2))+ uniform(PRNGKey(7), (2, 2, 2, 2))*1e-9
    T = T.at[0, 0, 0, :].set(jnp.sqrt(jnp.array([1 - p, p])))
    return T


def inner_B_right_bottom(p):
    T = jnp.zeros((2, 2, 2, 2))+ uniform(PRNGKey(13), (2, 2, 2, 2)) * 1e-9
    M = jnp.sqrt(jnp.array([[(1 - p) ** 2, (1 - p) * p], [p * (1 - p), p**2]]))
    T = T.at[0, 0 , :, :].set(M)
    return T

def boundary_T_tensor(p):
    return jnp.sqrt(jnp.array([1 - p, p]))

def inverse_boundary_T(p):
    return jnp.where(p == 0., jnp.array([[1., 0.], [0. ,1.]]), jnp.sqrt(jnp.array([[1/(1 - p), 0], [0., 1/p]])))

def T_tensor(p):
    """
    Constructs the two-leg tensor that represents the weight on each edge.

    T_{s1 s2} = delta(s1,s2) * (p**s1)*((1-p)**(1-s1))
    It is a 2x2 diagonal matrix.
    """
    return jnp.sqrt(jnp.array([[1 - p, 0], [0, p]]))

def Q_tensor(m):
    """
    Constructs the four-leg tensor for a plaquette that enforces the parity.

    Q^m_{s1 s2 s3 s4} = 1 if (s1 + s2 + s3 + s4) mod 2 equals m, else 0.
    The tensor has shape (2,2,2,2).

    m should be 0 or 1.
    """
    Q = jnp.zeros((2, 2, 2, 2))
    # Loop over all 16 combinations of {s1, s2, s3, s4}.
    for s1 in (0, 1):
        for s2 in (0, 1):
            for s3 in (0, 1):
                for s4 in (0, 1):
                    #print(s1, s2, s3, s4)
                    parity = (s1 + s2 + s3 + s4) % 2
                    # If parity matches the anyon measurement, set entry to 1.
                    value = lax.select(parity == m, 1., 0.)
                    Q = Q.at[s1, s2, s3, s4].set(value)
    return Q


def incomplete_Q_tensor(m):
    Q = jnp.zeros((2, 2, 2))
    # Loop over all 16 combinations of {s1, s2, s3, s4}.
    for s1 in (0, 1):
        for s2 in (0, 1):
            for s3 in (0, 1):
                parity = (s1 + s2 + s3) % 2
                # If parity matches the anyon measurement, set entry to 1.
                value = lax.select(parity == m, 1., 0.)
                Q = Q.at[s1, s2, s3].set(value)
    return Q

def full_tensor(m, p):
    tensor_list = []
    Q = Q_tensor(m)
    T = T_tensor(p)
    tensor_list.append(Q)
    for i in range(4):
        tensor_list.append(T)
    einsum_str = 'ijkl, ia, jb, kc, ld->abcd'

    return jnp.einsum(einsum_str, *tensor_list)

def incomplete_tensor(m, p):
    tensor_list = []
    Q = Q_tensor(m)
    T = T_tensor(p)
    bT = boundary_T_tensor(p)
    tensor_list.append(Q)
    for i in range(3):
        tensor_list.append(T)
    tensor_list.append(bT)
    einsum_str = 'ijkl, ia, jb, kc, l->abc'

    return jnp.einsum(einsum_str, *tensor_list)

def inner_edge_tensor_left(m, p):
    Q = incomplete_Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'ijk, ja->iak'
    tensor = jnp.einsum(einsum_str, Q, T)
    A = jnp.zeros((2, 2, 2, 2))
    A = A.at[:, :, :, 0].set(tensor)
    return A

def inner_edge_tensor_left_top(m, p):
    Q = incomplete_Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'ijk, ia->ajk'
    tensor = jnp.einsum(einsum_str, Q, T)
    A = jnp.zeros((2, 2, 2, 2))
    A = A.at[0, :, :, :].set(tensor*jnp.sqrt(1-p))
    return A

def inner_edge_tensor_bottom(m, p):
    Q = incomplete_Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'ijk, ja->iak'
    tensor = jnp.einsum(einsum_str, Q, T)
    A = jnp.zeros((2, 2, 2, 2))
    A = A.at[0, :, :, :].set(tensor)
    return A

def inner_edge_tensor_right(m, p):
    Q = incomplete_Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'ijk, ka->ija'
    tensor = jnp.einsum(einsum_str, Q, T)
    A = jnp.zeros((2, 2, 2, 2))
    A = A.at[:, 0, :, :].set(tensor)
    return A

def inner_edge_tensor_right_top(m, p):
    Q = incomplete_Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'ijk, ka->ija'
    tensor = jnp.einsum(einsum_str, Q, T)
    A = jnp.zeros((2, 2, 2, 2))
    A = A.at[0, :, :, :].set(tensor*jnp.sqrt(1-p))
    return A


def inner_edge_corner_tensor_left(m, p):
    Q = Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'hijk, ia, jb->habk'
    return jnp.einsum(einsum_str, Q, T, T)

def inner_edge_corner_tensor_right(m, p):
    Q = Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'hijk, ja, kb->hiab'
    return jnp.einsum(einsum_str, Q, T, T)


def tensor_set_B(n, p, config_init, use_BC):
    T0 = full_tensor(0, p)     # → shape (2,2,2,2)
    T1 = full_tensor(1, p)     # → shape (2,2,2,2)
    templates = jnp.stack([T0, T1], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)
    tensor_arr = tensor_arr.at[2*n-1, 0].set(inner_B_left_top(p))
    tensor_arr = tensor_arr.at[2*n-1, 1:n-1].set(jnp.tile(inner_B_left(p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n-1, n-1].set(inner_B_left_bottom(p))
    tensor_arr = tensor_arr.at[2*n:3*n, 0].set(jnp.tile(void_zero_boundary(p), (n, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n:3*n, 1:n].set(jnp.tile(void_tensor(), (n, n-1, 1, 1, 1, 1)))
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

def tensor_set_AB(n, p, config_init):
    T0 = full_tensor(0, p)     # → shape (2,2,2,2)
    T1 = full_tensor(1, p)     # → shape (2,2,2,2)
    templates = jnp.stack([T0, T1], axis=0)
    tensor_arr = templates[config_init]  # shape (x, 2,2,2,2)
    loop = (jnp.sum(config_init[2*n-1:3*n+1, :n+1]) - config_init[2*n-1, n] - config_init[3*n, n]) % 2
    tensor_arr = tensor_arr.at[2*n-1, 0].set(inner_edge_tensor_left_top(loop, p)) # left top
    tensor_arr = tensor_arr.at[2*n-1, 1:n-1].set(jnp.tile(inner_edge_tensor_left(0, p), (n-2 , 1, 1, 1, 1))) # left
    tensor_arr = tensor_arr.at[2*n-1, n-1].set(inner_edge_corner_tensor_left(0, p))
    tensor_arr = tensor_arr.at[2*n : 3*n, 0].set(jnp.tile(void_top(p), (n, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n : 3*n, 1:n].set(jnp.tile(void_tensor(), (n, n - 1 , 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n+1 : 3*n-1, n].set(jnp.tile(inner_edge_tensor_bottom(0, p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[2*n, n].set(inner_edge_corner_tensor_left(0, p))
    tensor_arr = tensor_arr.at[3*n-1, n].set(inner_edge_corner_tensor_right(0, p))
    tensor_arr = tensor_arr.at[2*n, n-1].set(void_bottom_left_AB())
    tensor_arr = tensor_arr.at[3*n-1, n-1].set(void_bottom_right_AB())
    tensor_arr = tensor_arr.at[3*n, 0].set(inner_edge_tensor_right_top(0, p))
    tensor_arr = tensor_arr.at[3*n, 1:n-1].set(jnp.tile(inner_edge_tensor_right(0, p), (n - 2, 1, 1, 1, 1)))
    tensor_arr = tensor_arr.at[3*n, n-1].set(inner_edge_corner_tensor_right(0, p))
    return tensor_arr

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

batch_tensor_set_bulk = vmap(vmap(tensor_set_bulk, (None, None, 0, None)), (None, 0, 0, None))
batch_tensor_set_AB_ = vmap(vmap(tensor_set_AB, (None, None, 0)), (None, 0, 0))
batch_tensor_set_B_ = vmap(vmap(tensor_set_B, (None, None, 0, None)), (None, 0, 0, None))

@partial(jax.jit, static_argnums=(0, 3, 4, 5))
def log_Pr_bulk_tensor(n, p, tensor_arr, str_ini, str_col, use_BC):
    # 1) build full config_init of shape (5n × 3n)


    # 2) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        x, y = 3*n, 2*n
    else:
        x, y = 5*n, 3*n
    # 4) do the “ABC” contraction loop
    tensor, log_scale = process_initial(p, tensor_arr[0], str_ini)
    '''
    if use_BC:
        jax.debug.print("scale_bulk:{}", (jnp.log(jnp.sum(tensor)) + log_scale) / jnp.log(2))
    '''
    for i in range(1, x):
        t_ini = jnp.einsum(
            "abcd, ae -> ebcd",
            tensor_arr[i][0],
            inverse_boundary_T(p)
        )[0, ...]
        t_end = jnp.einsum(
            "abcd, c -> abd",
            tensor_arr[i][-1],
            boundary_T_tensor(p)
        )
        t_arr = (t_ini, *tensor_arr[i][1:-1], t_end)
        tensor, step_scale = process_col(tensor, t_arr, str_col)
        log_scale += step_scale
        if use_BC:
            jax.debug.print("scale_bulk:{}", (jnp.log(jnp.sum(tensor))+log_scale)/jnp.log(2))

    # 5) final contraction & log‐prob
    rev = n_tensor_product_shape_2(y, p)
    Pr  = jnp.sum(tensor * rev)
    '''
    if use_BC:
        jax.debug.print("scale_bulk:{}", (jnp.log(Pr)+log_scale)/jnp.log(2))
    '''
    return jnp.log(Pr) + log_scale

batch_log_Pr_bulk_tensor = vmap(vmap(log_Pr_bulk_tensor, (None, None, 0, None, None, None)), (None, 0, 0, None, None, None))
