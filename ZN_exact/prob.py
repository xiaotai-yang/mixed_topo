
from tensor_contraction import *
from coord_index import *
from util import *
from jax import lax

def _bulk_step(p, str_col):
    def step(carry, row):
        tensor, log_s = carry
        # row[0] is the first slice, row[-1] the last
        A_in, A_out = T_tensor(p)
        t_ini = jnp.einsum("abcd, ea->ebcd", row[0], jnp.linalg.inv(A_in))[0]
        t_end = jnp.sum(jnp.einsum("abcd, ce->abed", row[-1], A_in), axis = -2)
        t_arr = (t_ini, *row[1:-1], t_end)
        new_tensor, step_scale = process_col(tensor, t_arr, str_col)
        return (new_tensor, log_s + step_scale), None
    return step


@partial(jax.jit, static_argnums=(0, 3, 4, 5, 6, 7, 8, 9, 10))
def log_Pr_bulk_pre_func(n, p, config_init, str_ini, str_ini_rev, str_col, str_col_rev, use_BC, A, B, C):
    N = p.shape[0] + 1
    # 2) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        config_init = config_init[n*A:(A+2*B+C)*n, :(B+C)*n]
        x = B*n-1
    else:
        x = (A+B) * n-1

    # 3) build our two‐state template and index it

    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]  # shape (x, N, N, N, N)

    # 4) do the “ABC” contraction loop
    step_fn = _bulk_step(p, str_col)
    tensor, log_scale = process_initial(p, tensor_arr[0], str_ini)
    (tensor, log_scale), _ = lax.scan(step_fn, (tensor, log_scale), tensor_arr[1:x])

    step_fn_rev = _bulk_step(p, str_col_rev)
    tensor_end, log_scale_end = process_initial_rev(p, tensor_arr[-1], str_ini_rev)
    (tensor_end, log_scale_end), _ = lax.scan(step_fn_rev, (tensor_end, log_scale_end), tensor_arr[-2:-x-1:-1])
    return tensor, log_scale, tensor_end, log_scale_end


@partial(jax.jit, static_argnums=(0, 3, 4, -1, -2, -3))
def log_Pr_bulk_func(n, p, config_init, str_col, use_BC, tensor, log_scale, tensor_end, log_scale_end, A, B, C):
    N = p.shape[0] + 1
    # 1) if BC‐mode, slice down to (3n × 2n) and reset loop dims
    if use_BC:
        config_init = config_init[n*A:(A+2*B+C)*n, :(B+C)*n]
        init_x = B * n - 1
    else:
        init_x = (A + B) * n-1

    # 2) build our two‐state template and index it
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    tensor_arr = templates[config_init]  # shape (x, N, N, N, N)

    step_fn = _bulk_step(p, str_col)
    (tensor, log_scale), _ = lax.scan(step_fn, (tensor, log_scale), tensor_arr[init_x:-init_x])

    Pr  = jnp.sum(tensor * tensor_end)
    log_scale += log_scale_end
    return jnp.log(Pr) + log_scale


@partial(jax.jit, static_argnums=(0, 3, 4, 5, 6, 7, -1, -2, -3))
def log_Pr_AB_func(n, p, plaq_active, str_shrink, str_AB_col_ini, str_AB_col, str_AB_col_end, str_expand,  tensor, log_scale_total, tensor_end, log_scale_end, A, B, C):
    # Note that the matrix multiplaction here is opposite because we are doing some compensation to
    # include the term that is left out by the square root
    N = p.shape[0] + 1
    A_in, A_out = T_tensor(p)

    num_plaq_main = (A + B + C)*(2*A + 2*B + C)**n**2 - (C * n + 2) * (C * n + 1) + 2
    num_middle = C * n - 2
    num_corner = 4

    main_templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)
    mid_first_top = jnp.stack([inner_edge_first_top_tensor(m, p) for m in range(N)], axis=0)
    mid_top = jnp.stack([inner_edge_top_tensor(m, p) for m in range(N)], axis=0)
    mid_right = jnp.stack([inner_edge_right_tensor(m, p) for m in range(N)], axis=0)
    mid_bottom = jnp.stack([inner_edge_bottom_tensor(m, p) for m in range(N)], axis=0)
    mid_last_bottom = jnp.stack([inner_edge_last_bottom_tensor(m, p) for m in range(N)], axis=0)
    corner_1 = jnp.stack([inner_edge_corner_t1(m, p) for m in range(N)], axis=0)
    corner_2 = jnp.stack([inner_edge_corner_t2(m, p) for m in range(N)], axis=0)

    # The loop part
    loop = (jnp.sum(plaq_active[(A+B)*n-1:(A+B+C)*n+1, :C*n+1]) - plaq_active[(A+B)*n-1, n] - plaq_active[(A+B+C)*n, n]) % N
    plaq_active = plaq_active.at[(A+B)*n-1:(A+B+C)*n+1, :n].set(0)
    plaq_active = plaq_active.at[(A+B)*n:(A+B+C)*n, n].set(0)
    plaq_active = plaq_active.at[(A+B)*n-1, 0].set(loop)
    plaq_index = jnp.arange(num_plaq_main + 3 * num_middle + 2 + num_corner)
    # BEGIN HERE !!!!!!!!!!
    plaq_coord = batch_index_to_coord_AB(n, plaq_index, num_plaq_main, num_middle)

    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]
    tensor_arr = main_templates[config_init[:num_plaq_main]]
    t_mid_first_top = mid_first_top[config_init[num_plaq_main]]
    t_mid_top = mid_top[config_init[num_plaq_main +1 :num_plaq_main + 1 + num_middle]]
    t_mid_right = mid_right[config_init[num_plaq_main + 1 + num_middle : num_plaq_main + 1 + 2 * num_middle]]
    t_mid_bottom = mid_bottom[config_init[num_plaq_main + 1 + 2 * num_middle: num_plaq_main + 1 + 3 * num_middle]]
    t_mid_last_bottom = mid_last_bottom[config_init[num_plaq_main + 1 + 3 * num_middle]]
    t_corner1 = corner_1[config_init[num_plaq_main + 2 + 3 * num_middle: num_plaq_main + 4 + 3 * num_middle]]
    t_corner2 = corner_2[config_init[num_plaq_main + 4 + 3 * num_middle:]]

    t_col1 = tensor_arr[(2*n-1)*(3*n):(2*n-1)*(3*n)+2*n]
    t_2 = tensor_arr[(2*n-1)*(3*n)+2*n:(2*n-1)*(3*n)+2*n+n*(2*n-1)].reshape((n, 2*n-1, N, N, N, N))
    t_col2 = jnp.flip(tensor_arr[(2*n-1)*(3*n)+2*n+n*(2*n-1):(2*n-1)*(3*n)+2*n+n*(2*n-1)+2*n], axis = 0)


    # shrinking column
    t_end = jnp.sum(jnp.einsum("abcd, ce -> abed", t_col1[-1], A_in), axis = -2)
    t_arr = (t_mid_first_top,)+ tuple(t_mid_top) + (t_corner1[0],) + tuple(t_col1[:-1]) + (t_end, )
    tensor, log_scale_step = process_col(tensor, t_arr, str_shrink)
    log_scale_total += log_scale_step

    #jax.debug.print("log_scale_shrink:{}", log_scale_total)
    #first column in AB
    t_end = jnp.sum(jnp.einsum("abcd, ce -> abed", t_2[0][-1], A_in), axis = -2)
    t_arr = (t_corner1[1], ) + tuple(t_2[0][:-1]) + (t_end, )
    tensor, log_scale_step = process_col(tensor, t_arr, str_AB_col_ini)
    log_scale_total += log_scale_step

    #jax.debug.print("log_scale_first_AB:{}", log_scale_total)
    # n - 2 column in AB
    for i in range(1, n-1):
        t_end = jnp.sum(jnp.einsum("abcd, ce -> abed", t_2[i][-1], A_in), axis=-2)
        t_arr = (t_mid_right[i-1], ) + tuple(t_2[i][:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_AB_col)
        log_scale_total += log_scale_step
    #jax.debug.print("log_scale_AB:{}", log_scale_total)
    # last column in AB
    t_end = jnp.sum(jnp.einsum("abcd, ce -> abed", t_2[-1][-1], A_in), axis = -2)
    t_arr = (t_corner2[0], ) + tuple(t_2[-1][:-1]) + (t_end, )
    tensor, log_scale_step = process_col(tensor, t_arr, str_AB_col_end)
    log_scale_total += log_scale_step
    #jax.debug.print("log_scale_last_AB:{}", log_scale_total)
    # expanding column (reversing order)
    t_ini =  jnp.sum(jnp.einsum("abcd, ce -> abed", t_col2[0], A_in), axis = -2)
    t_arr = (t_ini, ) + tuple(t_col2[1:]) + (t_corner2[1], ) + tuple(t_mid_bottom) + (t_mid_last_bottom,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_expand)
    log_scale_total += log_scale_step
    #jax.debug.print("log_scale_expand:{}", log_scale_total)
    Pr = jnp.sum(tensor * tensor_end)
    log_Pr = jnp.log(Pr) + log_scale_total + log_scale_end
    return log_Pr


@partial(jax.jit, static_argnums=(0, 3, 4, 5))
def log_Pr_B_func(n, p, plaq_active, str_B_col_ini, str_B_col,  str_B_col_end, tensor, log_scale_total, tensor_end, log_scale_end, A, B, C):
    N = p.shape[0] + 1
    A_in, A_out = T_tensor(p)
    num_plaq = 2 * (2 * n) * (n - 1) + (n + 2) * (n - 1) + 2
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)

    plaq_active = plaq_active[n:4*n, :2*n]
    plaq_index = jnp.arange(num_plaq)
    plaq_coord = batch_index_to_coord_B(plaq_index, n)
    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]
    tensor_arr = templates[config_init]

    t_B_ini = tensor_arr[(n-2)*(2*n)+(2*n):(n-2)*(2*n)+(2*n)+n].reshape((n, N, N, N, N))
    t_2 = tensor_arr[(n-2)*(2*n)+(2*n)+n:(n-2)*(2*n)+(2*n)+n+n*(n-1)].reshape((n, n-1, N, N, N, N))
    t_B_end = jnp.flip(tensor_arr[(n-2)*(2*n)+(2*n)+n+n*(n-1):(n-2)*(2*n)+(2*n)+n+n*(n-1)+n].reshape((n, N, N, N, N)), axis = 0)

    for i in range(n):
        tensor = jnp.sum(jnp.einsum('i..., ik->k...',tensor, A_in), axis = 0)
        tensor_end = jnp.sum(jnp.einsum('ij, j...->i...', A_out, tensor_end), axis = 0)

    # t_B_ini
    t_ini = jnp.sum(jnp.einsum("abcd, ea, fd -> ebcf", t_B_ini[0], A_out, A_out), axis = (0, -1))
    t_end = jnp.sum(jnp.einsum("abcd, ce -> abed", t_B_ini[-1], A_in), axis = -2)
    t_arr = (t_ini,) + tuple(t_B_ini[1:n-1]) + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_B_col_ini)
    log_scale_total += log_scale_step

    #t_2
    for i in range(n):
        t_ini = jnp.sum(jnp.einsum("abcd, ea -> ebcd", t_2[i][0], A_out), axis = 0)
        t_end = jnp.sum(jnp.einsum("abcd, ce -> abed", t_2[i][-1], A_in), axis = -2)
        t_arr = (t_ini, ) + tuple(t_2[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_B_col)
        log_scale_total += log_scale_step

    #t_2_end (reverse order)
    t_ini = jnp.sum(jnp.einsum("abcd, ce -> abed", t_B_end[0], A_in), axis = -2)
    t_end = jnp.sum(jnp.einsum("abcd, ea, bf -> efcd", t_B_end[-1], A_out, A_in), axis = (0, 1))
    t_arr = (t_ini, ) + tuple(t_B_end[1:n-1]) + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_B_col_end)
    log_scale_total += log_scale_step

    Pr = jnp.sum(tensor * tensor_end)
    log_Pr = jnp.log(Pr) + log_scale_total + log_scale_end

    return log_Pr

@partial(jax.jit, static_argnums=(0, 3, 4, 5))
def log_Pr_AB_func_P0(n, p, plaq_active, str_B_col_ini, str_B_col,  str_B_col_end, tensor, log_scale_total, tensor_end, log_scale_end, A, B, C):
    N = p.shape[0] + 1
    A_in, A_out = T_tensor(p)
    y = 3*n ; x_left = 2*n - 2
    num_plaq = 2 * y * (x_left + 1) + (n + 2) * (2 * n - 1) + 2
    templates = jnp.stack([full_tensor(m, p) for m in range(N)], axis=0)

    plaq_index = jnp.arange(num_plaq)
    plaq_coord = batch_index_to_coord_AB_P0(plaq_index, n)
    config_init = plaq_active[plaq_coord[0], plaq_coord[1]]
    tensor_arr = templates[config_init]

    t_B_ini = tensor_arr[x_left*y + y : x_left*y + y + 2*n].reshape((2*n, N, N, N, N))
    t_2 = tensor_arr[x_left*y + y + 2*n : x_left * y + y + 2*n + n*(2*n-1)].reshape((n, 2*n-1, N, N, N, N))
    t_B_end = jnp.flip(tensor_arr[x_left*y+y+2*n+n*(2*n-1) : x_left*y+y+2*n+n*(2*n-1)+2*n].reshape((2*n, N, N, N, N)), axis = 0)


    for i in range(n):
        tensor = jnp.sum(jnp.einsum('i..., ik->k...', tensor, A_in), axis = 0)
        tensor_end = jnp.sum(jnp.einsum('ij, j...->i...', A_out, tensor_end), axis = 0)

    # t_B_ini
    t_ini = jnp.sum(jnp.einsum("abcd, ea, fd -> ebcf", t_B_ini[0], A_out, A_out), axis=(0, -1))
    t_end = jnp.sum(jnp.einsum("abcd, ce -> abed", t_B_ini[-1], A_in), axis=-2)
    t_arr = (t_ini,) + tuple(t_B_ini[1:2*n-1]) + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_B_col_ini)
    log_scale_total += log_scale_step

    #t_2
    for i in range(n):
        t_ini = jnp.sum(jnp.einsum("abcd, ea -> ebcd", t_2[i][0], A_out), axis=0)
        t_end = jnp.sum(jnp.einsum("abcd, ce -> abed", t_2[i][-1], A_in), axis=-2)
        t_arr = (t_ini, ) + tuple(t_2[i][1:-1]) + (t_end, )
        tensor, log_scale_step = process_col(tensor, t_arr, str_B_col)
        log_scale_total += log_scale_step

    #t_2_end (reverse order)
    t_ini = jnp.sum(jnp.einsum("abcd, ce -> abed", t_B_end[0], A_in), axis=-2)
    t_end = jnp.sum(jnp.einsum("abcd, ea, bf -> efcd", t_B_end[-1], A_out, A_in), axis=(0, 1))
    t_arr = (t_ini, ) + tuple(t_B_end[1:2*n-1]) + (t_end,)
    tensor, log_scale_step = process_col(tensor, t_arr, str_B_col_end)
    log_scale_total += log_scale_step

    Pr = jnp.sum(tensor * tensor_end)
    log_Pr = jnp.log(Pr) + log_scale_total + log_scale_end
    return log_Pr

batch_log_Pr_bulk_pre = vmap(vmap(log_Pr_bulk_pre_func, (None, None, 0, None, None, None, None, None, None, None, None)), (None, 0, 0, None, None, None, None, None, None, None, None))
batch_log_Pr_bulk = vmap(vmap(log_Pr_bulk_func, (None, None, 0, None, None, 0, 0, 0, 0, None, None, None)), (None, 0, 0, None, None, 0, 0, 0, 0, None, None, None))
batch_log_Pr_AB = vmap(vmap(log_Pr_AB_func, (None, None, 0, None, None, None, None, None, 0, 0, 0, 0, None, None, None)), (None, 0, 0,  None, None, None, None, None, 0, 0, 0, 0, None, None, None))
batch_log_Pr_B = vmap(vmap(log_Pr_B_func, (None, None, 0, None,  None, None, 0, 0, 0, 0, None, None, None)), (None, 0, 0, None, None, None, 0, 0, 0, 0, None, None, None))
batch_log_Pr_AB_P0 = vmap(vmap(log_Pr_AB_func_P0, (None, None, 0, None,  None, None, 0, 0, 0, 0, None, None, None)), (None, 0, 0, None, None, None, 0, 0, 0, 0, None, None, None))
