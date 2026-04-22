from util import *
import string
import jax
from functools import partial

def einsum_strs_initial(n):
    """Tuple of n‑3 einsum subscripts to contract the top row (left→right)."""
    lbl = string.ascii_letters
    subs = []
    term = f"{lbl[n]}{lbl[0]}"
    for i in range(1, n - 1):
        term2 = f"{lbl[n]}{lbl[n + 1]}{lbl[i]}"
        out = f"{lbl[:i + 1]}{lbl[n + 1]}"
        subs.append(f"{term},{term2}->{out}")
        term = f"{lbl[:i + 1]}{lbl[n]}"
    # final boundary merge
    term2 = f"{lbl[n]}{lbl[n - 1]}"
    out = f"{lbl[:n]}"
    subs.append(f"{term},{term2}->{out}")
    return tuple(subs)

def process_initial(t_arr, einsubs, bound_T, inv_bound_T, conduct_y):
    # 1) build a single sequence of all the tensors we want to fold in:
    #    (first the n-3 middles, then the final boundary tensor)
    if conduct_y:
        t = jnp.sum(t_arr[0,0], axis = 0)
        t_end = jnp.sum(t_arr[-1], axis = (1, 2))
    else:
        t = jnp.sum(jnp.einsum("abcd, ae -> ebcd", t_arr[0], inv_bound_T)[0], axis = 0)
        t_end = jnp.sum(jnp.einsum("abcd,c->abd", t_arr[-1], bound_T), axis = 1)
    t_mid_list = jnp.sum(t_arr[1:-1], axis = 2)
    seq = tuple(t_mid_list) + (t_end,)
    # 2) run a single for‑loop, zipping subscripts ↔ tensors
    log_scale = 0
    for s, m in zip(einsubs, seq):
        t = jnp.einsum(s, t, m)
        t, log_scale_step = rescale_tensor(t)
        log_scale += log_scale_step
        #jax.debug.print("log_scale_step:{}", log_scale_step)
    return t, log_scale

# ——————————————————————————————————————————
# 2) single‑column (“bulk”) contractions for BC
# ——————————————————————————————————————————

def einsum_strs_column(n):
    """Tuple of n‑2 einsum subscripts to merge a column into a running tensor."""
    lbl = string.ascii_letters
    subs = []
    # first merge (left boundary)
    term1 = lbl[:n]
    term2 = f"{lbl[0]}{lbl[n + 1]}{lbl[n]}"
    out = f"{lbl[n]}{lbl[n + 1]}{lbl[1:n]}"
    subs.append(f"{term1},{term2}->{out}")
    term1 = f"{lbl[0]}{lbl[n]}{lbl[1:n]}"
    # middle plaquettes
    for j in range(1, n - 1):
        term2 = f"{lbl[n]}{lbl[j]}{lbl[n + 2]}{lbl[n + 1]}"
        out = f"{lbl[:j]}{lbl[n + 1]}{lbl[n + 2]}{lbl[j + 1:n]}"
        subs.append(f"{term1},{term2}->{out}")
        term1 = f"{lbl[:j + 1]}{lbl[n]}{lbl[j + 1:n]}"
    # final boundary merge
    term2 = f"{lbl[n]}{lbl[n - 1]}{lbl[n + 1]}"
    out = f"{lbl[:n - 1]}{lbl[n + 1]}"
    subs.append(f"{term1},{term2}->{out}")
    return tuple(subs)

def n_tensor_product_shape_2(n, p):
    vec = jnp.sqrt(jnp.array([1 - p, p]))
    vec = jnp.kron(vec, vec)
    result = vec
    for _ in range(n - 1):
        result = jnp.tensordot(result, vec, axes=0)
    return result

def n_tensor_product_shape_test2(n, p):
    vec = jnp.sqrt(jnp.array([1 - p, p]))
    result = vec
    for _ in range(n - 1):
        result = jnp.tensordot(result, vec, axes=0)
    return result

@partial(jax.jit, static_argnums=(2,))
def process_col(tensor, t_arr, einsum_strs):
    """
    Take an existing 'tensor' and fold in one column of BC‑tensors,
    using the precomputed subscripts.
    """
    log_scale = 0.0
    for sub, tpl in zip(einsum_strs, t_arr):
        #log_scale += jnp.log(jnp.max(tpl))
        #tpl /= jnp.max(tpl)
        #jax.debug.print("tensor_init:{}", tensor)
        #jax.debug.print("tpl:{}", tpl)
        tensor = jnp.einsum(sub, tensor, tpl)
        #jax.debug.print("tensor_after:{}", tensor)
        tensor, log_scale_step = rescale_tensor(tensor)
        log_scale += log_scale_step
        #jax.debug.print("tensor_max:{}", tensor.max())
        #jax.debug.print("log_scale_step:{}", log_scale_step)
    return tensor, log_scale


@partial(jax.jit, static_argnums=(1, 2, -1))
def log_prob_bulk(tensor_arr, str_ini, str_col, bound_T, inv_bound_T,conduct_y):
    tensor, log_scale = process_initial(tensor_arr[0], str_ini, bound_T, inv_bound_T, conduct_y)
    ## ---------- body for lax.scan -------------------------------
    def _scan_step(carry, row):
        tensor, ls = carry

        # build t_ini / t_end for THIS row
        if conduct_y:                               # compile‑time constant
            t_ini = row[0, 0]
            t_end = jnp.sum(row[-1], axis=2)
        else:
            t_ini = jnp.einsum("abcd,ae->ebcd", row[0], inv_bound_T)[0]
            t_end = jnp.einsum("abcd,c->abd",    row[-1], bound_T)

        t_arr = (t_ini, *tuple(row[1:-1]), t_end)

        tensor, step_ls = process_col(tensor, t_arr, str_col)
        return (tensor, ls + step_ls), None

    (tensor, log_scale), _ = lax.scan(_scan_step,(tensor, log_scale), tensor_arr[1:]) # *only* the array, nothing else

    Pr = jnp.sum(tensor)
    #jax.debug.print("PR:{}", Pr)
    return jnp.log(Pr) + log_scale, Pr

batch_log_prob_bulk = vmap(log_prob_bulk, (0, None, None, None, None, None))




'''
def process_initial_test1(p, t_arr, einsubs):
    # 1) build a single sequence of all the tensors we want to fold in:
    #    (first the n-3 middles, then the final boundary tensor)
    t = jnp.einsum("abc, a->bc", jnp.einsum("abcd, ae -> ebcd", t_arr[0], jnp.kron(inverse_boundary_T(p), inverse_boundary_T(p)))[0], jnp.kron(boundary_T_tensor(p), boundary_T_tensor(p)))
    t_end = jnp.einsum("abc,b->ac", jnp.einsum("abcd,c->abd", t_arr[-1], jnp.kron(boundary_T_tensor(p), boundary_T_tensor(p))), jnp.kron(boundary_T_tensor(p), boundary_T_tensor(p)))
    t_mid_list = jnp.sum( t_arr[1:-1], axis = 2)
    seq = tuple(t_mid_list) + (t_end,)
    print(t.shape, t_mid_list.shape, t_end.shape)
    # 2) run a single for‑loop, zipping subscripts ↔ tensors
    log_scale = 0
    for s, m in zip(einsubs, seq):
        t = jnp.einsum(s, t, m)
        t, log_scale_step = rescale_tensor(t)
        log_scale += log_scale_step
    return t, log_scale

def log_prob_bulk_test1(tensor_arr, p, str_ini, str_col):
    tensor, log_scale = process_initial_test1(p, tensor_arr[0], str_ini)
    print(tensor_arr.shape)
    for i in range(1, tensor_arr.shape[0]):
        t_ini = jnp.einsum(
            "abcd, ae -> ebcd",
            tensor_arr[i][0],
            jnp.kron(inverse_boundary_T(p), inverse_boundary_T(p))
        )[0]
        t_end = jnp.einsum(
            "abcd, c -> abd",
            tensor_arr[i][-1],
            jnp.kron(boundary_T_tensor(p), boundary_T_tensor(p))
        )
        t_arr = (t_ini, *tensor_arr[i][1:-1], t_end)
        tensor, step_scale = process_col(tensor, t_arr, str_col)
        log_scale += step_scale
    rescale_tensor = n_tensor_product_shape_2(tensor_arr.shape[1], p)
    Pr = jnp.sum(tensor*rescale_tensor)
    return jnp.log(Pr) + log_scale

def process_initial_test2(p, t_arr, einsubs):
    # 1) build a single sequence of all the tensors we want to fold in:
    #    (first the n-3 middles, then the final boundary tensor)
    t = jnp.einsum("abc, a->bc", jnp.einsum("abcd, ae -> ebcd", t_arr[0], inverse_boundary_T(p))[0], boundary_T_tensor(p))
    t_end = jnp.einsum("abc,b->ac", jnp.einsum("abcd,c->abd", t_arr[-1],  boundary_T_tensor(p)), boundary_T_tensor(p))
    t_mid_list = jnp.sum( t_arr[1:-1], axis = 2)
    seq = tuple(t_mid_list) + (t_end,)
    print(t.shape, t_mid_list.shape, t_end.shape)
    # 2) run a single for‑loop, zipping subscripts ↔ tensors
    log_scale = 0
    for s, m in zip(einsubs, seq):
        t = jnp.einsum(s, t, m)
        t, log_scale_step = rescale_tensor(t)
        log_scale += log_scale_step
    return t, log_scale

def log_prob_bulk_test2(tensor_arr, p, str_ini, str_col):
    tensor, log_scale = process_initial_test2(p, tensor_arr[0], str_ini)
    print(tensor_arr.shape)
    for i in range(1, tensor_arr.shape[0]):
        t_ini = jnp.einsum(
            "abcd, ae -> ebcd",
            tensor_arr[i][0],
            inverse_boundary_T(p)
        )[0]
        t_end = jnp.einsum(
            "abcd, c -> abd",
            tensor_arr[i][-1],
            boundary_T_tensor(p)
        )
        t_arr = (t_ini, *tensor_arr[i][1:-1], t_end)
        tensor, step_scale = process_col(tensor, t_arr, str_col)
        log_scale += step_scale
    rescale_tensor = n_tensor_product_shape_test2(tensor_arr.shape[1], p)
    Pr = jnp.sum(tensor*rescale_tensor)
    return jnp.log(Pr) + log_scale

batch_log_prob_bulk_test1 = vmap(log_prob_bulk_test1, in_axes=(0, None, None, None))
batch_log_prob_bulk_test2 = vmap(log_prob_bulk_test2, (0, None, None, None))
'''