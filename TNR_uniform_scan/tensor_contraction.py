from util import *
import jax
from functools import partial

from tnr_shared.tensor_contraction_common import (
    einsum_strs_column,
    einsum_strs_initial,
    process_col,
)


def _contract_axes_with_vec(tensor, axes, vec):
    out = tensor
    for ax in sorted(axes, reverse=True):
        out = jnp.tensordot(vec, out, axes=((0,), (ax,)))
    return out


def _contract_all_legs_with_vec(tensor, vec):
    out = tensor
    for _ in range(tensor.ndim):
        out = jnp.tensordot(vec, out, axes=((0,), (0,)))
    return out


def process_initial(t_arr, einsubs, bound_T, use_bound):
    # 1) build a single sequence of all the tensors we want to fold in:
    #    (first the n-3 middles, then the final boundary tensor)
    if use_bound:
        t = _contract_axes_with_vec(t_arr[0], (0, 1), bound_T)
        t_end = _contract_axes_with_vec(t_arr[-1], (1, 2), bound_T)
        t_mid_list = tuple(_contract_axes_with_vec(t_mid, (1,), bound_T) for t_mid in t_arr[1:-1])
    else:
        t = jnp.sum(t_arr[0], axis=(0, 1))
        t_end = jnp.sum(t_arr[-1], axis=(1, 2))
        t_mid_list = tuple(jnp.sum(t_mid, axis=2) for t_mid in t_arr[1:-1])
    seq = tuple(t_mid_list) + (t_end,)

    # 2) run a single for‑loop, zipping subscripts ↔ tensors
    log_scale = 0
    for s, m in zip(einsubs, seq):
        t = jnp.einsum(s, t, m)
        t, log_scale_step = rescale_tensor(t)
        log_scale += log_scale_step
    return t, log_scale

@partial(jax.jit, static_argnums=(1, 2, 4))
def log_prob_bulk(tensor_arr, str_ini, str_col, bound_T, use_bound):
    tensor, log_scale = process_initial(tensor_arr[0], str_ini, bound_T, use_bound)
    ## ---------- body for lax.scan -------------------------------
    def _scan_step(carry, row):
        tensor, ls = carry

        if use_bound:
            t_ini = _contract_axes_with_vec(row[0], (0,), bound_T)
            t_end = _contract_axes_with_vec(row[-1], (2,), bound_T)
        else:
            t_ini = jnp.sum(row[0], axis=0)
            t_end = jnp.sum(row[-1], axis=2)
        t_arr = (t_ini, *tuple(row[1:-1]), t_end)

        tensor, step_ls = process_col(tensor, t_arr, str_col)
        #jax.debug.print("step_ls: {}", step_ls)
        return (tensor, ls + step_ls), None

    (tensor, log_scale), _ = lax.scan(_scan_step,(tensor, log_scale), tensor_arr[1:]) # *only* the array, nothing else

    if use_bound:
        Pr = _contract_all_legs_with_vec(tensor, bound_T)
    else:
        Pr = jnp.sum(tensor)
    #jax.debug.print("PR:{}, log_scale:{}", jnp.log(Pr), log_scale)
    return jnp.log(Pr) + log_scale, Pr

batch_log_prob_bulk = vmap(log_prob_bulk, (0, None, None, None, None))


