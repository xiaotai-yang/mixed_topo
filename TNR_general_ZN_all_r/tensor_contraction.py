from util import *
import jax
from functools import partial

from tnr_shared.tensor_contraction_common import (
    einsum_strs_column,
    einsum_strs_initial,
    process_col,
)

def process_initial(t_arr, einsubs):
    # 1) build a single sequence of all the tensors we want to fold in:
    #    (first the n-3 middles, then the final boundary tensor)
    t = jnp.sum(t_arr[0, 0], axis=0)
    t_end = jnp.sum(t_arr[-1], axis=(1, 2))
    t_mid_list = jnp.sum(t_arr[1:-1], axis = 2)
    seq = tuple(t_mid_list) + (t_end,)

    # 2) run a single for‑loop, zipping subscripts ↔ tensors
    log_scale = 0
    for s, m in zip(einsubs, seq):
        t = jnp.einsum(s, t, m)
        t, log_scale_step = rescale_tensor(t)
        log_scale += log_scale_step
    return t, log_scale

@partial(jax.jit, static_argnums=(-2, -1))
def log_prob_bulk(tensor_arr, str_ini, str_col):
    tensor, log_scale = process_initial(tensor_arr[0], str_ini)
    ## ---------- body for lax.scan -------------------------------
    def _scan_step(carry, row):
        tensor, ls = carry

        t_ini = row[0, 0]
        t_end = jnp.sum(row[-1], axis = 2)
        t_arr = (t_ini, *tuple(row[1:-1]), t_end)

        tensor, step_ls = process_col(tensor, t_arr, str_col)
        #jax.debug.print("step_ls: {}", step_ls)
        return (tensor, ls + step_ls), None

    (tensor, log_scale), _ = lax.scan(_scan_step,(tensor, log_scale), tensor_arr[1:]) # *only* the array, nothing else

    Pr = jnp.sum(tensor)
    #jax.debug.print("PR:{}, log_scale:{}", jnp.log(Pr), log_scale)
    return jnp.log(Pr) + log_scale, Pr

batch_log_prob_bulk = vmap(log_prob_bulk, (0, None, None))



