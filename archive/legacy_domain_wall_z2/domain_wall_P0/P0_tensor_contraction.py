import jax
import jax.numpy as jnp
import string
from util_P0 import *
from functools import partial
# ——————————————————————————————————————————
# 1) initial‑row (“top”) contractions for BC
# ——————————————————————————————————————————
@jax.jit
def rescale_tensor(t):
    """Rescales tensor by max absolute value and returns log scaling factor."""
    max_abs_val = jnp.max(jnp.abs(t))
    # Prevent division by zero and log(0)
    safe_max_abs_val = jnp.maximum(max_abs_val, 1e-30)
    #jax.debug.print("max abs val:{}", max_abs_val)
    #jax.debug.print("sum:{}", jnp.sum(t))
    t_rescaled = t / safe_max_abs_val
    log_scale = jnp.log(safe_max_abs_val)
    return t_rescaled, log_scale

def einsum_strs_initial(n):
    """Tuple of n‑3 einsum subscripts to contract the top row (left→right)."""
    lbl = string.ascii_letters
    subs = []
    term = f"{lbl[0]}{lbl[n]}"
    for i in range(1, n - 1):
        term2 = f"{lbl[n]}{lbl[i]}{lbl[n+1]}"
        out   = f"{lbl[:i+1]}{lbl[n+1]}"
        subs.append(f"{term},{term2}->{out}")
        term = f"{lbl[:i+1]}{lbl[n]}"
    # final boundary merge
    term2 = f"{lbl[n]}{lbl[n-1]}"
    out   = f"{lbl[:n]}"
    subs.append(f"{term},{term2}->{out}")
    return tuple(subs)

def process_initial(p, t_arr, einsubs):
    # 1) build a single sequence of all the tensors we want to fold in:
    #    (first the n-3 middles, then the final boundary tensor)
    t = jnp.einsum("abcd, c, d -> ab", t_arr[0], boundary_T_tensor(p), boundary_T_tensor(p))
    t_end = jnp.einsum("abcd, c, d -> ab", t_arr[-1], boundary_T_tensor(p), boundary_T_tensor(p))
    t_mid_list = jnp.einsum("abcde, e -> abcd", t_arr[1:-1], boundary_T_tensor(p))
    seq = tuple(t_mid_list) + (t_end,)

    # 2) run a single for‑loop, zipping subscripts ↔ tensors
    log_scale = 0
    for s, m in zip(einsubs, seq):
        t = jnp.einsum(s, t, m)
        t, log_scale_step = rescale_tensor(t)
        log_scale += log_scale_step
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
    term2 = f"{lbl[0]}{lbl[n]}{lbl[n+1]}"
    out   = f"{lbl[n]}{lbl[n+1]}{lbl[1:n]}"
    subs.append(f"{term1},{term2}->{out}")
    term1 = f"{lbl[0]}{lbl[n]}{lbl[1:n]}"
    # middle plaquettes
    for j in range(1, n-1):
        term2 = f"{lbl[j]}{lbl[n]}{lbl[n+1]}{lbl[n+2]}"
        out   = f"{lbl[:j]}{lbl[n+1]}{lbl[n+2]}{lbl[j+1:n]}"
        subs.append(f"{term1},{term2}->{out}")
        term1 = f"{lbl[:j+1]}{lbl[n]}{lbl[j+1:n]}"
    # final boundary merge
    term2 = f"{lbl[n-1]}{lbl[n]}{lbl[n+1]}"
    out   = f"{lbl[:n-1]}{lbl[n+1]}"
    subs.append(f"{term1},{term2}->{out}")
    return tuple(subs)

def einsum_P0_shrink(m, l):
    # m is the length of the middle square, l is the length of the top to the middle. All in units of n
    lbl = string.ascii_letters
    subs = []
    # first merge (left boundary)
    term1 = lbl[:(2*l+m)]
    term2 = f"{lbl[0]}{lbl[(2*l+m)]}{lbl[(2*l+m)+1]}"
    out   = f"{lbl[(2*l+m)]}{lbl[(2*l+m)+1]}{lbl[1:(2*l+m)]}"
    subs.append(f"{term1},{term2}->{out}")
    term1 = f"{lbl[0]}{lbl[(2*l+m)]}{lbl[1:(2*l+m)]}"
    # middle plaquettes
    for j in range(1, l+1):
        term2 = f"{lbl[(2*l+m)+1]}{lbl[j]}{lbl[(2*l+m)]}{lbl[(2*l+m)+2]}"
        out   = f"{lbl[:j]}{lbl[(2*l+m)+1]}{lbl[(2*l+m)+2]}{lbl[j+1:(2*l+m)]}"
        subs.append(f"{term1},{term2}->{out}")
        term1 = f"{lbl[:j+1]}{lbl[(2*l+m)]}{lbl[j+1:(2*l+m)]}"

    for j in range(l+1, (l+m)-1):
        term2 = f"{lbl[(2*l+m)]}{lbl[j]}{lbl[(2*l+m)+1]}"
        out = f"{lbl[:l+1]}{lbl[(2*l+m)+1]}{lbl[j+1:(2*l+m)]}"
        subs.append(f"{term1},{term2}->{out}")
        term1 = f"{lbl[:l+1]}{lbl[(2*l+m)]}{lbl[j+1:(2*l+m)]}"

    for j in range((l+m)-1, (2*l+m)-1):
        term2 = f"{lbl[(2*l+m)]}{lbl[j]}{lbl[(2*l+m)+2]}{lbl[(2*l+m)+1]}" # 5*n is from the top, j is from the left, 5*n+1 to the right and 5*n+2 to the bottom
        out = f"{lbl[:l+1]}{lbl[(l+m)-1:j]}{lbl[(2*l+m)+1]}{lbl[(2*l+m)+2]}{lbl[j+1:(2*l+m)]}"
        subs.append(f"{term1},{term2}->{out}")
        term1 = f"{lbl[:l+1]}{lbl[(l+m)-1:j+1]}{lbl[(2*l+m)]}{lbl[j+1:(2*l+m)]}"
    # final boundary merge
    term2 = f"{lbl[(2*l+m)-1]}{lbl[(2*l+m)]}{lbl[(2*l+m)+1]}"
    out   = f"{lbl[:l+1]}{lbl[(l+m)-1:(2*l+m)-1]}{lbl[(2*l+m)+1]}"
    subs.append(f"{term1},{term2}->{out}")
    return tuple(subs)



def einsum_P0_col(l):
    lbl = string.ascii_letters
    subs = []
    term1 = f"{lbl[:l+1]}{lbl[2*l-1:3*l]}"
    term2 = f"{lbl[0]}{lbl[3*l+1]}{lbl[3*l]}"
    out = f"{lbl[3*l]}{lbl[3*l+1]}{lbl[1:l+1]}{lbl[2*l-1:3*l]}"
    subs.append(f"{term1},{term2}->{out}")
    for i in range(1, l):
        term1 = f"{lbl[:i]}{lbl[3*l]}{lbl[i:l+1]}{lbl[2*l-1:3*l]}"
        term2 = f"{lbl[i]}{lbl[3*l]}{lbl[3*l+1]}{lbl[3*l+2]}"
        out = f"{lbl[:i]}{lbl[3*l+1]}{lbl[3*l+2]}{lbl[i+1:l+1]}{lbl[2*l-1:3*l]}"
        subs.append(f"{term1},{term2}->{out}")

    # anyon boundary, only the middle indice get a factor.
    term1 = f"{lbl[:l]}{lbl[3*l]}{lbl[l]}{lbl[2*l-1:3*l]}"
    term2 = f"{lbl[l]}{lbl[3*l]}{lbl[3*l+1]}"
    out = f"{lbl[:l]}{lbl[3*l+1]}{lbl[2*l-1:3*l]}"
    subs.append(f"{term1},{term2}->{out}")

    # anyon boundary, only the middle indice get a factor.
    term1 = f"{lbl[:l+1]}{lbl[2*l-1:3*l]}"
    term2 = f"{lbl[2*l-1]}{lbl[3*l+1]}{lbl[3*l]}"
    out = f"{lbl[:l+1]}{lbl[3*l]}{lbl[3*l+1]}{lbl[2*l:3*l]}"
    subs.append(f"{term1},{term2}->{out}")

    for i in range(2*l, 3*l-1):
        term1 = f"{lbl[:l+1]}{lbl[2*l-1:i]}{lbl[3*l]}{lbl[i:3*l]}"
        term2 = f"{lbl[i]}{lbl[3*l]}{lbl[3*l+1]}{lbl[3*l+2]}"
        out = f"{lbl[:l+1]}{lbl[2*l-1:i]}{lbl[3*l+1]}{lbl[3*l+2]}{lbl[i+1:3*l]}"
        subs.append(f"{term1},{term2}->{out}")

    term1 = f"{lbl[:l+1]}{lbl[2*l-1:3*l-1]}{lbl[3*l]}{lbl[3*l-1]}"
    term2 = f"{lbl[3*l-1]}{lbl[3*l]}{lbl[3*l+1]}"
    out = f"{lbl[:l+1]}{lbl[2*l-1:3*l-1]}{lbl[3*l+1]}"
    subs.append(f"{term1},{term2}->{out}")
    return tuple(subs)



def einsum_P0_expand(m, l):
    lbl = string.ascii_letters
    subs = []
    term1 = f"{lbl[:l + 1]}{lbl[(l + m) - 1:(2 * l + m)]}"
    term2 = f"{lbl[0]}{lbl[(2 * l + m) + 1]}{lbl[(2 * l + m)]}"
    out = f"{lbl[(2 * l + m)]}{lbl[(2 * l + m) + 1]}{lbl[1:l + 1]}{lbl[(l + m) - 1:(2 * l + m)]}"
    subs.append(f"{term1},{term2}->{out}")

    for i in range(1, l + 1):
        term1 = f"{lbl[:i]}{lbl[(2 * l + m)]}{lbl[i:l + 1]}{lbl[(l + m) - 1:(2 * l + m)]}"
        term2 = f"{lbl[i]}{lbl[(2 * l + m)]}{lbl[(2 * l + m) + 1]}{lbl[(2 * l + m) + 2]}"
        out = f"{lbl[:i]}{lbl[(2 * l + m) + 1]}{lbl[(2 * l + m) + 2]}{lbl[i + 1:l + 1]}{lbl[(l + m) - 1:(2 * l + m)]}"
        subs.append(f"{term1},{term2}->{out}")

    for i in range(l + 1, l + m - 1):
        term1 = f"{lbl[:l + 1]}{lbl[l + 1:i]}{lbl[(2 * l + m)]}{lbl[(l + m) - 1:(2 * l + m)]}"
        term2 = f"{lbl[(2 * l + m)]}{lbl[i]}{lbl[(2 * l + m) + 1]}"
        out = f"{lbl[:l + 1]}{lbl[l + 1:i + 1]}{lbl[(2 * l + m) + 1]}{lbl[(l + m) - 1:(2 * l + m)]}"
        subs.append(f"{term1},{term2}->{out}")

    for i in range(l + m - 1, 2 * l + m - 1):
        term1 = f"{lbl[:i]}{lbl[(2 * l + m)]}{lbl[i:2 * l + m]}"
        term2 = f"{lbl[(2 * l + m)]}{lbl[(2 * l + m) + 1]}{lbl[(2 * l + m) + 2]}{lbl[i]}"
        out = f"{lbl[:i]}{lbl[(2 * l + m) + 1]}{lbl[(2 * l + m) + 2]}{lbl[i + 1:2 * l + m]}"
        subs.append(f"{term1},{term2}->{out}")

    term1 = f"{lbl[:(2 * l + m) - 1]}{lbl[(2 * l + m)]}{lbl[(2 * l + m) - 1]}"
    term2 = f"{lbl[(2 * l + m)]}{lbl[(2 * l + m) - 1]}{lbl[(2 * l + m) + 1]}"
    out = f"{lbl[:(2 * l + m) - 1]}{lbl[(2 * l + m) + 1]}"
    subs.append(f"{term1},{term2}->{out}")
    return tuple(subs)




def n_tensor_product_shape_2(n, p):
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
    log_scale = 0.
    for sub, tpl in zip(einsum_strs, t_arr):
        tensor = jnp.einsum(sub, tensor, tpl)
        tensor, log_scale_step = rescale_tensor(tensor)
        log_scale += log_scale_step
    return tensor, log_scale