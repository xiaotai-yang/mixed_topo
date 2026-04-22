import numpy as np
import jax.numpy as jnp
import jax
from jax import lax
from jax.random import PRNGKey, choice, split, uniform
from jax import vmap
from typing import Tuple
import functools
from functools import partial
import math

from tnr_shared.hotrg_scan import recursive_coarse_grain_scan

eps = 1e-9

def T_tensor(p):
    p = jnp.asarray(p) 
    w0 = 1.0 - jnp.sum(p)
    return jnp.diag(jnp.sqrt(jnp.concatenate((w0[None], p), axis=0)) )

def void_tensor(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(5), (N, N, N, N))) * eps 
    T = T.at[0, 0, 0, 0].set(1.0)
    return T

def void_left(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    T = T.at[:, 0, 0, 0].set(jnp.diag(T_tensor(p)))
    return T

def void_top(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    T = T.at[0, :, 0, 0].set(jnp.diag(T_tensor(p)))
    return T

def void_right(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    T = T.at[0, 0, :, 0].set(jnp.diag(T_tensor(p)))
    return T

def void_bot(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    T = T.at[0, 0, 0, :].set(jnp.diag(T_tensor(p)))
    return T

def void_invleft(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    T = T.at[:, 0, 0, 0].set(1/jnp.diag(T_tensor(p)))
    return T

def void_invtop(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    T = T.at[0, :, 0, 0].set(1/jnp.diag(T_tensor(p)))
    return T

def void_invright(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    T = T.at[0, 0, :, 0].set(1/jnp.diag(T_tensor(p)))
    return T

def void_invbot(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    T = T.at[0, 0, 0, :].set(1/jnp.diag(T_tensor(p)))
    return T

def void_top_left(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    CT = jnp.einsum("i, j->ij", jnp.diag(T_tensor(p)), jnp.diag(T_tensor(p)))
    T = T.at[:, :, 0, 0].set(CT)
    return T

def void_top_right(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    CT = jnp.einsum("i, j->ij", jnp.diag(T_tensor(p)), jnp.diag(T_tensor(p)))
    T = T.at[0, :, :, 0].set(CT)
    return T

def void_bot_left(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    CT = jnp.einsum("i, j->ij", jnp.diag(T_tensor(p)), jnp.diag(T_tensor(p)))
    T = T.at[:, 0, 0, :].set(CT)
    return T

def void_invbot_left(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    CT = jnp.einsum("i, j->ij", jnp.diag(T_tensor(p)), 1/jnp.diag(T_tensor(p)))
    T = T.at[:, 0, 0, :].set(CT)
    return T

def void_bot_right(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    CT = jnp.einsum("i, j->ij", jnp.diag(T_tensor(p)), jnp.diag(T_tensor(p)))
    T = T.at[0, 0, :, :].set(CT)
    return T

def void_invbot_right(p):
    N = p.shape[0] + 1
    T = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(4), (N, N, N, N))) * eps
    CT = jnp.einsum("i, j->ij", jnp.diag(T_tensor(p)), 1/jnp.diag(T_tensor(p)))
    T = T.at[0, 0, :, :].set(CT)
    return T

def Q_tensor(m, p):
    """
    builds the 4‑leg parity tensor of size (S,S,S,S),
    where S=len(p)+1, and Q[ i,j,k,l ] = 1 iff (i+j+k+l)%S == m.
        j
        |
    i--------k
        |
        l
    """
    p = jnp.asarray(p)
    S = p.shape[0] + 1
    idx = jnp.arange(S)

    # Use broadcasting to avoid large intermediate meshgrid arrays
    i = idx.reshape(S, 1, 1, 1)
    j = idx.reshape(1, S, 1, 1)
    k = idx.reshape(1, 1, S, 1)
    l = idx.reshape(1, 1, 1, S)

    parity = (-i + j + k - l) % S
    return jnp.where(parity == m, 1.0, 0.0)



def _parity_tensor_3leg(m, p, signs):
    """Helper for 3-leg parity tensors with signature (s_i*i + s_j*j + s_k*k)."""
    p = jnp.asarray(p)
    S = p.shape[0] + 1
    idx = jnp.arange(S)

    i = idx.reshape(S, 1, 1)
    j = idx.reshape(1, S, 1)
    k = idx.reshape(1, 1, S)

    si, sj, sk = signs
    parity = (si * i + sj * j + sk * k) % S
    return jnp.where(parity == m, 1.0, 0.0)

# MODIFICATION: Refactored all incomplete tensors to use the helper function.
# This improves readability and maintainability. The performance is identical
# to individual broadcasting-based implementations.
def incomplete_left_tensor(m, p):
    """3‑leg parity tensor shape (S,S,S) for (i+j-k)%S == m."""
    return _parity_tensor_3leg(m, p, signs=(-1, 1, -1))

def incomplete_top_tensor(m, p):
    """3‑leg parity tensor shape (S,S,S) for (-i+j+k)%S == m."""
    return _parity_tensor_3leg(m, p, signs=(-1, 1, 1))

def incomplete_right_tensor(m, p):
    """3‑leg parity tensor shape (S,S,S) for (i+j-k)%S == m."""
    return _parity_tensor_3leg(m, p, signs=(-1, 1, 1))

def incomplete_bottom_tensor(m, p):
    """3‑leg parity tensor shape (S,S,S) for (-i+j-k)%S == m."""
    return _parity_tensor_3leg(m, p, signs=(1, -1, -1))


def Q_tensor_tr(m, p):
    """
    builds the 4‑leg parity tensor of size (S,S,S,S),
    where S=len(p)+1, and Q[ i,j,k,l ] = 1 iff (i+j+k+l)%S == m.
        j
        |
    i--------k
        |
        l
    """
    p = jnp.asarray(p)
    S = p.shape[0] + 1
    idx = jnp.arange(S)

    # Use broadcasting to avoid large intermediate meshgrid arrays
    i = idx.reshape(S, 1, 1, 1)
    j = idx.reshape(1, S, 1, 1)
    k = idx.reshape(1, 1, S, 1)
    l = idx.reshape(1, 1, 1, S)

    parity = (-i + j + k + l) % S
    return jnp.where(parity == m, 1.0, 0.0)

def Q_tensor_bl(m, p):
    """
    builds the 4‑leg parity tensor of size (S,S,S,S),
    where S=len(p)+1, and Q[ i,j,k,l ] = 1 iff (i+j+k+l)%S == m.
        j
        |
    i--------k
        |
        l
    """
    p = jnp.asarray(p)
    S = p.shape[0] + 1
    idx = jnp.arange(S)

    # Use broadcasting to avoid large intermediate meshgrid arrays
    i = idx.reshape(S, 1, 1, 1)
    j = idx.reshape(1, S, 1, 1)
    k = idx.reshape(1, 1, S, 1)
    l = idx.reshape(1, 1, 1, S)

    parity = (-i + j - k - l) % S
    return jnp.where(parity == m, 1.0, 0.0)

def Q_tensor_br(m, p):
    """
    builds the 4‑leg parity tensor of size (S,S,S,S),
    where S=len(p)+1, and Q[ i,j,k,l ] = 1 iff (i+j+k+l)%S == m.
        j
        |
    i--------k
        |
        l
    """
    p = jnp.asarray(p)
    S = p.shape[0] + 1
    idx = jnp.arange(S)

    # Use broadcasting to avoid large intermediate meshgrid arrays
    i = idx.reshape(S, 1, 1, 1)
    j = idx.reshape(1, S, 1, 1)
    k = idx.reshape(1, 1, S, 1)
    l = idx.reshape(1, 1, 1, S)

    parity = (i - j + k - l) % S
    return jnp.where(parity == m, 1.0, 0.0)

def full_tensor(m, p):
    tensor_list = []
    Q = Q_tensor(m, p)
    T = T_tensor(p)
    tensor_list.append(Q)
    for i in range(4):
        tensor_list.append(T)
    einsum_str = 'ijkl, ia, jb, kc, ld->abcd'

    return jnp.einsum(einsum_str, *tensor_list)

def full_tensor_null(m, p):
    tensor_list = []
    Q = Q_tensor(m, p)
    T0 = T_tensor(jnp.zeros_like(p))
    tensor_list.append(Q)
    for i in range(4):
        tensor_list.append(T0)
    einsum_str = 'ijkl, ia, jb, kc, ld->abcd'

    return jnp.einsum(einsum_str, *tensor_list)

def full_tensor_left(m, p):
    tensor_list = []
    Q = Q_tensor(m, p)
    T0 = T_tensor(jnp.zeros_like(p))
    T = T_tensor(p)
    tensor_list.append(Q)
    
    for i in range(4):
        if i == 0:
            tensor_list.append(T)
        else:
            tensor_list.append(T0)
    einsum_str = 'ijkl, ia, jb, kc, ld->abcd'

    return jnp.einsum(einsum_str, *tensor_list)

def full_tensor_top(m, p):
    tensor_list = []
    Q = Q_tensor(m, p)
    T0 = T_tensor(jnp.zeros_like(p))
    T = T_tensor(p)
    tensor_list.append(Q)
    for i in range(4):
        if i == 1:
            tensor_list.append(T)
        else:
            tensor_list.append(T0)
    einsum_str = 'ijkl, ia, jb, kc, ld->abcd'

    return jnp.einsum(einsum_str, *tensor_list)

def full_tensor_right(m, p):
    tensor_list = []
    Q = Q_tensor(m, p)
    T0 = T_tensor(jnp.zeros_like(p))
    T = T_tensor(p)
    tensor_list.append(Q)
    for i in range(4):
        if i == 2:
            tensor_list.append(T)
        else:
            tensor_list.append(T0)
    einsum_str = 'ijkl, ia, jb, kc, ld->abcd'

    return jnp.einsum(einsum_str, *tensor_list)

def full_tensor_bot(m, p):
    tensor_list = []
    Q = Q_tensor(m, p)
    T0 = T_tensor(jnp.zeros_like(p))
    T = T_tensor(p)
    tensor_list.append(Q)
    for i in range(4):
        if i == 3:
            tensor_list.append(T)
        else:
            tensor_list.append(T0)
    einsum_str = 'ijkl, ia, jb, kc, ld->abcd'

    return jnp.einsum(einsum_str, *tensor_list)

def edge_left(m, p):
    N = p.shape[0] + 1
    Q = incomplete_left_tensor(m, p)
    T = T_tensor(p)
    einsum_str = 'ijk, ia->ajk'
    tensor = jnp.einsum(einsum_str, Q, T)
    A = jnp.zeros((N, N, N, N))+ (uniform(PRNGKey(5), (N, N, N, N))) * eps
    A = A.at[:, :, 0, :].set(tensor)
    return A

def edge_top(m, p):
    N = p.shape[0] + 1
    Q = incomplete_top_tensor(m, p)
    T = T_tensor(p)
    einsum_str = 'ijk, ja->iak'
    tensor = jnp.einsum(einsum_str, Q, T)
    A = jnp.zeros((N, N, N, N))+ (uniform(PRNGKey(5), (N, N, N, N))) * eps
    A = A.at[:, :, :, 0].set(tensor)
    return A

def edge_right(m, p):
    N = p.shape[0] + 1
    Q = incomplete_right_tensor(m, p)
    T = T_tensor(p)
    einsum_str = 'ijk, ja->iak'
    tensor = jnp.einsum(einsum_str, Q, T)
    A = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(5), (N, N, N, N))) * eps
    A = A.at[0, :, :, :].set(tensor)
    return A

def edge_bot(m, p):
    N = p.shape[0] + 1
    Q = incomplete_bottom_tensor(m, p)
    T = T_tensor(p)
    einsum_str = 'ijk, ak->ija'
    tensor = jnp.einsum(einsum_str, Q, T)
    A = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(5), (N, N, N, N))) * eps
    A = A.at[:, 0, :, :].set(tensor)
    return A


def corner_topleft(m, p):
    Q = Q_tensor(m, p)
    T = T_tensor(p)
    einsum_str = 'ijkl, ia, jb->abkl'
    return jnp.einsum(einsum_str, Q, T, T)

def corner_topright(m, p):
    Q = Q_tensor_tr(m, p)
    T = T_tensor(p)
    einsum_str = 'ijkl, ja, kb->iabl'
    return jnp.einsum(einsum_str, Q, T, T)

def corner_botleft(m, p):
    Q = Q_tensor_bl(m, p)
    T = T_tensor(p)
    einsum_str = 'ijkl, ia, lb->ajkb'
    return jnp.einsum(einsum_str, Q, T, T)

def corner_botright(m, p):
    Q = Q_tensor_br(m, p)
    T = T_tensor(p)
    einsum_str = 'ijkl, ka, lb->ijab'
    return jnp.einsum(einsum_str, Q, T, T)

def idx_topleft(p):
    N = p.shape[0] + 1
    A = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(20), (N, N, N, N))) * eps
    A = A.at[:, :, 0, 0].set(jnp.eye(N))
    return A

def idx_topright(p):
    N = p.shape[0] + 1
    A = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(21), (N, N, N, N))) * eps
    A = A.at[0, :, :, 0].set(jnp.eye(N))
    return A

def idx_botleft(p):
    N = p.shape[0] + 1
    A = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(22), (N, N, N, N))) * eps
    A = A.at[:, 0, 0, :].set(jnp.eye(N))
    return A

def idx_botright(p):
    N = p.shape[0] + 1
    A = jnp.zeros((N, N, N, N)) + (uniform(PRNGKey(23), (N, N, N, N))) * eps
    A = A.at[0, 0, :, :].set(jnp.eye(N))
    return A

def split_quadrants(L):
    """
    A = sites on even rows, even cols   (0::2 , 0::2)
    B = sites on even rows,  odd cols   (0::2 , 1::2)
    C = sites on  odd rows, even cols   (1::2 , 0::2)
    D = sites on  odd rows,  odd cols   (1::2 , 1::2)
    """
    max_per_block = jnp.max(L, axis = (2, 3, 4, 5), keepdims = True)
    L /= max_per_block
    scale = jnp.sum(jnp.log(max_per_block))
    A = L[0::2, 0::2]
    B = L[0::2, 1::2]
    C = L[1::2, 0::2]
    D = L[1::2, 1::2]
    return A, B, C, D, scale

def combine_quadrants(
    A: jnp.ndarray,
    B: jnp.ndarray,
    C: jnp.ndarray,
    D: jnp.ndarray,
) -> jnp.ndarray:
    """
    Re‑assemble the lattice L that was split by `split_quadrants`.

    Shapes are allowed to differ as follows
        A.shape == (H_e, W_e)          even rows, even cols
        B.shape == (H_e, W_o)          even rows,  odd cols
        C.shape == (H_o, W_e)           odd rows, even cols
        D.shape == (H_o, W_o)           odd rows,  odd cols
    where H_e = ceil(H/2),  H_o = floor(H/2),
          W_e = ceil(W/2),  W_o = floor(W/2).

    Any other mismatch raises an informative error.
    """
    # ----- sanity checks ----------------------------------------------------
    He, We, _1, _2, _3, _4 = A.shape
    He2,  Wo, _1, _2, _3, _4 = B.shape
    Ho,  We2, _1, _2, _3, _4 = C.shape
    Ho2, Wo2, _1, _2, _3, _4 = D.shape

    if He2 != He:
        raise ValueError("rows of B must equal rows of A (even rows).")
    if Ho2 != Ho:
        raise ValueError("rows of D must equal rows of C (odd rows).")
    if We2 != We:
        raise ValueError("cols of C must equal cols of A (even cols).")
    if Wo2 != Wo:
        raise ValueError("cols of D must equal cols of B (odd cols).")

    # ----- allocate the full lattice ---------------------------------------
    H = He + Ho
    W = We + Wo
    dtype = jnp.result_type(A, B, C, D)    # common dtype
    L = jnp.empty((H, W, _1, _2, _3, _4), dtype=dtype)

    # ----- functional (JAX‑friendly) updates -------------------------------
    L = L.at[0::2, 0::2].set(A)   # even rows, even cols
    L = L.at[0::2, 1::2].set(B)   # even rows,  odd cols
    L = L.at[1::2, 0::2].set(C)   #  odd rows, even cols
    L = L.at[1::2, 1::2].set(D)   #  odd rows,  odd cols

    return L

@jax.jit
def rescale_tensor(t):
    """Rescales tensor by max absolute value and returns log scaling factor."""
    max_abs_val = jnp.max(jnp.abs(t))
    #jax.debug.print("max_abs_val:{}", max_abs_val)
    # Prevent division by zero and log(0)
    safe_max_abs_val = jnp.maximum(max_abs_val, 1e-50)
    t_rescaled = t / safe_max_abs_val
    log_scale = jnp.log(safe_max_abs_val)
    return t_rescaled, log_scale
@jax.jit
def RG_rescale(A, B, C, D):
    max_val = jnp.max(jnp.array([jnp.max(A), jnp.max(B), jnp.max(C), jnp.max(D)]))
    A = A / max_val; B = B / max_val; C = C / max_val; D = D / max_val
    RG_scale = jnp.log(max_val)
    RG_scale *= A.shape[0] * A.shape[1] + B.shape[0] * B.shape[1] + C.shape[0] * C.shape[1] + D.shape[0] * D.shape[1]
    return A, B, C, D, RG_scale

@partial(jax.jit, static_argnums=(1,))
def get_plaq_active(key, n, p):
    # 1) turn p into an array of length N, compute S = #states = N+1
    p = jnp.asarray(p)
    S = p.shape[0] + 1

    # 2) sizes of the full lattice
    full_y, full_x = 5 * n, 5 * n

    # 3) split RNG
    key, key_h, key_v, _ = split(key, 4)

    # 4) build the weight vector of length S:
    #    w[0] = 1 - sum(p),  w[i] = p[i-1]  for  i=1…N
    w0 = 1.0 - jnp.sum(p)
    w = jnp.concatenate([w0[None], p], axis=0)  # shape (S,)

    # 5) sample horizontal edges in {0,…,S-1} with probs w
    h_shape = (full_y + 1, full_x)
    h_active = choice(key_h, S, h_shape, p=w).astype(jnp.int64)

    # 6) sample vertical edges
    v_shape = (full_y, full_x + 1)
    v_active = choice(key_v, S, v_shape, p=w).astype(jnp.int64)

    # 7) build the plaquette “sum of its four edges” mod S
    #    (h_active[i,j] & h_active[i+1,j] are left/right,
    #     v_active[i,j] & v_active[i,j+1] are above/below)
    config_init = (
                          h_active[:-1, :] -  # up
                          h_active[1:, :] -  # down
                          v_active[:, :-1] +  # left
                          v_active[:, 1:]  # right
                  ) % S

    return config_init


@partial(jax.jit, static_argnums=(1,))
def get_plaq_active_prime(key, n, p):
    """Sample plaquette syndromes on a (3n+2) x (3n+2) frame.

    Only the centered qubit square that bounds the middle 3n x 3n plaquette
    block is allowed to carry errors. In edge-array language, that means a
    horizontal block of shape (3n+1, 3n) and a vertical block of shape
    (3n, 3n+1). The outer one-plaquette shell stays error-free.
    """
    p = jnp.asarray(p)
    S = p.shape[0] + 1

    full_y, full_x = 3 * n + 2, 3 * n + 2

    key, key_h, key_v, _ = split(key, 4)

    w0 = 1.0 - jnp.sum(p)
    w = jnp.concatenate([w0[None], p], axis=0)

    h_active = jnp.zeros((full_y + 1, full_x), dtype=jnp.int64)
    v_active = jnp.zeros((full_y, full_x + 1), dtype=jnp.int64)

    mid_h = choice(key_h, S, (3 * n + 1, 3 * n), p=w).astype(jnp.int64)
    mid_v = choice(key_v, S, (3 * n, 3 * n + 1), p=w).astype(jnp.int64)

    h_active = h_active.at[1:1 + 3 * n + 1, 1:1 + 3 * n].set(mid_h)
    v_active = v_active.at[1:1 + 3 * n, 1:1 + 3 * n + 1].set(mid_v)

    config_init = (
        h_active[:-1, :] -
        h_active[1:, :] +
        v_active[:, :-1] +
        v_active[:, 1:]
    ) % S

    return config_init

def four_to_one_block(A1, A2, A3, A4) -> jnp.ndarray:
    """
    Contract four identical tensors into a single plaquette:
          A  A
          A  A
    Internal bonds (letters below) are summed; eight external spin‑½ legs
    are left open and fused -> 4×4×4×4 block tensor.
    """
    big8 = jnp.einsum(
        #   TL‑A        TR‑A        BL‑A        BR‑A
        'abcd,cefg,hdij,igkl->ahbefkjl',   # see diagram in analysis
        A1,     A2,     A3,     A4
    )
    dim = A1.shape[0]**2
    return big8.reshape(dim, dim, dim, dim)                  # (left, up, right, down)

def kron_power(tensor: jnp.ndarray, n: int) -> jnp.ndarray:
    """
    Return the n‑fold Kronecker product  ⊗^n tensor.

    ── Parameters ─────────────────────────────────────────────
    tensor : jnp.ndarray
        The single‑site (or single‑bond) array you want to repeat.
    n : int  (n ≥ 0, compile‑time constant if you JIT)
        How many times to apply the Kronecker product.

    ── Returns ────────────────────────────────────────────────
    jnp.ndarray
        An array whose shape is tensor.shape ** n.
        When n == 0 we return a 1 × 1 identity (neutral element).
    """
    if n == 0:                         # ⊗^0 ≡ 1
        return jnp.ones((1, 1), dtype=tensor.dtype)

    # functools.reduce runs kron left‑to‑right on a list [tensor]*n
    return functools.reduce(jnp.kron, [tensor] * n)

def recursive_coarse_grain(arr_, num_steps):
    """
    Apply batch_split_quad + batch_four_to_one recursively log2(n)-1 times.

    Parameters
    ----------
    arr_ : jnp.ndarray
        The original tensor network block with shape that maps to an n×n grid.
    n : int
        Must be a power of 2. The function will apply log2(n)-1 RG steps.

    Returns
    -------
    jnp.ndarray
        The coarse-grained tensor with shape corresponding to a 2×2 grid.
    """

    return recursive_coarse_grain_scan(
        arr_,
        num_steps=num_steps,
        split_quad=batch_split_quad,
        four_to_one=batch_four_to_one,
    )

batch_get_plaq_active = vmap(get_plaq_active, in_axes=(0, None, None))
batch_get_plaq_active_prime = vmap(get_plaq_active_prime, in_axes=(0, None, None))
batch_four_to_one = vmap(vmap(vmap(four_to_one_block, in_axes=(0, 0, 0, 0)), in_axes=(0, 0, 0, 0)),(0, 0, 0, 0))
batch_split_quad = vmap(split_quadrants, 0)
batch_combine_quad = vmap(combine_quadrants, in_axes=(0, 0, 0, 0))
