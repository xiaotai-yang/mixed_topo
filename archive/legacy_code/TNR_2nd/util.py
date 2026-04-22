import numpy as np
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import jax.numpy as jnp
import jax
from jax import lax
from jax.random import PRNGKey, bernoulli, split, normal, uniform
from jax import vmap
from typing import Tuple
import functools
import math
def void_tensor():
    T = jnp.zeros((2, 2, 2, 2))
    T = T.at[0, 0, 0, 0].set(1.0)
    return T
def void_one_tensor():
    return jnp.ones((2, 2, 2, 2))

def void_one_boundary(p):
    T = jnp.ones((2, 2, 2, 2))
    M = jnp.sqrt(jnp.array([[1 - p, 0],[0, p]]))
    T = jnp.einsum('Aa,abcd->Abcd', M, T)
    return T

def void_top(p):
    idx = jnp.eye(2)
    T = jnp.zeros((2, 2, 2, 2))
    T = T.at[0, :, 0, :].set(idx*jnp.sqrt(1 - p))
    return T

def inner_B_left_top(p):
    T = jnp.ones((2, 2, 2, 2))
    M = jnp.sqrt(jnp.array([[1 - p, 0], [0, p]]))
    T = jnp.einsum('Aa,Bb,abcd->ABcd', M, M, T)
    return T
def inner_B_left(p):
    T = jnp.ones((2, 2, 2, 2))
    M = jnp.sqrt(jnp.array([[1 - p, 0], [0, p]]))
    T = jnp.einsum('Bb,abcd->aBcd', M, T)
    return T

def inner_B_left_bottom(p):
    T = jnp.ones((2, 2, 2, 2))
    M = jnp.sqrt(jnp.array([[1 - p, 0], [0, p]]))
    T = jnp.einsum('Bb,Cc,abcd->aBCd', M, M, T)
    return T
def inner_B_bottom(p):
    T = jnp.ones((2, 2, 2, 2))
    M = jnp.sqrt(jnp.array([[1 - p, 0], [0, p]]))
    T = jnp.einsum('Cc,abcd->abCd', M, T)
    return T

def inner_B_right_top(p):
    T = jnp.ones((2, 2, 2, 2))
    M = jnp.sqrt(jnp.array([[1 - p, 0], [0, p]]))
    T = jnp.einsum('Aa,Dd,abcd->AbcD', M, M, T)
    return T

def inner_B_right(p):
    T = jnp.ones((2, 2, 2, 2))
    M = jnp.sqrt(jnp.array([[1 - p, 0], [0, p]]))
    T = jnp.einsum('Dd,abcd->abcD', M, T)
    return T

def inner_B_right_bottom(p):
    T = jnp.ones((2, 2, 2, 2))
    M = jnp.sqrt(jnp.array([[1 - p, 0], [0, p]]))
    T = jnp.einsum('Cc,Dd,abcd->abCD', M, M, T)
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

def inner_edge_tensor_left_boundary(m, p):
    Q = Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'ijkl, ia, jb->abkl'
    tensor = jnp.einsum(einsum_str, Q, T, T)
    return tensor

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
    A = A.at[:, 0, :, :].set(tensor)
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
    Q = Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'ijkl, ia, lb->ajkb'
    tensor = jnp.einsum(einsum_str, Q, T, T)
    return tensor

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
    # Prevent division by zero and log(0)
    safe_max_abs_val = jnp.maximum(max_abs_val, 1e-100)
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

def get_plaq_active(key, n, p):
    full_x, full_y = 5 * n, 3 * n
    key, key_h, key_v, _ = split(key, 4)
    h_active = bernoulli(key_h, p, (full_x + 1, full_y)).astype(jnp.int64)
    v_active = bernoulli(key_v, p, (full_x, full_y)).astype(jnp.int64)
    v_active = jnp.concatenate([jnp.zeros((full_x, 1), jnp.int64), v_active], axis=1)
    plaq_active = (h_active[:-1] + h_active[1:] + v_active[:, :-1] + v_active[:, 1:]) % 2
    return plaq_active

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

    L = arr_
    RG_scale = 0
    for _ in range(num_steps):
        A0, B0, C0, D0, scale = batch_split_quad(L)
        L = batch_four_to_one(A0, B0, C0, D0)
        RG_scale += scale
    return L, RG_scale

def _vec_contract(T, v, axis):
    """
    Contract a length-2 leg of `T` with a vector `v` (shape (2,))
    and put back a dummy axis of length 1 in the same position.
    """
    T = jnp.tensordot(T, v, axes=[[axis], [0]])      # leg is removed …
    return jnp.expand_dims(T, axis=axis)             # … re-inserted with size-1


def _mat_contract(T, M, axis):
    """
    Contract a length-2 leg of `T` with the *diagonal* matrix `M`
    returned by inverse_boundary_T(p).  Because the matrix is diagonal,
    the two surviving components can be summed immediately, leaving a
    single scalar factor – then we put a dummy axis back (length-1).
    """
    # left-multiply the tensor by the diagonal matrix  ➜ still a 2-dim index
    T  = jnp.tensordot(M, T, axes=[[1], [axis]])     # shape: (2, …)
    T  = T.sum(0)                                    # collapse the 2 values
    return jnp.expand_dims(T, axis=axis)             # restore stub axis (len-1)

batch_get_plaq_active = vmap(vmap(get_plaq_active, in_axes=(0, None, None)), (0, None, 0))
batch_four_to_one = vmap(vmap(vmap(four_to_one_block, in_axes=(0, 0, 0, 0)), in_axes=(0, 0, 0, 0)),(0, 0, 0, 0))
batch_split_quad = vmap(split_quadrants, 0)
batch_combine_quad = vmap(combine_quadrants, in_axes=(0, 0, 0, 0))

