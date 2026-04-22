
import jax.numpy as jnp
import jax
from functools import partial
from jax.random import choice, split, categorical
from jax import vmap


def _weights(p):
    p = jnp.asarray(p)
    w0 = 1 - jnp.sum(p)
    return jnp.concatenate([w0[None], p], axis=0)   # shape (S,)

def T_tensor(p):
    """
    Edge transfer matrix M that *pairs opposite charges* across the edge.
    For Z_N: M[a,b] = sqrt(w[a]) if b ≡ (-a) mod N, else 0.
    Shape: (N, N)
    """
    w = _weights(p)                 # (N,)
    N = w.shape[0]
    idx = jnp.arange(N)             # a = 0..N-1
    col = (-idx) % N                # b = -a (mod N)

    M = jnp.zeros((N, N), dtype=w.dtype)
    # place sqrt(w[a]) at (a, -a mod N)
    M = M.at[idx, col].set(w)
    U, S, Vh = jnp.linalg.svd(M)
    lam = jnp.sqrt(jnp.diag(S))
    A_in = lam @ Vh
    A_out = U @ lam

    # w @ jnp.diag(v) @ jnp.linalg.inv(w) = M
    return A_in, A_out

def T_tensor(p):
    A_in = jnp.sqrt(jnp.diag(_weights(p)))
    return A_in, A_in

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

def Q_tensor_corner1(m, p):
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

def Q_tensor_corner2(m, p):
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
def incomplete_first_top_tensor(m, p):
    """3‑leg parity tensor shape (S,S,S) for (i+j-k)%S == m."""
    return _parity_tensor_3leg(m, p, signs=(1, 1, -1))

def incomplete_top_tensor(m, p):
    """3‑leg parity tensor shape (S,S,S) for (-i+j+k)%S == m."""
    return _parity_tensor_3leg(m, p, signs=(-1, 1, 1))

def incomplete_right_tensor(m, p):
    """3‑leg parity tensor shape (S,S,S) for (i+j-k)%S == m."""
    return _parity_tensor_3leg(m, p, signs=(-1, 1, 1))

def incomplete_bottom_tensor(m, p):
    """3‑leg parity tensor shape (S,S,S) for (-i+j-k)%S == m."""
    return _parity_tensor_3leg(m, p, signs=(1, -1, -1))

def incomplete_last_bottom_tensor(m, p):
    """3‑leg parity tensor shape (S,S,S) for (i+j-k)%S == m."""
    return _parity_tensor_3leg(m, p, signs=(1, -1, -1))

def full_tensor(m, p):
    Q = Q_tensor(m, p)
    A_in, A_out = T_tensor(p)

    tensor_list = [Q, A_in, A_out, A_out, A_in]
    einsum_str = 'ijkl, ai, jb, kc, dl->abcd'

    return jnp.einsum(einsum_str, *tensor_list)

def inner_edge_first_top_tensor(m, p):
    Q = incomplete_first_top_tensor(m, p)
    A_in, A_out = T_tensor(p)
    einsum_str = 'ijk, ia->ajk'

    return jnp.einsum(einsum_str, Q, A_out)

def inner_edge_top_tensor(m, p):
    Q = incomplete_top_tensor(m, p)
    A_in, A_out = T_tensor(p)
    einsum_str = 'ijk, ja->iak'

    return jnp.einsum(einsum_str, Q, A_out)

def inner_edge_right_tensor(m, p):
    Q = incomplete_right_tensor(m, p)
    A_in, A_out = T_tensor(p)
    einsum_str = 'ijk, ja->iak'

    return jnp.einsum(einsum_str, Q, A_out)

def inner_edge_bottom_tensor(m, p):
    Q = incomplete_bottom_tensor(m, p)
    A_in, A_out = T_tensor(p)
    einsum_str = 'ijk, ak->ija'
    return jnp.einsum(einsum_str, Q, A_in)

def inner_edge_last_bottom_tensor(m, p):
    Q = incomplete_last_bottom_tensor(m, p)
    A_in, A_out = T_tensor(p)
    einsum_str = 'ijk, ak->ija'
    return jnp.einsum(einsum_str, Q, A_in)


def inner_edge_corner_t1(m, p):
    Q = Q_tensor_corner1(m, p)
    A_in, A_out = T_tensor(p)
    einsum_str = 'ijkl, ja, kb->iabl'
    return jnp.einsum(einsum_str, Q, A_out, A_out)

def inner_edge_corner_t2(m, p):
    Q = Q_tensor_corner2(m, p)
    A_in, A_out = T_tensor(p)
    einsum_str = 'ijkl, ka, bl->ijab'
    return jnp.einsum(einsum_str, Q, A_out, A_in)


@partial(jax.jit, static_argnums=(2,3,4,5))
def make_config(key, p, n, A, B, C):
    # 1) turn p into an array of length N, compute S = #states = N+1
    p = jnp.asarray(p)
    S = p.shape[0] + 1

    # 2) sizes of the full lattice
    full_y, full_x = (2*A + 2*B + C) * n, (A+B+C) * n

    # 3) split RNG
    key, key_h, key_v, _ = split(key, 4)

    # 4) build the weight vector of length S:
    #    w[0] = 1 - sum(p),  w[i] = p[i-1]  for  i=1…N
    w0 = 1.0 - jnp.sum(p)
    w  = jnp.concatenate([w0[None], p], axis=0)   # shape (S,)

    # 5) sample horizontal edges in {0,…,S-1} with probs w
    h_shape = (full_y+1, full_x)
    h_active = choice(key_h, S, h_shape, p=w).astype(jnp.int64)

    # 6) sample vertical edges
    v_shape = (full_y, full_x)
    v_active = choice(key_v, S, v_shape, p=w).astype(jnp.int64)

    # 7) pad v_active on the left with zeros so it lines up
    v_active = jnp.concatenate([jnp.zeros((full_y, 1), jnp.int64), v_active], axis=1)

    # 8) build the plaquette “sum of its four edges” mod S
    #    (h_active[i,j] & h_active[i+1,j] are left/right,
    #     v_active[i,j] & v_active[i,j+1] are above/below)
    config_init = (
        h_active[:-1, :] -   # up
        h_active[1:, :]  -   # down
        v_active[:, :-1] +   # left
        v_active[:, 1:]      # right
    ) % S

    return config_init

batch_make_config = vmap(vmap(make_config, (0, None, None, None, None, None)), (0, 0, None, None, None, None))
