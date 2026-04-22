
import jax.numpy as jnp
import jax
from jax import lax
from functools import partial
from jax.random import choice, split
from jax import vmap
import math

def _weights(p):
    p = jnp.asarray(p)
    w0 = 1 - jnp.sum(p)
    return jnp.concatenate([w0[None], p], axis=0)   # shape (S,)

def boundary_T_tensor(p):
    """
    returns sqrt([1-sum(p), *p])   -- shape (S,)
    """
    w = _weights(p)
    return jnp.sqrt(w)

def T_tensor(p):
    """
    returns diag( sqrt([1-sum(p), *p]) )   -- shape (S,S)
    """
    w = _weights(p)
    return jnp.diag(jnp.sqrt(w))

def inverse_boundary_T(p):
    """
    Let w = [1−sum(p), *p], of length S.
    We want diag(√(1/w_j)) for w_j>0,
    but whenever w_j == 0 set √(1/w_j) → 1.0.
    If p is all zeros then w=[1,0,…,0] → diag=I_S.
    """
    w = _weights(p)                      # shape (S,)
    invw = jnp.where(w > 0, 1.0 / w, 1.0)  # clamp zeros → 1
    vals = jnp.sqrt(invw)                # sqrt(1/w_j) or 1
    return jnp.diag(vals)                # shape (S,S)

def Q_tensor(m, p):
    """
    builds the 4‑leg parity tensor of size (S,S,S,S),
    where S=len(p)+1, and Q[ i,j,k,l ] = 1 iff (i+j+k+l)%S == m.
    """
    p = jnp.asarray(p)
    S = p.shape[0] + 1
    idx = jnp.arange(S)
    # broadcast out all 4 indices
    I, J, K, L = jnp.meshgrid(idx, idx, idx, idx, indexing='ij')
    parity = (I + J + K + L) % S
    return jnp.where(parity == m, 1.0, 0.0)


def incomplete_Q_tensor(m, p):
    """
    3‑leg parity tensor shape (S,S,S)
    """
    p = jnp.asarray(p)
    S = p.shape[0] + 1
    idx = jnp.arange(S)
    I, J, K = jnp.meshgrid(idx, idx, idx, indexing='ij')
    parity = (I + J + K) % S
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


def incomplete_tensor(m, p):
    tensor_list = []
    Q = Q_tensor(m, p)
    T = T_tensor(p)
    bT = boundary_T_tensor(p)
    tensor_list.append(Q)
    for i in range(3):
        tensor_list.append(T)
    tensor_list.append(bT)
    einsum_str = 'ijkl, ia, jb, kc, l->abc'

    return jnp.einsum(einsum_str, *tensor_list)

def inner_edge_tensor(m, p):
    Q = incomplete_Q_tensor(m, p)
    T = T_tensor(p)
    einsum_str = 'ijk, ja->iak'

    return jnp.einsum(einsum_str, Q, T)

def inner_edge_corner_tensor(m, p):
    Q = Q_tensor(m, p)
    T = T_tensor(p)
    einsum_str = 'hijk, ia, jb->habk'
    return jnp.einsum(einsum_str, Q, T, T)

def inner_edge_corner_end_tensor(m, p):
    Q = Q_tensor(m, p)
    T = T_tensor(p)
    einsum_str = 'ijkl, ja, kb->iabl'
    return jnp.einsum(einsum_str, Q, T, T)


@jax.jit
def rescale_tensor(t):
    """Rescales tensor by max absolute value and returns log scaling factor."""
    max_abs_val = jnp.max(jnp.abs(t))
    # Prevent division by zero and log(0)
    safe_max_abs_val = jnp.maximum(max_abs_val, 1e-30)
    t_rescaled = t / safe_max_abs_val
    log_scale = jnp.log(safe_max_abs_val)
    return t_rescaled, log_scale

def _triangular_grid(max_sum, h):
    pts = []
    m = int(math.floor(max_sum / h))
    for i in range(m+1):
        for j in range(m+1-i):
            x = i * h
            y = j * h
            if (x + y) >= max_sum:
                continue
            pts.append((x, y))
    return jnp.array(pts)

def band_points(m):
    h = (2.0 / 3.0) / m
    pts = []
    for i in range(m + 1):
        for j in range(m + 1 - i):
            x = i * h
            y = j * h
            s = x + y
            if s <= 1.0 / 4.0 or s >= 2.0 / 3.0:
                continue
            pts.append((x, y))
    return jnp.array(pts)

def inner_points(m, target_multiple=2.0):
    band_cnt = band_points(m).shape[0]
    k = m
    while True:
        h_inner = (1.0 / 4.0) / k
        pts = _triangular_grid(1.0 / 4.0, h_inner)
        if pts.shape[0] >= target_multiple * band_cnt:
            return pts
        k += 1
        
@partial(jax.jit, static_argnums=(2,))
def make_config(key, p, n):
    # 1) turn p into an array of length N, compute S = #states = N+1
    p = jnp.asarray(p)
    S = p.shape[0] + 1

    # 2) sizes of the full lattice
    full_x, full_y = 5 * n, 3 * n

    # 3) split RNG
    key, key_h, key_v, _ = split(key, 4)

    # 4) build the weight vector of length S:
    #    w[0] = 1 - sum(p),  w[i] = p[i-1]  for  i=1…N
    w0 = 1.0 - jnp.sum(p)
    w  = jnp.concatenate([w0[None], p], axis=0)   # shape (S,)

    # 5) sample horizontal edges in {0,…,S-1} with probs w
    h_shape = (full_x+1, full_y)
    h_active = choice(key_h, S, h_shape, p=w).astype(jnp.int64)

    # 6) sample vertical edges
    v_shape = (full_x, full_y)
    v_active = choice(key_v, S, v_shape, p=w).astype(jnp.int64)

    # 7) pad v_active on the left with zeros so it lines up
    v_active = jnp.concatenate([jnp.zeros((full_x, 1), jnp.int64), v_active], axis=1)

    # 8) build the plaquette “sum of its four edges” mod S
    #    (h_active[i,j] & h_active[i+1,j] are left/right,
    #     v_active[i,j] & v_active[i,j+1] are above/below)
    config_init = (
        h_active[:-1, :] +   # left
        h_active[1:, :]  +   # right
        v_active[:, :-1] +   # above
        v_active[:, 1:]      # below
    ) % S

    return config_init

batch_make_config = vmap(vmap(make_config, (0, None, None)), (0, 0, None))
