import numpy as np
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import jax.numpy as jnp
import random
import math
from itertools import chain
import string
from jax import lax

def get_edges(n):
    """
    left-top corner is (0, 0).
    Returns all internal H/V edges of a 5n×5n grid,
    plus the bottom/right boundary, but *without* the top boundary.
    """
    edges = set()

    # 1) internal H and V edges for r=0..5n-1, c=0..5n-1
    for r in range(5*n):
        for c in range(5*n):
            edges.add(((r, c), 'H'))
            edges.add(((r, c), 'V'))

    # 2) right boundary (vertical edges at c=5n)
    for r in range(5*n):
        edges.add(((r, 5*n), 'V'))

    # 3) bottom boundary (horizontal edges at r=5n)
    for c in range(5*n):
        edges.add(((5*n, c), 'H'))


    return edges


def define_B_and_C(n):
    all_edges = get_edges(n)

    # --- C: the central n×n square at rows [2n..3n], cols [2n..3n] ---
    C = set()
    for r in range(2*n, 3*n):
        for c in range(2*n, 3*n):
            C.add(((r, c), 'H'))
            C.add(((r, c), 'V'))
    for c in range(2*n, 3*n):
        C.remove(((2*n , c), 'H'))
    for r in range(2*n, 3*n):
        C.remove(((r, 2*n), 'V'))

    # --- B: the 3n×3n block from rows [n..4n], cols [n..4n], *minus* the C part ---
    B = set()
    for r in range(n, 4*n):
        for c in range(n, 4*n):
            B.add(((r, c), 'H'))
            B.add(((r, c), 'V'))
    for c in range(n, 4*n):
        B.remove(((n, c), 'H'))
        B.remove(((c, n), 'V'))
    B -= C

    # --- A: everything else in the 5n×5n plaquette ---
    A = all_edges - B - C

    return A, B, C


def plot_regions(n):
    import matplotlib.pyplot as plt

    A, B, C = define_B_and_C(n)

    def draw(edges, color, α=0.5):
        for (r, c), t in edges:
            if t == 'H':
                xs, ys = [c, c+1], [r, r]
            else:
                xs, ys = [c, c], [r, r+1]
            plt.plot(xs, ys, color=color, lw=2, alpha=α)

    plt.figure(figsize=(7,7))
    draw(A, 'blue',  0.7)
    draw(B, 'green', 0.7)
    draw(C, 'red',   0.7)
    plt.axis('equal')
    plt.axis('off')
    plt.show()


def boundary_T_tensor(p):
    return jnp.sqrt(jnp.array([1 - p, p]))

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

def inner_edge_tensor(m, p):
    Q = incomplete_Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'ijk, ja->iak'

    return jnp.einsum(einsum_str, Q, T)

def inner_edge_corner_tensor(m, p):
    Q = Q_tensor(m)
    T = T_tensor(p)
    einsum_str = 'hijk, ia, jb->habk'
    return jnp.einsum(einsum_str, Q, T, T)


