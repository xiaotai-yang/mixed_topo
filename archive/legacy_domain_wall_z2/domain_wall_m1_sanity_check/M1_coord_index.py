import jax.numpy as jnp
from jax import vmap

# --- Geometry Helper Functions (JIT compatible) ---
def is_coord_valid_B(i, j, n):
    """Checks if coordinate (i, j) is within the B region."""
    n = jnp.array(n, dtype=jnp.int32) # Ensure n is usable in comparisons
    i = jnp.array(i, dtype=jnp.int32)
    j = jnp.array(j, dtype=jnp.int32)

    # Block 1: (0 <= i < n, 0 <= j < 2*n)
    in_block1 = (i >= 0) & (i < n) & (j >= 0) & (j < 2*n)
    # Block 3: (n <= i < 2*n, n <= j < 2*n)
    in_block2 = (i >= n) & (i < 2*n) & (j >= n) & (j < 2*n)
    # Block 4: (2*n <= i < 3*n, 0 <= j < 2*n)
    in_block3 = (i >= 2*n) & (i < 3*n) & (j >= 0) & (j < 2*n)

    return in_block1 | in_block2 | in_block3

def coord_to_index_B(i, j, n):
    """Converts valid B-region coordinate (i, j) to 1D index (3-block definition)."""
    n = jnp.array(n, dtype=jnp.int32)
    i = jnp.array(i, dtype=jnp.int32)
    j = jnp.array(j, dtype=jnp.int32)
    n2 = 2 * n
    n_sq = n ** 2

    # Sizes of each block
    s1 = n  * n2
    s2 = n_sq
    # s5 = n * n2 # Not needed for offsets

    # Cumulative limits (start index of next block)
    limit1 = s1       # Start of block 2
    limit2 = limit1 + s2 # Start of block 3

    # Conditions for each block (must match is_coord_valid_B_5blocks)
    in_block1 = (i >= 0) & (i < n) & (j >= 0) & (j < n2)
    in_block2 = (i >= n) & (i < 2*n) & (j >= n) & (j < n2)
    # in_block5 is implied if not in others and valid

    # Calculate index relative to the start of each block
    idx1 = i * n2 + j                     # Relative index within block 1
    idx2 = limit1 + (i - n) * n + (j - n) # Relative index within block 2
    idx3 = limit2 + (i - 2*n) * n2 + j    # Relative index within block 3

    # Select the correct index based on the block
    index = jnp.where(in_block1, idx1, jnp.where(in_block2, idx2, idx3)) # Assume block 3 if not others

    return index


def index_to_coord_B(index, n):
    """Converts 1D index to B-region coordinate (i, j) (3-block definition)."""
    n = jnp.array(n, dtype=jnp.int32)
    index = jnp.array(index, dtype=jnp.int32)
    n2 = 2 * n
    n_sq = n * n

    # Sizes and Limits (must match coord_to_index_B_5blocks)
    s1 = n  * n2
    s2 = n_sq
    limit1 = s1
    limit2 = limit1 + s2

    # Conditions for which block the index falls into
    in_block1 = index < limit1
    in_block2 = (index >= limit1) & (index < limit2)
    # in_block5 is implied if index >= limit4

    # Calculate coordinates relative to the start of each block
    # Block 1
    i1 = index // n2
    j1 = index % n2
    # Block 2
    idx_rel2 = index - limit1
    i2 = n + idx_rel2 // n
    j2 = n + idx_rel2 % n
    # Block 3
    idx_rel3 = index - limit2
    i3 = 2*n + idx_rel3 // n2
    j3 = idx_rel3 % n2

    # Select correct coordinates based on the block
    i = jnp.where(in_block1, i1, jnp.where(in_block2, i2, i3)) # Assume block 3 if not others

    j = jnp.where(in_block1, j1, jnp.where(in_block2, j2, j3)) # Assume block 3 if not others

    return i, j

def is_coord_valid_AB_P0(i, j, n):
    """Checks if coordinate (i, j) is within the B region."""
    n = jnp.array(n, dtype=jnp.int32) # Ensure n is usable in comparisons
    i = jnp.array(i, dtype=jnp.int32)
    j = jnp.array(j, dtype=jnp.int32)

    in_block1 = (i >= 0) & (i < 2*n - 1) & (j >= 0) & (j < 3*n)
    in_block2 = (i == 2*n - 1) & (j >= n) & (j < 3*n)
    in_block3 = (i >= 2*n) & (i < 3*n) & (j >= n + 1) & (j < 3*n)
    in_block4 = (i == 3*n) & (j >= n) & (j < 3*n)
    in_block5 = (i >= 3*n+1) & (i < 5*n) & (j >= 0) & (j < 3*n)

    return in_block1 | in_block2 | in_block3 | in_block4 | in_block5

def is_coord_valid_AB_P0(i, j, n):
    n  = jnp.asarray(n, dtype=jnp.int32)
    i  = jnp.asarray(i, dtype=jnp.int32)
    j  = jnp.asarray(j, dtype=jnp.int32)
    n3 = 3 * n

    in_block1 = (i >= 0)    & (i < 2 * n) & (j >= 0) & (j < n3)
    in_block2 = (i >= 2*n)  & (i < 3 * n) & (j >= n) & (j < n3)
    in_block3 = (i >= 3*n)  & (i < 5 * n) & (j >= 0) & (j < n3)

    return in_block1 | in_block2 | in_block3

def coord_to_index_AB_P0(i, j, n):
    """
    Maps a *valid* (i,j) to a 1‑D index in [0, num_sites) for the 3‑block layout.
    """
    n  = jnp.asarray(n, dtype=jnp.int32)
    i  = jnp.asarray(i, dtype=jnp.int32)
    j  = jnp.asarray(j, dtype=jnp.int32)

    n3      = 3 * n          # width of blocks 1 & 3
    width2  = 2 * n          # width of block 2  (j ∈ [n, 3n))
    s1      = 2 * n * n3     # Block 1 size
    s2      = n * width2     # Block 2 size
    limit1  = s1             # start of block 2
    limit2  = s1 + s2        # start of block 3

    in_block1 = (i <  2 * n)
    in_block2 = (~in_block1) & (i < 3 * n)   # 2n ≤ i < 3n
    # otherwise it is in block 3

    idx1 = i * n3 + j
    idx2 = limit1 + (i - 2*n) * width2 + (j - n)
    idx3 = limit2 + (i - 3*n) * n3 + j

    return jnp.where(in_block1, idx1, jnp.where(in_block2, idx2, idx3))

def index_to_coord_AB_P0(index, n):
    """
    Inverse of `coord_to_index_AB_P0`.
    Works with scalar or vectorised `index`.
    """
    n      = jnp.asarray(n,     dtype=jnp.int32)
    index  = jnp.asarray(index, dtype=jnp.int32)

    n3     = 3 * n
    width2 = 2 * n
    s1     = 2 * n * n3          # Block 1
    s2     = n * width2          # Block 2
    limit1 = s1
    limit2 = s1 + s2

    in_block1 = index <  limit1
    in_block2 = (index >= limit1) & (index < limit2)
    # remaining indices belong to block 3

    # Block 1
    i1 = index // n3
    j1 = index %  n3

    # Block 2
    idx2 = index - limit1
    i2   = 2 * n + idx2 // width2
    j2   = n       + idx2 %  width2

    # Block 3
    idx3 = index - limit2
    i3   = 3 * n + idx3 // n3
    j3   = idx3 % n3

    i = jnp.where(in_block1, i1, jnp.where(in_block2, i2, i3))
    j = jnp.where(in_block1, j1, jnp.where(in_block2, j2, j3))

    return i, j

def is_coord_valid_AB(i, j, n):
    """Checks if coordinate (i, j) is within the AB MAIN plaquette region."""

    n3 = 3*n  # Width

    # Block A: (0 <= i < 2n-1, 0 <= j < 3n - 1)
    in_A = (i >= 0) & (i <= 2*n) & (j >= 0) & (j < n3)
    # Block B: (2n <= i < 3n, n <= j < 3n-1)
    in_B = (i > 2*n) & (i < 3*n-1) & (j >= n - 1) & (j < n3)
    # Block C: (i == 3n, n <= j < 3n-1) # Assuming i=3n was meant, not i=3n-1
    in_C = (i >= 3*n-1 ) & (i < 5*n) & (j >= 0) & (j < n3)

    return in_A | in_B | in_C

def coord_to_index_AB_main(i, j, n):
    """Converts valid AB MAIN coordinate (i, j) to 1D index (0 to num_plaq_main-1)."""

    n2 = 2*n
    n3 = 3*n # Width

    # Sizes of each block (derived from geometry)
    sA = n2 * n3
    sB = n * 2 * n
    # sE = (2*n_-1)*n3m1 # Not needed for offsets

    # Cumulative limits
    limitA = sA
    limitB = limitA + sB

    # Conditions for each block
    in_A = (i >= 0) & (i < 2*n) & (j >= 0) & (j < n3)
    in_B = (i >= 2*n) & (i < 3*n) & (j >= n) & (j < n3)
    # in_E implied

    # Index calculation
    idxA = i * n3 + j
    idxB = limitA + (i - (2*n)) * (2*n) + (j - n)
    idxC = limitB + (i - 3*n) * n3 + j

    index = jnp.where(in_A, idxA, jnp.where(in_B, idxB, idxC))

    return index

def index_to_coord_AB_main(index, n):
    """Converts 1D AB MAIN index to coordinate (i, j)."""

    n3 = 3*n
    n2 = 2*n

    # Sizes and Limits (must match coord_to_index)
    sA = n2 * n3
    sB = n * 2 * n
    limitA = sA
    limitB = limitA + sB

    # Conditions
    in_A = index < limitA
    in_B = (index >= limitA) & (index < limitB)
    # in_E implied

    # Coordinate calculation
    iA = index // n3
    jA = index % n3
    idx_relB = index - limitA
    iB = 2*n  + idx_relB // (2*n)
    jB = n + idx_relB % (2*n)
    idx_relC = index - limitB
    iC = 3*n + idx_relC // n3
    jC = idx_relC % n3

    i = jnp.where(in_A, iA, jnp.where(in_B, iB, iC))
    j = jnp.where(in_A, jA, jnp.where(in_B, jB, jC))

    return i, j

def get_global_index_from_coord(i, j, n, num_plaq_main, num_middle):
    """Given (i,j), find its global index and type (0=main, 1=middle, 2=corner)."""

    # Offsets
    offset_mid = num_plaq_main
    offset_cor = offset_mid + num_middle

    # 1. Check Corners first (most specific)
    is_c0 = (i == 2*n) & (j == n - 1)
    is_c1 = (i == 3*n - 1) & (j == n - 1)

    is_corner = is_c0 | is_c1
    corner_local_idx = jnp.where(is_c0, 0, jnp.where(is_c1, 1, 2))
    corner_global_idx = offset_cor + corner_local_idx

    # 2. Check Middle sections
    is_mid1 = (i == 2*n) & (j >= 0) & (j < n-1)
    mid1_local_idx = j
    mid1_global_idx = offset_mid + mid1_local_idx

    is_mid2 = (j == n -1) & (i >= 2*n + 1) & (i < 3*n - 1)
    mid2_local_idx = n - 1 + (i - (2*n + 1)) # Local index relative to start of middle array
    mid2_global_idx = offset_mid + mid2_local_idx

    is_mid3 = (i == 3*n - 1) & (j >= 0) & (j < n-1)
    mid3_local_idx = 2 * (n - 2) + 1 + (n - 2 - j) # Local index relative to start of middle array
    mid3_global_idx = offset_mid + mid3_local_idx

    is_middle = is_mid1 | is_mid2 | is_mid3
    middle_global_idx = jnp.where(is_mid1, mid1_global_idx,
                          jnp.where(is_mid2, mid2_global_idx, mid3_global_idx))

    main_global_idx = coord_to_index_AB_main(i, j, n) # Main index is 0-based

    final_idx = jnp.where(is_corner, corner_global_idx,
                  jnp.where(is_middle, middle_global_idx, main_global_idx))


    return final_idx

def get_type_and_local_index(idx_global, num_plaq_main, num_middle):
    """Given global index, find type (0,1,2) and local index within type."""

    is_main = idx_global < num_plaq_main
    is_middle = (idx_global >= num_plaq_main) & (idx_global < num_plaq_main + num_middle)
    # is_corner implied

    type_ = jnp.where(is_main, 0, jnp.where(is_middle, 1, 2))
    local_idx = jnp.where(is_main, idx_global,
                  jnp.where(is_middle, idx_global - num_plaq_main,
                            idx_global - num_plaq_main - num_middle))
    return type_, local_idx

def get_coord_from_global_index(n, idx_g, num_p_main, num_mid):
    type_local, idx_local = get_type_and_local_index(idx_g, num_p_main, num_mid)
    #print(type_local)
    # Case 0: Main
    i_main, j_main = index_to_coord_AB_main(idx_local, n)
    # Case 1: Middle
    # Need to map local middle index back to i,j based on the 3 sections
    mid_lim1 = n - 1
    mid_lim2 = mid_lim1 + (n - 2)
    is_m1 = idx_local < mid_lim1
    is_m2 = (idx_local >= mid_lim1) & (idx_local < mid_lim2)
    # is_m3 implied
    i_m1 = 2*n ; j_m1 = idx_local
    i_m2 = 2*n + 1 + (idx_local - mid_lim1); j_m2 = n - 1
    i_m3 = 3*n - 1; j_m3 = n - 2 - (idx_local - mid_lim2)
    i_mid = jnp.where(is_m1, i_m1, jnp.where(is_m2, i_m2, i_m3))
    j_mid = jnp.where(is_m1, j_m1, jnp.where(is_m2, j_m2, j_m3))
    # Case 2: Corner
    i_cor = jnp.where(idx_local == 0, 2*n, 3*n - 1)
    j_cor = n - 1
    # Combine
    i_final = jnp.where(type_local==0, i_main, jnp.where(type_local==1, i_mid, i_cor))
    j_final = jnp.where(type_local==0, j_main, jnp.where(type_local==1, j_mid, j_cor))
    return i_final, j_final

batch_index_to_coord_B = vmap(index_to_coord_B, in_axes=(0, None))
batch_index_to_coord_AB = vmap(get_coord_from_global_index, in_axes=(None, 0, None, None))
batch_index_to_coord_AB_P0 = vmap(index_to_coord_AB_P0, in_axes=(0, None))