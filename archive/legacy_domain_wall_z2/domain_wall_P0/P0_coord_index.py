import jax.numpy as jnp
from jax import vmap
# Main Plaquettes
def is_coord_valid_annulus_main(i, j, l, m):
    """Checks if coordinate (i, j) is within the MAIN annulus region (4-block definition)."""
    w = 2 * l + m
    # it’s in the w×w box but not in the central m×m hole
    return (0 <= i) & (i < w) & (0 <= j) & (j < w) & ~ (
            (l <= i) & (i < l + m) & (l <= j) & (j < l + m))

def coord_to_index_annulus_main(i, j, l, m):
    """
    Map (i, j) in the annulus of width w = 2*l + m
    to a 1D index, laying out three contiguous pieces:
      • left band       (block1):    size = l * w
      • middle rectangles (blocks 2&3): size = 2 * m * l
      • right band      (block4):    size = l * w
    """
    w = 2 * l + m

    # Determine block membership
    in_b1   = (i < l)                   # left band
    in_b_mid = (i >= l) & (i < l + m)  # both middle rectangles
    # block4 is the rest: (i >= l + m)

    # Compute block sizes and start offsets
    s1  = l * w
    s2  = s1 + 2 * m * l

    # Local indices within each piece
    idx1 = i * w + j
    # flatten j in the middle rectangles: shift right-side cols left by m
    j_flat = jnp.where(j < l, j, j - m)
    idx_mid = (i - l) * (2 * l) + j_flat
    idx4  = (i - (l + m)) * w + j

    # Piecewise selection of the final index
    return jnp.where(
        in_b1,
        idx1,
        jnp.where(
            in_b_mid,
            s1 + idx_mid,
            s2 + idx4
        )
    )



def index_to_coord_annulus_main(index, l, m):
    """Converts 1D MAIN annulus index to coordinate (i, j) (4-block definition)."""
    w = 2*l + m

    # Sizes and Limits (must match coord_to_index_annulus_main_v3)
    s1 = l * w
    s2 = 2 * m * l
    limit1 = s1
    limit2 = limit1 + s2

    # Conditions for which block the index falls into
    in_b1 = index < limit1
    in_b_mid = (index >= limit1) & (index < limit2)
    # in_b4 implied

    # Calculate coordinates relative to the start of each block
    # Block 1
    i1 = index // w; j1 = index % w
    # Block 2
    idx_rel2 = index - limit1
    i2 = l + idx_rel2 // (2*l)
    j_a = idx_rel2 % (2*l)
    j2 = jnp.where(j_a >= l, j_a + m, j_a)
    # Block 3
    idx_rel3 = index - limit2; i3 = l + m + idx_rel3 // w; j3 =  idx_rel3 % w

    # Select correct coordinates based on the block
    i = jnp.where(in_b1, i1, jnp.where(in_b_mid, i2,  i3))
    j = jnp.where(in_b1, j1, jnp.where(in_b_mid, j2,  j3))

    return i, j

# Middle and Corner Coordinates
def get_middle_and_corner_coords_annulus(l, m):
    # Middle Coords (M1, M2, M3, M4) - total 4m
    m1_i = jnp.full((m - 2,), l); m1_j = jnp.arange(l + 1, l + m - 1)
    m2_i = jnp.arange(l + 1, l + m - 1); m2_j = jnp.full((m - 2,), l)
    m3_i = jnp.arange(l + 1, l + m - 1); m3_j = jnp.full((m - 2,), l + m - 1)
    m4_i = jnp.full((m - 2,), l + m - 1); m4_j = jnp.arange(l + 1, l + m - 1)
    middle_coords_i = jnp.concatenate([m1_i, m2_i, m3_i, m4_i])
    middle_coords_j = jnp.concatenate([m1_j, m2_j, m3_j, m4_j])
    middle_coords = jnp.stack([middle_coords_i, middle_coords_j], axis=-1)

    # Corner Coords (C0, C1, C2, C3) - total 4
    corner_coords = jnp.array([
        [l, l ],
        [l, l + m - 1],
        [l + m - 1, l],
        [l + m - 1, l + m - 1]
    ])
    return middle_coords, corner_coords

# Unified Validity Check
def is_coord_valid_annulus_any(i, j, l, m, middle_coords, corner_coords):

    is_main = is_coord_valid_annulus_main(i, j, l, m)
    is_middle = jnp.any((middle_coords[:, 0] == i) & (middle_coords[:, 1] == j))
    is_corner = jnp.any((corner_coords[:, 0] == i) & (corner_coords[:, 1] == j))
    return is_main | is_middle | is_corner

# Mapping: Coordinate -> Global Index and Type
def get_global_index_and_type_from_coord_annulus(i, j, l, m, num_plaq_main, num_middle, middle_coords, corner_coords):
    offset_mid = num_plaq_main
    offset_cor = offset_mid + num_middle

    # Check Corner
    is_c0 = (i == corner_coords[0, 0]) & (j == corner_coords[0, 1])
    is_c1 = (i == corner_coords[1, 0]) & (j == corner_coords[1, 1])
    is_c2 = (i == corner_coords[2, 0]) & (j == corner_coords[2, 1])
    is_c3 = (i == corner_coords[3, 0]) & (j == corner_coords[3, 1])
    is_corner = is_c0 | is_c1 | is_c2 | is_c3
    corner_local_idx = jnp.where(is_c0, 0, jnp.where(is_c1, 1, jnp.where(is_c2, 2, 3)))
    corner_global_idx = offset_cor + corner_local_idx

    is_match_middle = (middle_coords[:, 0] == i) & (middle_coords[:, 1] == j)
    is_middle = jnp.any(is_match_middle)
    # argmax returns the index of the first True. If all are False, it returns 0.
    # We only use this value if is_middle is True.
    middle_local_idx = jnp.argmax(is_match_middle)
    middle_global_idx = offset_mid + middle_local_idx  # Calculate anyway, use conditionally below

    # Check Main
    is_main = is_coord_valid_annulus_main(i, j, l, m)
    main_global_idx = coord_to_index_annulus_main(i, j, l, m)

    # Determine final type and index
    final_type = jnp.where(is_corner, 2, jnp.where(is_middle, 1, 0))
    final_idx = jnp.where(is_corner, corner_global_idx,
                  jnp.where(is_middle, middle_global_idx, main_global_idx))

    is_any = is_corner | is_middle | is_main
    return jnp.where(is_any, final_idx, -1), jnp.where(is_any, final_type, -1)

# Mapping: Global Index -> Type and Local Index
def get_type_and_local_index_from_global_annulus(idx_global, num_plaq_main, num_middle):


    is_main = idx_global < num_plaq_main
    is_middle = (idx_global >= num_plaq_main) & (idx_global < num_plaq_main + num_middle)
    # is_corner implied

    type_ = jnp.where(is_main, 0, jnp.where(is_middle, 1, 2))
    local_idx = jnp.where(is_main, idx_global,
                  jnp.where(is_middle, idx_global - num_plaq_main,
                            idx_global - num_plaq_main - num_middle))
    return type_, local_idx

# Mapping: Global Index -> Coordinate
def get_coord_from_global_index_annulus(idx_g, l, m, num_plaq_main, num_middle, middle_coords, corner_coords):
    type_local, idx_local_local = get_type_and_local_index_from_global_annulus(idx_g, num_plaq_main, num_middle)
    # Case 0: Main
    i_main, j_main = index_to_coord_annulus_main(idx_local_local, l, m)
    # Case 1: Middle
    i_mid = middle_coords[idx_local_local, 0]
    j_mid = middle_coords[idx_local_local, 1]
    # Case 2: Corner
    i_cor = corner_coords[idx_local_local, 0]
    j_cor = corner_coords[idx_local_local, 1]
    # Combine
    i_final = jnp.where(type_local==0, i_main, jnp.where(type_local==1, i_mid, i_cor))
    j_final = jnp.where(type_local==0, j_main, jnp.where(type_local==1, j_mid, j_cor))
    return i_final, j_final

batch_get_coord_from_index_annulus = vmap(get_coord_from_global_index_annulus, in_axes=(0, None, None, None, None, None, None))