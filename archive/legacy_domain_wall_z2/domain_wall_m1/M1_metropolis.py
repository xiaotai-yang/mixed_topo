from M1_tensor_contraction import *
from M1_prob import *
from jax.random import PRNGKey, split, uniform, randint, bernoulli
from jax import vmap
from M1_coord_index import *
def bulk_single_flip(config, tensor, key, x_dim, y_dim, templates):
    """Proposes a single site flip."""
    key, k1, k2 = split(key, 3)
    x_ = randint(k1, (), 0, x_dim)
    y_ = randint(k2, (), 0, y_dim)

    m_new = 1 - config[x_, y_]
    config_p = config.at[x_, y_].set(m_new)
    tensor_p = tensor.at[x_, y_].set(templates[m_new]) # Use templates
    return config_p, tensor_p, key

def bulk_pair_flip(config, tensor, key, x_dim, y_dim, templates):
    """Proposes a pair flip on adjacent sites, handling boundaries."""
    key, k1, k2, k_dir = split(key, 4)

    # 1. Choose the first site
    x1 = randint(k1, (), 0, x_dim)
    y1 = randint(k2, (), 0, y_dim)

    # 2. Choose a random direction (0: up, 1: down, 2: left, 3: right)
    direction = randint(k_dir, (), 0, 4)

    # 3. Calculate potential second site coordinates
    dx = jnp.array([-1, 1, 0, 0]) # Corresponds to directions
    dy = jnp.array([0, 0, -1, 1]) # Corresponds to directions

    def loop_condition(state):
        # Continue looping as long as is_valid is False
        _, _, _, is_valid = state
        return jnp.logical_not(is_valid)

    def loop_body(state):
        # Try one random direction to find a valid neighbor
        current_key, _, _, _ = state  # Unpack current key
        key_next, k_dir = split(current_key)  # Split key for this iteration

        # Choose a random direction
        direction = randint(k_dir, (), 0, 4)

        # Calculate potential second site coordinates based on fixed x1, y1
        x2_pot = x1 + dx[direction]
        y2_pot = y1 + dy[direction]

        # Check boundary conditions
        is_x_valid = (x2_pot >= 0) & (x2_pot < x_dim)
        is_y_valid = (y2_pot >= 0) & (y2_pot < y_dim)
        is_neighbor_valid = is_x_valid & is_y_valid

        return (key_next, x2_pot, y2_pot, is_neighbor_valid)

    # --- Execute the loop ---
    # This loop will run until loop_condition(state) is False,
    # which happens when the is_valid flag in the state becomes True.
    init_state = (key, x1, y1, False)  # key, x1, y1, is_valid flag
    final_state = lax.while_loop(loop_condition, loop_body, init_state)
    key, x2, y2, _ = final_state
    # 6. Flip both sites (or potentially the same site twice if neighbor was invalid)
    m1_new = 1 - config[x1, y1]
    m2_new = 1 - config[x2, y2] # Get state *before* potential first flip

    config_p = config.at[x1, y1].set(m1_new).at[x2, y2].set(m2_new)
    tensor_p = tensor.at[x1, y1].set(templates[m1_new]).at[x2, y2].set(templates[m2_new])

    return config_p, tensor_p, key

@partial(jax.jit, static_argnums=(0, 1, 3, 5, 6))
def metropolis_bulk_step(x, y, p, num_samples, key, strs_ini, strs_column):
    """
    Perform num_samples Metropolis updates on plaq_dict.

    Args:
      x, y           : system size
      p             : model parameter
      batch         : batch_size
      num_samples   : how many proposed flips to attempt
    """
    w_list = []
    key, key_h, key_v = split(key, 3)

    # 1. Generate active states for all potential edges

    h_active = bernoulli(key_h, p, (x - 1, y ))
    v_active = bernoulli(key_v, p, (x, y - 1))
    h_padded = jnp.pad(h_active, ((1, 1), (0, 0)))
    v_padded = jnp.pad(v_active, ((0, 0), (1, 1)))
    config_init = h_padded[:-1, :] + h_padded[1:, :] + v_padded[:, :-1] + v_padded[:, 1:]

    # 2) build the two “templates” for m=0 or m=1
    T0 = full_tensor(0, p)  # shape (2,2,2,2)
    T1 = full_tensor(1, p)  # shape (2,2,2,2)
    # 3) stack them along a new “m” axis:
    templates = jnp.stack([T0, T1], axis=0)
    # 4) index into that template with your random mask:
    tensor_init = templates[config_init]
    # → shape (x, y, 2,2,2,2)

    log_Pr_ini = log_Pr_bulk_func(x, y, p, tensor_init, strs_ini, strs_column)
    w_list.append(log_Pr_ini)

    def scan_step(carry, step_index):
        config, tensor, key, log_Pr0, acc_rate = carry
        is_single_step = (step_index % 10 == 0)

        # --- Propose state ---
        # Prepare arguments for proposal functions
        prop_args = (config, tensor, key, x, y, templates)

        # Use lax.cond to choose proposal function
        # Note: Both branches of lax.cond must return the same pytree structure.
        # We extract the key separately after the cond.
        config_p, tensor_p, key_after_prop = lax.cond(
            is_single_step,
            bulk_single_flip,
            bulk_pair_flip,
            *prop_args  # Pass arguments expanded
        )
        key = key_after_prop  # Update key

        # 2) evaluate the new probability
        log_Pr = log_Pr_bulk_func(x, y, p, tensor_p, strs_ini, strs_column)

        # 3) accept/reject
        key, k3 = split(key)
        log_ratio = log_Pr - log_Pr0
        accept_prob = jnp.exp(jnp.minimum(0.0, log_ratio))
        accept = uniform(k3, ()) < accept_prob
        config = jnp.where(accept, config_p, config)
        tensor = jnp.where(accept, tensor_p, tensor)
        log_Pr_ = jnp.where(accept, log_Pr, log_Pr0)
        acc_rate += accept/num_samples
        # emit the same Pr0 every step (or you could emit jnp.log(Pr) if you prefer)
        return (config, tensor, key, log_Pr_, acc_rate), log_Pr0

    # dummy xs with length=num_samples
    xs = jnp.arange(num_samples)

    # initial carry
    init_carry = (config_init, tensor_init, key, log_Pr_ini, 0.)

    # scan over num_samples steps
    (config_final, tensor_final, key_final, log_Pr_final, final_acc_rate), w_list = lax.scan(
        scan_step,
        init_carry,
        xs
    )
    return w_list, key, final_acc_rate

def is_coord_valid_AB(i, j, n):
    """Checks if coordinate (i, j) is within the AB MAIN plaquette region."""

    n3m1 = 3*n - 1 # Width

    # Block A: (0 <= i < 2n-1, 0 <= j < 3n - 1)
    in_A = (i >= 0) & (i < 2*n) & (j >= 0) & (j < n3m1)
    # Block B: (2n <= i < 3n, n <= j < 3n-1)
    in_B = (i >= 2*n) & (i < 3*n) & (j >= n - 1) & (j < n3m1)
    # Block C: (i == 3n, n <= j < 3n-1) # Assuming i=3n was meant, not i=3n-1
    in_C = (i >= 3*n ) & (i < 5*n) & (j >= 0) & (j < n3m1)

    return in_A | in_B | in_C

def coord_to_index_AB_main(i, j, n):
    """Converts valid AB MAIN coordinate (i, j) to 1D index (0 to num_plaq_main-1)."""

    n2m1 = 2*n - 1
    n3m1 = 3*n - 1 # Width

    # Sizes of each block (derived from geometry)
    sA = n2m1 * n3m1
    sB = 2*n
    sC = n * (2*n - 1)
    sD = 2*n
    # sE = (2*n_-1)*n3m1 # Not needed for offsets

    # Cumulative limits
    limitA = sA
    limitB = limitA + sB
    limitC = limitB + sC
    limitD = limitC + sD

    # Conditions for each block
    in_A = (i >= 0) & (i < 2*n- 1) & (j >= 0) & (j < n3m1)
    in_B = (i == 2*n - 1) & (j >= n-1) & (j < n3m1)
    in_C = (i >= 2*n) & (i < 3*n) & (j >= n) & (j < n3m1)
    in_D = (i == 3*n) & (j >= n-1) & (j < n3m1)
    # in_E implied

    # Index calculation
    idxA = i * n3m1 + j
    idxB = limitA + (j - n + 1)
    idxC = limitB + (i - 2*n) * (2*n - 1) + (j - n)
    idxD = limitC + (j - n + 1)
    idxE = limitD + (i - (3*n + 1)) * n3m1 + j

    index = jnp.where(in_A, idxA,
            jnp.where(in_B, idxB,
            jnp.where(in_C, idxC,
            jnp.where(in_D, idxD,
                      idxE))))
    return index

def index_to_coord_AB_main(index, n):
    """Converts 1D AB MAIN index to coordinate (i, j)."""

    n3m1 = 3*n - 1
    n2m1 = 2*n - 1

    # Sizes and Limits (must match coord_to_index)
    sA = n2m1 * n3m1
    sB = n2m1
    sC = n * n2m1
    sD = n2m1
    limitA = sA
    limitB = limitA + sB
    limitC = limitB + sC
    limitD = limitC + sD

    # Conditions
    in_A = index < limitA
    in_B = (index >= limitA) & (index < limitB)
    in_C = (index >= limitB) & (index < limitC)
    in_D = (index >= limitC) & (index < limitD)
    # in_E implied

    # Coordinate calculation
    iA = index // n3m1
    jA = index % n3m1
    idx_relB = index - limitA
    iB = 2*n - 1
    jB = n - 1 + idx_relB
    idx_relC = index - limitB
    iC = 2*n + idx_relC // n2m1
    jC = n + idx_relC % n2m1
    idx_relD = index - limitC
    iD = 3*n
    jD = n - 1 + idx_relD
    idx_relE = index - limitD
    iE = 3*n + 1 + idx_relE // n3m1
    jE = idx_relE % n3m1

    i = jnp.where(in_A, iA, jnp.where(in_B, iB, jnp.where(in_C, iC, jnp.where(in_D, iD, iE))))
    j = jnp.where(in_A, jA, jnp.where(in_B, jB, jnp.where(in_C, jC, jnp.where(in_D, jD, jE))))

    return i, j

def single_flip_AB(config, tensor, t_middle, t_corner, key, n,
                           num_plaq_main, num_middle, # Sizes
                           main_templates, mid_templates, corner_templates): # Templates
    """Proposes a single flip for main, middle, or corner based on index."""
    num_plaq_total = num_plaq_main + num_middle + 4
    key, k_idx = split(key)
    idx_global = randint(k_idx, (), 0, num_plaq_total)

    # Determine which type of tensor and its local index
    is_main = idx_global < num_plaq_main
    is_middle = (idx_global >= num_plaq_main) & (idx_global < num_plaq_main + num_middle)
    # is_corner is implied otherwise

    idx_local = jnp.where(is_main, idx_global,
                  jnp.where(is_middle, idx_global - num_plaq_main,
                            idx_global - num_plaq_main - num_middle))

    # Get the new state value
    m_new = 1 - config[idx_global]
    config_p = config.at[idx_global].set(m_new)

    # Update the corresponding tensor array
    tensor_p = jnp.where(is_main,
                         tensor.at[idx_local].set(main_templates[m_new]),
                         tensor)
    middle_p = jnp.where(is_middle,
                         t_middle.at[idx_local].set(mid_templates[m_new]),
                         t_middle)
    corner_p = jnp.where(jnp.logical_not(is_main | is_middle), # i.e., is_corner
                         t_corner.at[idx_local].set(corner_templates[m_new]),
                         t_corner)

    return config_p, tensor_p, middle_p, corner_p, key

def get_global_index_and_type_from_coord(i, j, n, num_plaq_main, num_middle):
    """Given (i,j), find its global index and type (0=main, 1=middle, 2=corner)."""

    # Offsets
    offset_mid = num_plaq_main
    offset_cor = offset_mid + num_middle

    # 1. Check Corners first (most specific)
    is_c0 = (i == 2*n - 1) & (j == n -2)
    is_c1 = (i == 2*n) & (j == n - 1)
    is_c2 = (i == 3*n - 1) & (j == n - 1)
    is_c3 = (i == 3 * n) & (j == n - 2)

    is_corner = is_c0 | is_c1 | is_c2 | is_c3
    corner_local_idx = jnp.where(is_c0, 0, jnp.where(is_c1, 1, jnp.where(is_c2, 2, 3)))
    corner_global_idx = offset_cor + corner_local_idx

    # 2. Check Middle sections
    is_mid1 = (i == 2*n - 1) & (j >= 0) & (j < n-2)
    mid1_local_idx = j
    mid1_global_idx = offset_mid + mid1_local_idx

    is_mid2 = (j == n - 1) & (i >= 2*n + 1) & (i < 3*n - 1)
    mid2_local_idx = n - 2 + (i - (2*n + 1)) # Local index relative to start of middle array
    mid2_global_idx = offset_mid + mid2_local_idx

    is_mid3 = (i == 3*n) & (j >= 0) & (j < n-2)
    mid3_local_idx = 2 * (n - 2) + (n - 3 - j) # Local index relative to start of middle array
    mid3_global_idx = offset_mid + mid3_local_idx

    is_middle = is_mid1 | is_mid2 | is_mid3
    middle_global_idx = jnp.where(is_mid1, mid1_global_idx,
                          jnp.where(is_mid2, mid2_global_idx, mid3_global_idx))

    # 3. Check Main (if not corner or middle)
    is_main = jnp.logical_not(is_corner|is_middle) # Use the specific main checker
    main_global_idx = coord_to_index_AB_main(i, j, n) # Main index is 0-based

    # 4. Determine final type and index
    final_type = jnp.where(is_corner, 2, jnp.where(is_middle, 1, 0))
    final_idx = jnp.where(is_corner, corner_global_idx,
                  jnp.where(is_middle, middle_global_idx, main_global_idx))

    # Return -1 type if not found (shouldn't happen if coord is valid)
    is_any = is_corner | is_middle | is_main
    # Raise error
    return final_idx, final_type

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

    #   Get its coordinates (need inverse mapping based on type)
    #    We need a unified index -> coord mapping function
    #    Let's define it inline for now (or create a helper)
def get_coord_from_global_index(n, idx_g, num_p_main, num_mid):
    type_local, idx_local = get_type_and_local_index(idx_g, num_p_main, num_mid)
    # Case 0: Main
    i_main, j_main = index_to_coord_AB_main(idx_local, n)
    # Case 1: Middle
    # Need to map local middle index back to i,j based on the 3 sections
    mid_lim1 = n-2
    mid_lim2 = mid_lim1 + (n - 2)
    is_m1 = idx_local < mid_lim1
    is_m2 = (idx_local >= mid_lim1) & (idx_local < mid_lim2)
    # is_m3 implied
    i_m1 = 2*n - 1; j_m1 = idx_local
    i_m2 = 2*n + 1 + (idx_local - mid_lim1); j_m2 = n - 1
    i_m3 = 3*n; j_m3 = n - 3 - (idx_local - mid_lim2)
    i_mid = jnp.where(is_m1, i_m1, jnp.where(is_m2, i_m2, i_m3))
    j_mid = jnp.where(is_m1, j_m1, jnp.where(is_m2, j_m2, j_m3))
    # Case 2: Corner
    i_cor = jnp.where(idx_local == 0, 2*n - 1, jnp.where(idx_local == 1, 2*n, jnp.where(idx_local == 2, 3*n - 1, 3*n)))
    j_cor = jnp.where(idx_local == 0, n - 2, jnp.where(idx_local == 1, n - 1, jnp.where(idx_local == 2, n - 1, n - 2)))
    # Combine
    i_final = jnp.where(type_local==0, i_main, jnp.where(type_local==1, i_mid, i_cor))
    j_final = jnp.where(type_local==0, j_main, jnp.where(type_local==1, j_mid, j_cor))
    return i_final, j_final


def pair_flip_AB(config, tensor, t_middle, t_corner, key, n,
                                 num_plaq_main, num_middle,
                                 main_templates, mid_templates, corner_templates):
    """Proposes a pair flip between spatially adjacent plaquettes of any type."""
    num_plaq_total = num_plaq_main + num_middle + 4
    dx = jnp.array([-1, 1, 0, 0], dtype=jnp.int32)
    dy = jnp.array([0, 0, -1, 1], dtype=jnp.int32)

    # 1. Choose first plaquette (global index)
    key, k_idx1 = split(key)
    idx1_global = randint(k_idx1, (), 0, num_plaq_total, dtype=jnp.int32)

    # 2. Get its type and local index
    type1, idx1_local = get_type_and_local_index(idx1_global, num_plaq_main, num_middle)
    i1, j1 = get_coord_from_global_index(n, idx1_global, num_plaq_main, num_middle)

    # 4. Find valid spatial neighbor using while_loop
    init_state = (key, -1, -1, False) # key, dummy i2, dummy j2, is_valid

    def loop_condition_spatial(state):
        return jnp.logical_not(state[3])

    def loop_body_spatial(state):
        current_key, _, _, _ = state
        key_next, k_dir = split(current_key)
        direction = randint(k_dir, (), 0, 4)
        i2_pot = i1 + dx[direction]
        j2_pot = j1 + dy[direction]
        # Use the unified validity check
        is_neighbor_coord_valid = is_coord_valid_AB(i2_pot, j2_pot, n)
        # Return potential coords, validity flag, and next key
        return (key_next, i2_pot, j2_pot, is_neighbor_coord_valid)

    final_state = lax.while_loop(loop_condition_spatial, loop_body_spatial, init_state)
    key_after_loop, i2, j2, _ = final_state # i2, j2 are valid coordinates

    # 5. Get global index and type for the neighbor (i2, j2)
    idx2_global, type2 = get_global_index_and_type_from_coord(i2, j2, n, num_plaq_main, num_middle)

    # 6. Get local index for neighbor
    _, idx2_local = get_type_and_local_index(idx2_global, num_plaq_main, num_middle)

    # 7. Perform the flips
    m1_new = 1 - config[idx1_global]
    m2_new = 1 - config[idx2_global]
    config_p = config.at[idx1_global].set(m1_new).at[idx2_global].set(m2_new)

    # Update tensor arrays based on types
    tensor_p = jnp.where(type1==0, tensor.at[idx1_local].set(main_templates[m1_new]), tensor)
    tensor_p = jnp.where(type2==0, tensor_p.at[idx2_local].set(main_templates[m2_new]), tensor_p)

    middle_p = jnp.where(type1==1, t_middle.at[idx1_local].set(mid_templates[m1_new]), t_middle)
    middle_p = jnp.where(type2==1, middle_p.at[idx2_local].set(mid_templates[m2_new]), middle_p)

    corner_p = jnp.where(type1==2, t_corner.at[idx1_local].set(corner_templates[m1_new]), t_corner)
    corner_p = jnp.where(type2==2, corner_p.at[idx2_local].set(corner_templates[m2_new]), corner_p)

    return config_p, tensor_p, middle_p, corner_p, key_after_loop

@partial(jax.jit, static_argnums=(0, 2, 4, 5, 6, 7, 8, 9, 10))
def metropolis_AB_step(n,
                       p,
                       num_samples,
                       key,
                       str_ini,
                       str_col,
                       str_shrink,
                       str_AB_col_ini,
                       str_AB_col,
                       str_AB_col_end,
                       str_expand):
    # total number of “main” plaquettes
    num_plaq_main = 15*n**2 - 5*n - n*(n+2) + 2
    num_middle = 3 * (n - 2)
    num_corner = 4
    key, sub = split(key)
    config_init = bernoulli(sub, p, (num_plaq_main+num_middle+4 , )).astype(jnp.int32)

    # 2) build tensor_init by indexing full_tensor(0,p) vs full_tensor(1,p)
    T0 = full_tensor(0, p)
    T1 = full_tensor(1, p)
    main_templates = jnp.stack([T0, T1], axis=0)  # shape (2, 2,2,2,2)
    tensor_init = main_templates[config_init[:-(num_middle+4)]]  # shape (num_plaq, 2,2,2,2)

    # 3) build t_middle_init so only its [0] slice is random
    IE0 = inner_edge_tensor(0, p)
    IE1 = inner_edge_tensor(1, p)
    mid_templates = jnp.stack([IE0, IE1], axis=0)  # shape (2,2,2)
    t_middle_init = mid_templates[config_init[-(num_middle+4):-4]]

    #Final four four-leg corner tensor
    C0 = inner_edge_corner_tensor(0, p)
    C1 = inner_edge_corner_tensor(1, p)
    corner_templates = jnp.stack([C0, C1], axis=0)
    t_corner_init  =  corner_templates[config_init[-4:]]

    # Initial log probability
    log_Pr0 = log_Pr_AB_func(n, p, tensor_init, t_middle_init, t_corner_init,
                             str_ini, str_col, str_shrink, str_AB_col_ini,
                             str_AB_col, str_AB_col_end, str_expand)

    # 2) one scan‐step of Metropolis
    def scan_step(carry, step):
        config, tensor, t_middle, t_corner ,log_Pr_prev, key, acc_rate = carry
        is_single_step = (step % 10 == 0)

        # split RNG
        key, k1, k2, k3 = split(key, 4)

        args = (config, tensor, t_middle, t_corner, key, n,
                                 num_plaq_main, num_middle,
                                 main_templates, mid_templates, corner_templates)

        config_p, tensor_p, middle_p, corner_p, key = lax.cond(
            is_single_step,
            # --- Single Flip Branch ---
            lambda args: single_flip_AB(*args),
            # --- Pair Flip Branch ---
            lambda args: pair_flip_AB(*args),
            # --- Arguments ---
           args
        )

        # --- Compute proposed probability ---
        log_Pr_prop = log_Pr_AB_func(n, p, tensor_p, middle_p, corner_p,
                                     str_ini, str_col, str_shrink, str_AB_col_ini,
                                     str_AB_col, str_AB_col_end, str_expand)

        # Metropolis accept/reject
        key, k2 = split(key)
        log_ratio = log_Pr_prop - log_Pr_prev
        accept_prob = jnp.exp(jnp.minimum(0.0, log_ratio))
        accept = uniform(k2, ()) < accept_prob
        config_new  = jnp.where(accept, config_p,  config)
        tensor_new  = jnp.where(accept, tensor_p,  tensor)
        middle_new  = jnp.where(accept, middle_p,  t_middle)
        corner_new  = jnp.where(accept, corner_p,  t_corner)
        log_Pr_new  = jnp.where(accept, log_Pr_prop, log_Pr_prev)
        acc_rate += accept/num_samples
        # emit log-prob of the *old* state (or you could use Pr_new)
        return (config_new, tensor_new, middle_new, corner_new, log_Pr_new, key, acc_rate), log_Pr_new

    # dummy xs to run exactly num_samples steps
    xs = jnp.arange(num_samples)

    # run the scan
    init_carry = (config_init, tensor_init, t_middle_init, t_corner_init, log_Pr0, key, 0.)
    (config_final,
     tensor_final,
     t_middle_final,
     t_corner_final,
     Pr_final,
     key_final, final_acc_rate), w_list = lax.scan(scan_step, init_carry, xs)

    return w_list, key_final, final_acc_rate


def pair_flip_B(config, tensor, key, n, num_plaq, templates):
    """
    Proposes a pair flip within the B region (5-block V2 definition),
    ensuring a valid neighbor. Uses coordinate mapping.
    """
    dx = jnp.array([-1, 1, 0, 0], dtype=jnp.int32)
    dy = jnp.array([0, 0, -1, 1], dtype=jnp.int32)

    key, k_idx1 = split(key)
    index1 = randint(k_idx1, (), 0, num_plaq, dtype=jnp.int32) # num_plaq uses the new value

    # Use the V2 version for mapping
    i1, j1 = index_to_coord_B(index1, n)

    init_state = (key, -1, False) # key, dummy index2, is_valid flag

    def loop_condition(state):
        _, _, is_valid = state
        return jnp.logical_not(is_valid)

    def loop_body(state):
        current_key, _, _ = state
        key_next, k_dir = split(current_key)
        direction = randint(k_dir, (), 0, 4)
        i2_pot = i1 + dx[direction]
        j2_pot = j1 + dy[direction]

        # Use the V2 version for checking validity
        is_neighbor_coord_valid = is_coord_valid_B(i2_pot, j2_pot, n)

        # Use the V2 version for coordinate -> index conversion
        index2_pot = coord_to_index_B(i2_pot, j2_pot, n)
        final_index2 = jnp.where(is_neighbor_coord_valid, index2_pot, -1)

        return (key_next, final_index2, is_neighbor_coord_valid)

    final_state = lax.while_loop(loop_condition, loop_body, init_state)
    key_after_loop, index2, _ = final_state

    m1_new = 1 - config[index1]
    m2_new = 1 - config[index2]
    config_p = config.at[index1].set(m1_new).at[index2].set(m2_new)
    tensor_p = tensor.at[index1].set(templates[m1_new]).at[index2].set(templates[m2_new])

    return config_p, tensor_p, key_after_loop

def single_flip_B(config, tensor, key, n, num_plaq, templates):
    """Proposes a single site flip."""
    key, k1 = split(key)
    x_ = randint(k1, (), 0, num_plaq)
    m_new = 1 - config[x_]
    config_p = config.at[x_].set(m_new)
    tensor_p = tensor.at[x_].set(templates[m_new])  # Use templates

    return config_p, tensor_p, key

def sampling_B(n, p, key, str_ini, str_col, str_shrink_B, str_B_col_ini, str_B_col,  str_B_col_end, str_expand_B):
    num_plaq = 2 * (2 * n - 1) * (n - 1) + (n + 2) * (n - 1) + 2
    # 2) build the two “templates” for m=0 or m=1
    T0 = full_tensor(0, p)  # shape (2,2,2,2)
    T1 = full_tensor(1, p)  # shape (2,2,2,2)
    # 3) stack them along a new “m” axis:
    templates = jnp.stack([T0, T1], axis=0)

    key, key_h, key_v, key_rest = split(key, 4)
    h_active = jnp.pad(bernoulli(key_h, p, (3*n - 1, 2*n - 1)), ((1, 1), (0, 0)))
    v_active = jnp.pad(bernoulli(key_v, p, (3*n , 2*n - 2)), ((0, 0), (1, 1)))
    plaq_active = (h_active[1:, :] + h_active[:-1, :] + v_active[:, 1:] + v_active[:, :-1]) %2

    plaq_index = jnp.arange(num_plaq)
    plaq_coord = batch_index_to_coord_B(plaq_index, n)
    config_init = plaq_active[plaq_coord[:, 0], plaq_coord[:, 1]]
    tensor_init = templates[config_init]

    return log_Pr_B_func(n, p,
                    tensor_init,
                    str_ini, str_col,
                    str_shrink_B,
                    str_B_col_ini, str_B_col,
                    str_B_col_end, str_expand_B)


@partial(jax.jit, static_argnums=(0, 2, 4, 5, 6, 7, 8, 9, 10))
def metropolis_B_step(n,
                      p,
                      num_samples,
                      key,
                      str_ini,
                      str_col,
                      str_shrink_B,
                      str_B_col_ini,
                      str_B_col,
                      str_B_col_end,
                      str_expand_B):
    # total number of plaquettes
    key, sub = split(key)
    num_plaq = 2*(2*n-1)*(n-1) + (n+2)*(n-1) + 2
    config_init = bernoulli(sub, p, (num_plaq, )).astype(jnp.int32)
    # 2) build the two “templates” for m=0 or m=1
    T0 = full_tensor(0, p)  # shape (2,2,2,2)
    T1 = full_tensor(1, p)  # shape (2,2,2,2)
    # 3) stack them along a new “m” axis:
    templates = jnp.stack([T0, T1], axis=0)
    # 4) index into that template with your random mask:
    tensor_init = templates[config_init]

    log_Pr0 = log_Pr_B_func(n, p,
                    tensor_init,
                    str_ini, str_col,
                    str_shrink_B,
                    str_B_col_ini, str_B_col,
                    str_B_col_end, str_expand_B)

    # 2) one Metropolis step
    def scan_step(carry, step_index):
        config, tensor, log_Pr_prev, key, acc_rate = carry
        is_single_step = (step_index % 10 == 0)

        args = (config, tensor, key, n, num_plaq, templates)
        config_p, tensor_p, key = lax.cond(
            is_single_step,
            lambda args: single_flip_B(*args),
            lambda args: pair_flip_B(*args),  # Use new pair func
            args
        )

        # compute proposed weight
        log_Pr_prop = log_Pr_B_func(n, p,
                            tensor_p,
                            str_ini, str_col,
                            str_shrink_B,
                            str_B_col_ini, str_B_col,
                            str_B_col_end, str_expand_B)
        key, k2 = split(key)
        # accept/reject
        log_ratio = log_Pr_prop - log_Pr_prev
        accept_prob = jnp.exp(jnp.minimum(0.0, log_ratio))
        accept = uniform(k2, ()) < accept_prob
        config_new  = jnp.where(accept, config_p,  config)
        tensor_new  = jnp.where(accept, tensor_p,  tensor)
        log_Pr_new  = jnp.where(accept, log_Pr_prop,  log_Pr_prev)
        acc_rate    = acc_rate + accept/num_samples
        # emit log Pr_prev
        return (config_new, tensor_new, log_Pr_new, key, acc_rate), log_Pr_prev

    # dummy scan‐axis of length num_samples
    xs = jnp.arange(num_samples)

    # run the scan
    init_carry = (config_init, tensor_init, log_Pr0, key, 0.)
    (_, _, _, key_final, acc_rate), w_list = lax.scan(scan_step, init_carry, xs)

    return w_list, key_final, acc_rate


# 1) batch Metropolis‐bulk
batch_metro_bulk = jax.jit(
    vmap(
        vmap(
            metropolis_bulk_step,
            in_axes=(None,   # x
                     None,   # y
                     None,   # p
                     None,   # num_samples
                     0,      # key    ← we vectorize over the key
                     None,   # strs_ini
                     None),  # strs_column
            out_axes=(0, 0, 0)
        ),
        in_axes=(None, None, 0, None, 0, None, None),
        out_axes=(0, 0, 0)
    ),
    static_argnums=(0,1,3,5,6)
)

# 2) batch Metropolis‐AB
batch_metro_AB = jax.jit(
    vmap(
        vmap(
            metropolis_AB_step,
            in_axes=(None,   # n
                 None,   # p
                 None,   # num_samples
                 0,      # key
                 None,   # str_ini
                 None,   # str_col
                 None,   # str_shrink
                 None,   # str_AB_col_ini
                 None,   # str_AB_col
                 None,   # str_AB_col_end
                 None),  # str_expand
            out_axes=(0, 0, 0)
            ),
        in_axes=(None, 0, None, 0, None, None, None, None, None, None, None),
        out_axes=(0, 0, 0)
        )
    ,
    static_argnums=(0,2,4,5,6,7,8,9,10)
)


# 3) batch Metropolis‐B
batch_metro_B = jax.jit(
    vmap(
        vmap(
            metropolis_B_step,
            in_axes=(None,   # n
                     None,   # p
                     None,   # num_samples
                     0,      # key
                     None,   # str_ini
                     None,   # str_col
                     None,   # str_shrink_B
                     None,   # str_B_col_ini
                     None,   # str_B_col
                     None,   # str_B_col_end
                     None),  # str_expand_B
            out_axes=(0, 0, 0)
        ),
        in_axes=(None, 0, None, 0, None, None, None, None, None, None, None),
        out_axes=(0, 0, 0)
    ),
    static_argnums=(0, 2, 4, 5, 6, 7, 8, 9, 10)
)
