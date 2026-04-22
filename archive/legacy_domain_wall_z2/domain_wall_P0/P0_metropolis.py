from P0_tensor_contraction import *
from P0_prob import *
from jax.random import PRNGKey, split, uniform, randint, bernoulli
from jax import vmap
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

    # 2. Calculate potential second site coordinates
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
    key, sub = split(key)
    config_init = bernoulli(sub, 4*p**3-4*p**2+2*p, (x, y)).astype(jnp.int32)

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

    def scan_step(carry, step):
        config, tensor, key, log_Pr0 = carry

        # split RNG for independent draws
        key, k1, k2, k3 = split(key, 4)
        is_single_step = (step % 10 == 0)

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
        accept = uniform(k3, ()) < jnp.exp(log_Pr / log_Pr0)
        config = jnp.where(accept, config_p, config)
        tensor = jnp.where(accept, tensor_p, tensor)
        log_Pr_ = jnp.where(accept, log_Pr, log_Pr0)
        # emit the same Pr0 every step (or you could emit jnp.log(Pr) if you prefer)
        return (config, tensor, key, log_Pr_), log_Pr0

    # dummy xs with length=num_samples
    xs = jnp.arange(num_samples)

    # initial carry
    init_carry = (config_init, tensor_init, key, log_Pr_ini)

    # scan over num_samples steps
    (config_final, tensor_final, key_final, Pr_final), w_list = lax.scan(
        scan_step,
        init_carry,
        xs
    )
    return w_list, key



def single_flip_annulus(config, tensor, t_middle, t_corner, key, l, m,
                                num_plaq_main, num_middle, num_corner, # Sizes
                                main_templates, mid_templates, corner_templates
                        ,middle_coords, corner_coords): # Templates
    num_plaq_total = num_plaq_main + num_middle + num_corner
    key, k_idx = split(key)
    idx_global = randint(k_idx, (), 0, num_plaq_total)
    type_, idx_local = get_type_and_local_index_from_global_annulus(idx_global, num_plaq_main, num_middle)
    m_new = 1 - config[idx_global]
    config_p = config.at[idx_global].set(m_new)
    tensor_p = jnp.where(type_==0, tensor.at[idx_local].set(main_templates[m_new]), tensor)
    middle_p = jnp.where(type_==1, t_middle.at[idx_local].set(mid_templates[m_new]), t_middle)
    corner_p = jnp.where(type_==2, t_corner.at[idx_local].set(corner_templates[m_new]), t_corner)
    return config_p, tensor_p, middle_p, corner_p, key


def pair_flip_annulus(config, tensor, t_middle, t_corner, key, l, m,
                                      num_plaq_main, num_middle, num_corner,  # Sizes
                                      main_templates, mid_templates, corner_templates,  # Templates
                                      middle_coords, corner_coords):  # Static coords
    num_plaq_total = num_plaq_main + num_middle + num_corner
    dx = jnp.array([-1, 1, 0, 0])
    dy = jnp.array([0, 0, -1, 1])

    key, k_idx1 = split(key)
    idx1_global = randint(k_idx1, (), 0, num_plaq_total)
    type1, idx1_local = get_type_and_local_index_from_global_annulus(idx1_global, num_plaq_main, num_middle)
    i1, j1 = get_coord_from_global_index_annulus(idx1_global, l, m, num_plaq_main, num_middle, middle_coords,
                                                 corner_coords)

    init_state = (key, -1, -1, False)  # key, dummy i2, dummy j2, is_valid

    def loop_condition_spatial(state): return jnp.logical_not(state[3])

    def loop_body_spatial(state):
        current_key, _, _, _ = state
        key_next, k_dir = split(current_key)
        direction = randint(k_dir, (), 0, 4)
        i2_pot = i1 + dx[direction]
        j2_pot = j1 + dy[direction]
        is_neighbor_coord_valid = is_coord_valid_annulus_any(i2_pot, j2_pot, l, m, middle_coords, corner_coords)
        return (key_next, i2_pot, j2_pot, is_neighbor_coord_valid)

    final_state = lax.while_loop(loop_condition_spatial, loop_body_spatial, init_state)
    key_after_loop, i2, j2, _ = final_state

    idx2_global, type2 = get_global_index_and_type_from_coord_annulus(i2, j2, l, m, num_plaq_main, num_middle,
                                                                      middle_coords, corner_coords)
    _, idx2_local = get_type_and_local_index_from_global_annulus(idx2_global, num_plaq_main, num_middle)

    m1_new = 1 - config[idx1_global]
    m2_new = 1 - config[idx2_global]
    config_p = config.at[idx1_global].set(m1_new).at[idx2_global].set(m2_new)

    tensor_p = jnp.where(type1 == 0, tensor.at[idx1_local].set(main_templates[m1_new]), tensor)
    tensor_p = jnp.where(type2 == 0, tensor_p.at[idx2_local].set(main_templates[m2_new]), tensor_p)
    middle_p = jnp.where(type1 == 1, t_middle.at[idx1_local].set(mid_templates[m1_new]), t_middle)
    middle_p = jnp.where(type2 == 1, middle_p.at[idx2_local].set(mid_templates[m2_new]), middle_p)
    corner_p = jnp.where(type1 == 2, t_corner.at[idx1_local].set(corner_templates[m1_new]), t_corner)
    corner_p = jnp.where(type2 == 2, corner_p.at[idx2_local].set(corner_templates[m2_new]), corner_p)

    return config_p, tensor_p, middle_p, corner_p, key_after_loop

@partial(jax.jit, static_argnums=[0, 1, 3, 5, 6, 7, 8, 9])
def metropolis_annulus_step(
                       m,
                       l,
                       p,
                       num_samples,
                       key,
                       str_ini,
                       str_col,
                       str_shrink,
                       str_ann_col,
                       str_expand):
    # total number of “main” plaquettes
    num_plaq = (2 * l + m) ** 2 - m ** 2
    num_middle = 4 * (m - 2)
    num_corner = 4
    num_plaq_total = num_plaq + num_middle + num_corner
    middle_coords, corner_coords = get_middle_and_corner_coords_annulus(l, m)

    key, sub = split(key)
    config_init = bernoulli(sub, 4*p**3-4*p**2+2*p, (num_plaq_total,)).astype(jnp.int32)

    # 2) build tensor_init by indexing full_tensor(0,p) vs full_tensor(1,p)
    T0 = full_tensor(0, p) ; T1 = full_tensor(1, p)
    main_templates = jnp.stack([T0, T1], axis=0)  # shape (2, 2,2,2,2)
    tensor_init = main_templates[config_init[:num_plaq]]  # shape (num_plaq, 2,2,2,2)

    # 3) build t_middle_init so only its [0] slice is random
    IE0 = inner_edge_tensor(0, p); IE1 = inner_edge_tensor(1, p)
    mid_templates = jnp.stack([IE0, IE1], axis=0)  # shape (2,2,2)
    t_middle_init = mid_templates[config_init[num_plaq:num_plaq+num_middle]]

    #Final four four-leg corner tensor
    CE0 = inner_edge_corner_tensor(0, p); CE1 = inner_edge_corner_tensor(1, p)
    corner_templates = jnp.stack([CE0, CE1], axis = 0)
    t_corner_init = corner_templates[config_init[num_plaq+num_middle:]]

    log_Pr0 = log_Pr_annulus_func(m, l, p,
                     tensor_init,
                     t_middle_init,
                     t_corner_init,
                     str_ini, str_col,
                     str_shrink,
                     str_ann_col,
                     str_expand)

    # --- Scan Step Definition ---
    def scan_step(carry, step):
        # Unpack state including all tensor arrays
        config, tensor, t_middle, t_corner, log_Pr_prev, key = carry
        is_single_step = (step % 10 == 0)

        args = (config, tensor, t_middle, t_corner, key, l, m,  # Pass l, m
                     num_plaq, num_middle, num_corner,
                     main_templates, mid_templates, corner_templates,
                     middle_coords, corner_coords)  # Pass static coords

        # --- Select proposal using lax.cond ---
        config_p, tensor_p, middle_p, corner_p, key_after_prop = lax.cond(
            is_single_step,
            lambda args: single_flip_annulus(*args),
            lambda args: pair_flip_annulus(*args),  # Use spatial pair flip
            args
        )
        key = key_after_prop

        # --- Compute proposed probability ---
        log_Pr_prop = log_Pr_annulus_func(m, l, p, tensor_p, middle_p, corner_p,
                                          str_ini, str_col, str_shrink, str_ann_col, str_expand)

        # --- Accept/Reject ---
        key, k_accept = split(key)
        log_ratio = log_Pr_prop - log_Pr_prev
        # Use safe acceptance calculation if working with log probs
        accept_prob = jnp.exp(jnp.minimum(0.0, log_ratio))
        accept = uniform(k_accept, ()) < accept_prob

        config_new = jnp.where(accept, config_p, config)
        tensor_new = jnp.where(accept, tensor_p, tensor)
        middle_new = jnp.where(accept, middle_p, t_middle)
        corner_new = jnp.where(accept, corner_p, t_corner)
        log_Pr_new = jnp.where(accept, log_Pr_prop, log_Pr_prev)

        # Return updated carry and output for this step
        # Emit log_Pr_new if needed for autocorrelation analysis
        return (config_new, tensor_new, middle_new, corner_new, log_Pr_new, key), log_Pr_new

    # --- Run the scan ---
    xs = jnp.arange(num_samples)
    init_carry = (config_init, tensor_init, t_middle_init, t_corner_init, log_Pr0, key)

    (config_final, tensor_final, t_middle_final, t_corner_final,
     log_Pr_final, key_final), w_list = lax.scan(scan_step, init_carry, xs)

    # w_list now contains log_Pr_new at each step
    return w_list, key_final

# 1) batch Metropolis‐bulk
batch_metro_bulk = jax.jit(
    vmap(
        metropolis_bulk_step,
        in_axes=(None,   # x
                 None,   # y
                 None,   # p
                 None,   # num_samples
                 0,      # key    ← we vectorize over the key
                 None,   # strs_ini
                 None),  # strs_column
        out_axes=(0, 0)
    ),
    static_argnums=(0,1,3,5,6)
)

# 2) batch Metropolis‐AB
batch_metro_annulus = jax.jit(
    vmap(
        metropolis_annulus_step,
        in_axes=(
                 None,   # m
                 None,   # l
                 None,   # p
                 None,   # num_samples
                 0,      # key
                 None,   # str_ini
                 None,   # str_col
                 None,   # str_shrink
                 None,   # str_AB_col
                 None),  # str_expand
        out_axes=(0, 0)
    ),
    static_argnums=(0,1,3,5,6,7,8,9)
)
