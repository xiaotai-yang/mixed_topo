
from util_P0 import *
from P0_tensor_contraction import *
from P0_prob import *
from jax.random import split, uniform, bernoulli, PRNGKey, randint
from jax.lax import scan
import argparse

def main():
    # ----------------------------------------------------------------------------
    # 1) Parse command-line arguments
    # ----------------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Compute domain-wall P0 CMI via batched Metropolis sampling"
    )
    parser.add_argument(
        "--l",           type=int,   default=2,
        help="Lattice parameter l"
    )
    parser.add_argument(
        "--m",           type=int,   default=3,
        help="Lattice parameter m")
    parser.add_argument(
        "--batch-size",  type=int,   default=100,
        help="Number of parallel Metropolis chains"
    )
    parser.add_argument(
        "--num-samples", type=int,   default=50000,
        help="Length of each Metropolis chain"
    )
    parser.add_argument("--p-arr", type=float, nargs="+",
    default = [0., 0.02, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18, 0.2, 0.3,
               0.4, 0.5],
    help = "List of p values to sweep over")

    parser.add_argument(
        "--array-number", type=int,  default=1,
        help="SLURM array task ID (for seeding & filenames)"
    )
    args = parser.parse_args()

    # ----------------------------------------------------------------------------
    # 2) Unpack & initialize
    # ----------------------------------------------------------------------------

    l          = args.l
    m          = args.m
    batch_size   = args.batch_size
    num_samples  = args.num_samples
    p_arr        = jnp.array(args.p_arr)
    array_number = args.array_number
    num_batch = int(num_samples // batch_size)
    # lattice size
    xbc, ybc     = 2*l + m, 2*l + m
    xabc, yabc   = 4*l + m, 4*l + m
    len_p = p_arr.shape[0]
    # precompute all the contraction string tables once
    str_ini_bc      = einsum_strs_initial(ybc)
    str_column_bc   = einsum_strs_column(ybc)
    str_ini_abc     = einsum_strs_initial(yabc)
    str_column_abc  = einsum_strs_column(yabc)

    # AB-specific tables
    str_col_AB      = einsum_P0_col(2*l)
    str_shrink_AB   = einsum_P0_shrink(m, 2*l)
    str_expand_AB   = einsum_P0_expand(m, 2*l)

    # B-specific tables
    str_B_col       = einsum_P0_col(l)
    str_shrink_B    = einsum_P0_shrink(m, l)
    str_expand_B    = einsum_P0_expand(m, l)

    # ----------------------------------------------------------------------------
    # 3) Sweep over p values
    key = PRNGKey(array_number)
    keys_b_batches, keys_bc_batches, keys_ab_batches, keys_abc_batches = split(key, (4, num_batch))
    scan_inputs = (keys_b_batches, keys_bc_batches, keys_ab_batches, keys_abc_batches)

    def scan_body(carry, batch_keys_tuple):
        k_b_base, k_bc_base, k_ab_base, k_abc_base = batch_keys_tuple
        keyB_batch = split(k_b_base, (len_p, batch_size))
        keyBC_batch = split(k_bc_base, (len_p, batch_size))
        keyAB_batch = split(k_ab_base, (len_p, batch_size))
        keyABC_batch = split(k_abc_base, (len_p, batch_size))
        w_b = batch_log_Pr_annulus(m, l, p_arr, keyB_batch, str_ini_bc, str_column_bc, str_shrink_B, str_B_col, str_expand_B)
        w_bc = batch_log_Pr_bulk(xbc, ybc, p_arr, keyBC_batch, str_ini_bc, str_column_bc)
        w_abc = batch_log_Pr_bulk(xabc, yabc, p_arr, keyABC_batch, str_ini_abc, str_column_abc)
        w_ab = batch_log_Pr_annulus(m, 2*l, p_arr, keyAB_batch, str_ini_abc, str_column_abc, str_shrink_AB, str_col_AB, str_expand_AB)
        return carry, (w_b, w_bc, w_ab, w_abc)

    print("Starting JAX scan...")
    initial_carry = None  # No state needed between batches in this case
    _, (wb, wbc, wab, wabc) = scan(scan_body, initial_carry, scan_inputs)
    wb = jnp.transpose(wb, (1, 0, 2))
    wbc = jnp.transpose(wbc, (1, 0, 2))
    wabc = jnp.transpose(wabc, (1, 0, 2))
    wab = jnp.transpose(wab, (1, 0, 2))
    print("Scan finished.")
    print(wb.shape)
    # ----------------------------------------------------------------------------
    # 4) Save everything to .npy
    # ----------------------------------------------------------------------------
    prefix = (
        f"../P0_data/array{array_number}"
        f"_l{l}_m{m}"
        f"_batch{batch_size}"
        f"_numsamp{num_samples}"
    )
    jnp.save(f"{prefix}_w_b.npy",   wb)
    jnp.save(f"{prefix}_w_bc.npy",  wbc)
    jnp.save(f"{prefix}_w_ab.npy",  wab)
    jnp.save(f"{prefix}_w_abc.npy", wabc)
    jnp.save(f"{prefix}_p_arr.npy", p_arr)

    print(-jnp.mean(jnp.array(wab) + jnp.array(wbc) - jnp.array(wabc) - jnp.array(wb), axis=(-2, -1)) / jnp.log(2))
    print(jnp.std(jnp.array(wab) + jnp.array(wbc) - jnp.array(wabc) - jnp.array(wb), axis=(-2, -1)) /jnp.sqrt(wab.shape[1]*wab.shape[2])/jnp.log(2))
    print(f"\nResults saved with prefix: {prefix}_*.npy")

if __name__ == "__main__":
    main()
