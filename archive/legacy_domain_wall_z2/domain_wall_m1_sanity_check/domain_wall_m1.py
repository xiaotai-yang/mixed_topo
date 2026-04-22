import jax
from tqdm.auto import tqdm
from util_M1 import *
from M1_tensor_contraction import *
from M1_prob import *
from jax import vmap
from jax.lax import scan
import argparse
jax.config.update("jax_enable_x64", True)
def main():
    parser = argparse.ArgumentParser(description="Compute domain-wall M1 CMI via batched Metropolis")
    parser.add_argument("--n",           type=int,   default=8,
                        help="Lattice parameter n")
    parser.add_argument("--batch-size",  type=int,   default=1,
                        help="Number of parallel chains")
    parser.add_argument("--num-samples", type=int,   default=1,)
    parser.add_argument("--p-arr",       type=float, nargs="+",
                        default=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11,
                                 0.12, 0.13, 0.14,0.15, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45],
                        help="List of p values to sweep over")
    parser.add_argument("--array-number", type=int,  default=1,
                        help="SLURM array task ID (for seeding & filenames)")
    args = parser.parse_args()

    n            = args.n
    batch_size   = args.batch_size
    num_samples  = args.num_samples
    p_arr        = jnp.array(args.p_arr)
    array_number = args.array_number
    num_batch = int(num_samples // batch_size)
    len_p = len(p_arr)
    # precompute all the shapes & string-tables once
    xbc, ybc     = 3*n,   2*n
    xabc, yabc   = 5*n,   3*n

    strs_ini_bc,   strs_column_bc   = einsum_strs_initial(ybc),   einsum_strs_column(ybc)
    strs_ini_abc,  strs_column_abc  = einsum_strs_initial(yabc),  einsum_strs_column(yabc)

    # AB-specific tables
    strs_col_ab_ini = einsum_strs_AB_column_ini(2*n)
    strs_col_ab     = einsum_strs_AB_column(2*n+1)
    strs_col_ab_end = einsum_strs_AB_column_end(2*n)
    str_shrink      = einsum_strs_shrink(n)
    str_expand      = einsum_strs_expand(n)

    # B-specific tables
    str_shrink_B    = einsum_shrink_B(n)
    str_B_col_ini   = einsum_B_col_ini(n)
    str_B_col       = einsum_strs_column(n)
    str_B_col_end   = einsum_B_col_end(n)
    str_expand_B    = einsum_expand_B(n)

    # AB bulk tables
    str_shrink_AB = einsum_shrink_AB(n)
    str_AB_col_ini = einsum_B_col_ini(2*n)
    str_AB_col = einsum_strs_column(2*n)
    str_AB_col_end = einsum_B_col_end(2*n)
    str_expand_AB = einsum_expand_AB(n)

    # derive four base keys from (array_number, i)
    scan_inputs = split(PRNGKey(array_number), num_batch)

    def scan_body(carry, batch_keys_base):
        key_batch = jnp.array([[[2734240918, 1641363161]]], dtype=jnp.uint32)
        plaq_active = batch_get_plaq_active(key_batch, n, p_arr)
        wb_batch = batch_log_Pr_B(n, p_arr, plaq_active, strs_ini_bc, strs_column_bc, str_shrink_B, str_B_col_ini,
                                  str_B_col, str_B_col_end, str_expand_B)
        wbc_batch = batch_log_Pr_bulk(n, p_arr, plaq_active, strs_ini_bc, strs_column_bc, True)
        wabc_batch = batch_log_Pr_bulk(n, p_arr, plaq_active, strs_ini_abc, strs_column_abc, False)
        wab_batch = batch_log_Pr_AB(n, p_arr, plaq_active, strs_ini_abc, strs_column_abc, str_shrink, strs_col_ab_ini,
                                  strs_col_ab, strs_col_ab_end, str_expand)
        wab_P0_batch = batch_log_Pr_AB_P0(n, p_arr, plaq_active, strs_ini_abc, strs_column_abc, str_shrink_AB, str_AB_col_ini,
                                  str_AB_col, str_AB_col_end, str_expand_AB)
        return carry, (wb_batch, wbc_batch, wab_batch, wabc_batch, wab_P0_batch)

    print("Starting JAX scan...")
    initial_carry = None # No state needed between batches in this case
    _, (wb, wbc, wab, wabc, wab_P0) = scan(scan_body, initial_carry, scan_inputs)
    wb = jnp.transpose(wb, (1, 0, 2))
    wbc = jnp.transpose(wbc, (1, 0, 2))
    wabc = jnp.transpose(wabc, (1, 0, 2))
    wab = jnp.transpose(wab, (1, 0, 2))
    wab_P0 = jnp.transpose(wab_P0, (1, 0, 2))
    jax.debug.print("w_b:{}", wb)
    jax.debug.print("w_bc:{}", wbc)
    jax.debug.print("w_ab:{}", wab)
    jax.debug.print("w_abc:{}", wabc)
    jax.debug.print("w_abP0:{}", wab_P0)
    print("Scan finished.")
    print(wb.shape)
    # build a filename prefix with all the parameters + array_number
    prefix = (f"../domain_wall_m1_data/array{array_number}"
              f"_n{n}"
              f"_batch{batch_size}"
              f"_numsamp{num_samples}")

    # save them
    P0 = jnp.array(wab_P0) + jnp.array(wbc) - jnp.array(wabc) - jnp.array(wb)
    CMI_M1 = -jnp.mean(jnp.array(wab)+jnp.array(wbc)-jnp.array(wabc)-jnp.array(wb), axis = (-2, -1))/jnp.log(2)+1
    std_CMI_M1 = jnp.std(jnp.array(wab)+jnp.array(wbc)-jnp.array(wabc)-jnp.array(wb), axis = (-2, -1))/jnp.log(2)
    CMI_P0 = -jnp.mean(P0, axis=(-2, -1)) / jnp.log(2)
    std_CMI_P0 = jnp.std(jnp.array(wab_P0) + jnp.array(wbc) - jnp.array(wabc) - jnp.array(wb), axis=(-2, -1)) / jnp.log(2)

    #plt.hist(P0.reshape(len_p, -1)[0], bins=20)
    #plt.show()
    jnp.set_printoptions(precision=15)
    print("CMI_M1:", CMI_M1)
    print("std_CMI_M1", std_CMI_M1)
    print("CMI_P0:", CMI_P0)
    print("std_CMI_P0:", std_CMI_P0)

    jnp.save(f"{prefix}_p_arr.npy", p_arr)
    jnp.save(f"{prefix}_M1.npy", CMI_M1)
    jnp.save(f"{prefix}_std_M1.npy", std_CMI_M1)
    jnp.save(f"{prefix}_P0.npy", CMI_P0)
    jnp.save(f"{prefix}_std_P0.npy", std_CMI_P0)
    #print("acc_B: ", acc_b)
    #print("acc_bc: ", acc_bc)
    #print("acc_abc: ", acc_abc)
    #print("acc_ab: ", acc_ab)



if __name__ == "__main__":
    main()