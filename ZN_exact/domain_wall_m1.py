
from tensor_contraction import *
from prob import *
from util import *
from jax.random import PRNGKey
from jax.lax import scan
import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ['XLA_FLAGS'] = (
    '--xla_gpu_triton_gemm_any=True '
    '--xla_gpu_enable_latency_hiding_scheduler=true '
)

jax.config.update("jax_enable_x64", True)

def normalized_e_k(n, T):
    # compute unnormalized values
    e_vals = jnp.exp(jnp.cos(2 * jnp.pi * jnp.arange(n) / n) / T)
    # normalize
    e_vals /= e_vals.sum()
    return e_vals

def main():
    parser = argparse.ArgumentParser(
        description="Compute exact small-system domain-wall P0 and M1 CMI estimates"
    )
    parser.add_argument("--n",           type=int,   default=2,
                        help="Lattice parameter n")
    parser.add_argument("--batch-size",  type=int,   default=1,
                        help="Number of parallel chains")
    parser.add_argument("--num-samples", type=int,   default=10,)
    parser.add_argument("--array-number", type=int,  default=1,
                        help="SLURM array task ID (for seeding & filenames)")
    parser.add_argument("--T", type=float, default=0.30)
    parser.add_argument(
        "--p-arr",
        type=float,
        nargs="+",
        default=None,
        help="Optional Z2 probabilities; defaults to the manuscript scan grid",
    )
    parser.add_argument("--A_size", type=int, default=1)
    parser.add_argument("--B_size", type=int, default=1)
    parser.add_argument("--C_size", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "calculation_output" / "domain_wall_exact",
        help="Directory for generated NumPy arrays",
    )
    args = parser.parse_args()
    # C is the inside region, B is the buffer, A is the outside region
    n = args.n
    T = args.T
    batch_size = args.batch_size
    num_samples = args.num_samples
    A = args.A_size ; B = args.B_size ; C = args.C_size
    output_dir = args.output_dir.expanduser().resolve()

    if n <= 0 or batch_size <= 0 or num_samples <= 0:
        parser.error("--n, --batch-size, and --num-samples must be positive")
    if num_samples % batch_size != 0:
        parser.error("--num-samples must be divisible by --batch-size")
    if min(A, B, C) <= 0:
        parser.error("--A_size, --B_size, and --C_size must be positive integers")
    p_values = args.p_arr or [
        *[i * 0.01 for i in range(1, 16)],
        0.17,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
    ]
    if any(p < 0.0 or p > 0.5 for p in p_values):
        parser.error("--p-arr values must lie in [0, 0.5]")
    p_arr = jnp.asarray(p_values, dtype=jnp.float64).reshape((-1, 1))
    array_number = args.array_number
    num_batch = int(num_samples // batch_size)
    len_p = len(p_arr)
    N = len(p_arr[0])+1
    print(N)
    output_dir.mkdir(parents=True, exist_ok=True)
    # precompute all the shapes & string-tables once
    xc = n * C
    yc = n * C
    xbc = n * (2 * B + C)
    ybc = n * (B + C)
    xabc = n * (2*A + 2*B + C)
    yabc = n * (A + B + C)


    strs_ini_bc,  strs_ini_bc_rev, strs_column_bc, strs_column_bc_rev   = einsum_strs_initial(ybc), einsum_strs_initial_rev(ybc), einsum_strs_column(ybc), einsum_strs_column_rev(ybc)
    strs_ini_abc, strs_ini_abc_rev, strs_column_abc, strs_column_abc_rev  = einsum_strs_initial(yabc), einsum_strs_initial_rev(yabc), einsum_strs_column(yabc), einsum_strs_column_rev(yabc)

    # AB-specific tables
    strs_col_ab_ini = einsum_strs_AB_column_ini(yabc - yc)
    strs_col_ab     = einsum_strs_AB_column(yabc - yc)
    strs_col_ab_end = einsum_strs_AB_column_end(yabc - yc)
    str_shrink      = einsum_strs_shrink(n, A, B, C)
    str_expand      = einsum_strs_expand(n, A, B, C)

    # B-specific tables
    str_B_col_ini   = einsum_B_col_ini(yabc - ybc)
    str_B_col       = einsum_strs_column(yabc - ybc - 1)
    str_B_col_end   = einsum_B_col_end(yabc - ybc)

    # AB bulk tables
    str_AB_col_ini = einsum_B_col_ini(yabc - yc)
    str_AB_col = einsum_strs_column(yabc - yc -1)
    str_AB_col_end = einsum_B_col_end(yabc - yc)

    # derive four base keys from (array_number, i)
    key = PRNGKey(array_number)
    scan_inputs = split(key, num_batch)

    @jax.jit
    def scan_body(carry, batch_keys_base):
        key_batch = split(batch_keys_base, (len_p, batch_size))
        #key_batch = jnp.array([[[3219109703, 3504886505]]], dtype=jnp.uint32)
        config_init = batch_make_config(key_batch, p_arr, n, A, B, C)
        #jax.debug.print("config_init:{}", config_init)
        tensor_ABC, log_ABC, tensor_ABC_end, log_ABC_end = batch_log_Pr_bulk_pre(n, p_arr, config_init, strs_ini_abc, strs_ini_abc_rev, strs_column_abc, strs_column_abc_rev, False, A, B, C)
        tensor_BC, log_BC, tensor_BC_end, log_BC_end = batch_log_Pr_bulk_pre(n, p_arr, config_init, strs_ini_bc, strs_ini_bc_rev, strs_column_bc, strs_column_bc_rev, True, A, B, C)

        wb_batch = batch_log_Pr_B(n, p_arr, config_init, str_B_col_ini,str_B_col, str_B_col_end, tensor_BC, log_BC, tensor_BC_end, log_BC_end, A, B, C)
        wbc_batch = batch_log_Pr_bulk(n, p_arr, config_init, strs_column_bc, True, tensor_BC, log_BC, tensor_BC_end, log_BC_end, A, B, C)
        wabc_batch = batch_log_Pr_bulk(n, p_arr, config_init, strs_column_abc, False, tensor_ABC, log_ABC, tensor_ABC_end, log_ABC_end, A, B, C)
        wab_batch = batch_log_Pr_AB(n, p_arr, config_init,  str_shrink, strs_col_ab_ini, strs_col_ab, strs_col_ab_end, str_expand, tensor_ABC, log_ABC,
                                       tensor_ABC_end, log_ABC_end, A, B, C)
        wab_P0_batch = batch_log_Pr_AB_P0(n, p_arr,config_init, str_AB_col_ini, str_AB_col, str_AB_col_end, tensor_ABC, log_ABC, tensor_ABC_end, log_ABC_end, A, B, C)
        return carry, (wb_batch, wbc_batch, wab_batch, wabc_batch, wab_P0_batch)
    '''
    print("Warming up JAX compilation…")
    _ = scan(scan_body, None, scan_inputs[:1])
    # Time the real scan
    start = time.time()
    '''

    print("Starting timed JAX scan…")
    _, (wb, wbc, wab, wabc, wab_P0) = scan(scan_body, None, scan_inputs)

    wb = jnp.transpose(wb, (1, 0, 2))
    wbc = jnp.transpose(wbc, (1, 0, 2))
    wabc = jnp.transpose(wabc, (1, 0, 2))
    wab = jnp.transpose(wab, (1, 0, 2))
    wab_P0 = jnp.transpose(wab_P0, (1, 0, 2))
    print("Scan finished.")
    # build a filename prefix with all the parameters + array_number
    prefix = output_dir / (f"array{array_number}"
              f"_n{n}"
              f"_batch{batch_size}"
              f"_numsamp{num_samples}"
              f"_Z{N}"
              f"_T{T}")

    # save them
    print("wb", wb)
    print("wbc", wbc)
    print("wabc", wabc)
    print("wab", wab)
    print("wab_p0", wab_P0)
    #print((jnp.array(wab) + jnp.array(wbc) - jnp.array(wabc) - jnp.array(wb))/jnp.log(N))
    #print(jnp.argmin(jnp.array(wab)+jnp.array(wbc)-jnp.array(wabc)-jnp.array(wb)))
    CMI_M1 = -jnp.mean(jnp.array(wab)+jnp.array(wbc)-jnp.array(wabc)-jnp.array(wb), axis = (-2, -1))/jnp.log(N)+1
    std_CMI_M1 = jnp.std(jnp.array(wab)+jnp.array(wbc)-jnp.array(wabc)-jnp.array(wb), axis = (-2, -1))/jnp.log(N)
    CMI_P0 = -jnp.mean(jnp.array(wab_P0) + jnp.array(wbc) - jnp.array(wabc) - jnp.array(wb), axis=(-2, -1)) / jnp.log(
        N)
    std_CMI_P0 = jnp.std(jnp.array(wab_P0) + jnp.array(wbc) - jnp.array(wabc) - jnp.array(wb), axis=(-2, -1)) / jnp.log(N)

    print("p_arr:", p_arr)
    print("CMI_M1:", CMI_M1)
    print("std_CMI_M1:", std_CMI_M1)
    print("CMI_P0:", CMI_P0)
    print("std_CMI_P0:", std_CMI_P0)

    jnp.save(f"{prefix}_p_arr_c.npy", p_arr)
    jnp.save(f"{prefix}_M1_c.npy", CMI_M1)
    jnp.save(f"{prefix}_std_M1_c.npy", std_CMI_M1)
    jnp.save(f"{prefix}_P0_c.npy", CMI_P0)
    jnp.save(f"{prefix}_std_P0_c.npy", std_CMI_P0)
    #print("acc_B: ", acc_b)
    #print("acc_bc: ", acc_bc)
    #print("acc_abc: ", acc_abc)
    #print("acc_ab: ", acc_ab)



if __name__ == "__main__":
    main()
