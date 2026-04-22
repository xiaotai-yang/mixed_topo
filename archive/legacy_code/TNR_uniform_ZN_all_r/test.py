#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ---------------------------------------------------------------------
#  Environment & imports
# ---------------------------------------------------------------------
import os, math, time, argparse
from pathlib import Path
import datetime as _dt

import jax

os.environ["XLA_FLAGS"] = (
    "--xla_gpu_triton_gemm_any=True "
    "--xla_gpu_enable_latency_hiding_scheduler=true "
)

# ---- your project‑specific helpers ---------------------------------

from HOTRG import *
from tensor_contraction import *
from tensor_set import *

jax.config.update("jax_enable_x64", True)

# ---------------------------------------------------------------------
#  Helper for writing IR dumps
# ---------------------------------------------------------------------
out_dir = Path("./jax_ir_dumps")
out_dir.mkdir(exist_ok=True)
timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _write(path: Path, text: str):
    path.write_text(text)
    print(f"🔸 wrote {path}")


default_p = [0.01, 0.02, 0.03, 0.04, 0.05,
             0.06, 0.07, 0.08, 0.09, 0.10, 0.11,
             0.12, 0.13, 0.14, 0.15, 0.16, 0.18,
             0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
p_z3_test =    [[1.000e-04, 1.000e-04],
    [1.000e-04, 3.010e-02],
    [1.000e-04, 6.010e-02],
    [1.000e-04, 9.010e-02],
    [1.000e-04, 1.201e-01],
    [1.000e-04, 1.501e-01],
    [1.000e-04, 1.651e-01],
    [1.000e-04, 1.801e-01],
    [1.000e-04, 1.951e-01],
    [1.000e-04, 2.101e-01],
    [1.000e-04, 2.251e-01],
    [1.000e-04, 2.401e-01],
    [1.000e-04, 2.551e-01],
    [1.000e-04, 2.701e-01],
    [1.000e-04, 3.001e-01],
    [1.000e-04, 3.301e-01],
    [1.000e-04, 4.001e-01],
    [1.000e-04, 4.801e-01],
    [1.000e-04, 5.601e-01],
    [1.000e-04, 6.401e-01]]

def normalized_e_k(n, T=0.31, k_range=range(5)):
    # compute unnormalized values
    e_vals = jnp.exp(jnp.cos(2 * jnp.pi * jnp.array(k_range) / n) / T)
    # normalize
    e_vals /= e_vals.sum()
    return e_vals

# =====================================================================
def main() -> None:
    # ---------- command‑line switchboard -----------------------------
    parser = argparse.ArgumentParser(
        description="Compute domain‑wall M1 CMI via batched HOTRG / Metropolis"
    )
    parser.add_argument("--n", type=int, default=2,
                        help="Lattice parameter (power of 2)")
    parser.add_argument("--batch-size", type=int, default=100,
                        help="Parallel chains per JAX launch")
    parser.add_argument("--num-samples", type=int, default=10000,
                        help="Total chains (grouped into batches)")
    parser.add_argument("--p-arr", type=float, nargs="+",
                        default= [[0.11]], help="List of p values")
    parser.add_argument("--chi", type=int, default=4,
                        help="HOTRG bond dimension χ")
    parser.add_argument("--array-number", type=int, default=2,
                        help="SLURM array‑task ID (seeding & filenames)")
    args = parser.parse_args()

    # ---------- unpack ------------------------------------------------
    n = args.n
    batch_size = args.batch_size
    num_samples = args.num_samples
    chi = args.chi
    p_arr = jnp.array(args.p_arr)
    array_number = args.array_number

    num_batches = num_samples // batch_size
    len_p = len(p_arr)
    scan_keys = split(PRNGKey(array_number), num_batches)
    N = p_arr[0].shape[0] + 1
    log2n = int(math.log2(n))
    recursive_times = int(math.log2(math.log(chi, N)))
    def scan_body(_, key_batch_base):
        key_batch = split(key_batch_base, (len_p, batch_size))

        def p_step(carry, inputs):
            single_p, key_p = inputs
            single_plaq_active = batch_get_plaq_active(key_p, n, single_p)

            t_arr_ABC_P0 = batch_tensor_set_bulk(n, single_p, single_plaq_active, False)
            t_arr_BC_P0 = batch_tensor_set_bulk(n, single_p, single_plaq_active, True)
            t_arr_AB_P0 = batch_tensor_set_AB(n, single_p, single_plaq_active, "AB_P0")
            t_arr_B_P0 = batch_tensor_set_AB(n, single_p, single_plaq_active, "B_P0")
            #t_arr_ABC_M1_block1 = batch_tensor_set_ABC_M1_bloch1(n, single_p, single_plaq_active)
            #t_arr_BC_M1_block1 = batch_tensor_set_BC_M1_bloch1(n, single_p, single_plaq_active)
            #t_arr_AB_M1_block1 = batch_tensor_set_AB(n, single_p, single_plaq_active, "AB_M1_block1")
            #t_arr_B_M1_block1 = batch_tensor_set_B_M1_bloch1(n, single_p, single_plaq_active)

            region_sets = {
                "AB_P0": t_arr_AB_P0,
                "B_P0": t_arr_B_P0,
                "ABC_P0": t_arr_ABC_P0,
                "BC_P0": t_arr_BC_P0,
                #"AB_M1": t_arr_AB_M1_block1,
                #"B_M1": t_arr_B_M1_block1,
                #"ABC_M1": t_arr_ABC_M1_block1,
                #"BC_M1": t_arr_BC_M1_block1,
            }

            out, prob = {}, {}
            bound_T = kron_power(jnp.diag(T_tensor(single_p)), 2 ** recursive_times)

            for name, arr_ in region_sets.items():

                L, RG_scale = recursive_coarse_grain(arr_, recursive_times)
                A0, B0, C0, D0, rg = batch_split_quad(L);
                RG_scale += rg
                A, B, C, D, rg = batch_first_HOTRGx(A0, B0, C0, D0, chi, bound_T);
                RG_scale += rg
                A, B, C, D, rg = batch_first_HOTRGy(A, B, C, D, chi, bound_T);
                RG_scale += rg
                while(A.shape[1] > 5):
                    A, B, C, D, rg = batch_HOTRGx(A, B, C, D, chi);
                    RG_scale += rg
                    A, B, C, D, rg = batch_HOTRGy(A, B, C, D, chi);
                    RG_scale += rg
                A, B, C, D, rg = batch_HOTRGx(A, B, C, D, chi);
                RG_scale += rg
                arr_coarse = batch_combine_quad(A, B, C, D)
                x = arr_coarse.shape[2]
                str_ini, str_col = einsum_strs_initial(x), einsum_strs_column(x)
                out[name], prob[name] = batch_log_prob_bulk(arr_coarse, str_ini, str_col)
                out[name] += RG_scale
            return carry, (out, prob)

        _, (outs, probs) = lax.scan(p_step, None, (p_arr, key_batch))

        return None, (outs, probs)

    @jax.jit
    def scan_fn(keys):
        _, scan_out = jax.lax.scan(scan_body, None, keys)
        return jax.tree_util.tree_map(lambda x: jnp.transpose(x, (1, 0, 2)), scan_out)

    # ---------------- run once & profile -------------------------------
    def run_scan(scan_keys, do_timing=False):
        # warm = scan_fn(scan_keys)
        # jax.tree_util.tree_map(lambda x: x.block_until_ready(), warm)
        t0 = time.perf_counter()
        result = scan_fn(scan_keys)
        if do_timing:
            jax.tree_util.tree_map(lambda x: x.block_until_ready(), result)
            print(f"→ scan + reshape runtime: {time.perf_counter() - t0:.3f}s")
        return result

    log_Pr, _ = run_scan(scan_keys, do_timing=False)
    # ------------- post‑processing (unchanged) -------------------------
    #delta_M1 = log_Pr["AB_M1"] + log_Pr["BC_M1"] - log_Pr["ABC_M1"] - log_Pr["B_M1"]
    delta_P0 = log_Pr["AB_P0"] + log_Pr["BC_P0"] - log_Pr["ABC_P0"] - log_Pr["B_P0"]
    # ---------------------------------------------------------------------
    # 2.  mask for finite values  (True → keep;  False → drop)
    # ---------------------------------------------------------------------
    #mask_M1 = jnp.isfinite(delta_M1)
    mask_P0 = jnp.isfinite(delta_P0)

    # number of good samples per (…, i, j) block
    #n_good_M1 = jnp.sum(mask_M1, axis=(-2, -1), keepdims=False)
    n_good_P0 = jnp.sum(mask_P0, axis=(-2, -1), keepdims=False)

    # avoid divide‑by‑zero if an entire block is bad
    #n_good_M1 = jnp.maximum(n_good_M1, 1)
    n_good_P0 = jnp.maximum(n_good_P0, 1)

    # ---------------------------------------------------------------------
    # 3.  masked means / stds
    # ---------------------------------------------------------------------
    #mean_M1 = jnp.sum(jnp.where(mask_M1, delta_M1, 0.0), axis=(-2, -1)) / n_good_M1
    mean_P0 = jnp.sum(jnp.where(mask_P0, delta_P0, 0.0), axis=(-2, -1)) / n_good_P0

    #var_M1 = jnp.sum(jnp.where(mask_M1, (delta_M1 - mean_M1[:, None, None]) ** 2, 0.0),
    #               axis=(-2, -1)) / n_good_M1
    var_P0 = jnp.sum(jnp.where(mask_P0, (delta_P0 - mean_P0[:, None, None]) ** 2, 0.0),
                     axis=(-2, -1)) / n_good_P0

    # ---------------------------------------------------------------------
    # 4.  final CMI estimates (bits) --------------------------------------
    # ---------------------------------------------------------------------
    #CMI_M1 = -mean_M1 / jnp.log(N) + 1.0
    #std_CMI_M1 = jnp.sqrt(var_M1) / jnp.log(N)
    CMI_P0 = -mean_P0 / jnp.log(N)
    std_CMI_P0 = jnp.sqrt(var_P0) / jnp.log(N)

    #print("CMI (M1) :", CMI_M1)
    #print("±σ(M1)  :", std_CMI_M1)
    print("CMI (P0) :", CMI_P0)
    print("±σ(P0)  :", std_CMI_P0)

    prefix = (f"../domain_wall_m1_data/uniform_local_array{array_number}"
              f"_n{n}_batch{batch_size}_numsamp{num_samples}_chi{chi}_Z{p_arr.shape[0]+1}")
    jnp.save(f"{prefix}_p_arr.npy", p_arr)
    #jnp.save(f"{prefix}_M1.npy", CMI_M1)
    #jnp.save(f"{prefix}_std_M1.npy", std_CMI_M1)
    jnp.save(f"{prefix}_P0.npy", CMI_P0)
    jnp.save(f"{prefix}_std_P0.npy", std_CMI_P0)


# ---------------------------------------------------------------------
if __name__ == "__main__":
    main()
