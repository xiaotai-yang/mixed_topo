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

default_p =  [0.01, 0.02, 0.03, 0.04, 0.05,
    0.06, 0.07, 0.08, 0.09, 0.10, 0.11,
    0.12, 0.13, 0.14, 0.15, 0.16, 0.18,
    0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
# =====================================================================
def main() -> None:
    # ---------- command‑line switchboard -----------------------------
    parser = argparse.ArgumentParser(
        description="Compute domain‑wall M1 CMI via batched HOTRG / Metropolis"
    )
    parser.add_argument("--n",            type=int,   default=128,
                        help="Lattice parameter (power of 2)")
    parser.add_argument("--batch-size",   type=int,   default=1,
                        help="Parallel chains per JAX launch")
    parser.add_argument("--num-samples",  type=int,   default=3,
                        help="Total chains (grouped into batches)")
    parser.add_argument("--p-arr",        type=float, nargs="+",
                        default=[0.10,],  help="List of p values")
    parser.add_argument("--chi",          type=int,   default=8,
                        help="HOTRG bond dimension χ")
    parser.add_argument("--array-number", type=int,   default=1,
                        help="SLURM array‑task ID (seeding & filenames)")
    args = parser.parse_args()

    # ---------- unpack ------------------------------------------------
    n             = args.n
    batch_size    = args.batch_size
    num_samples   = args.num_samples
    chi           = args.chi
    p_arr         = jnp.array(args.p_arr)
    array_number  = args.array_number

    num_batches   = num_samples // batch_size
    len_p         = len(p_arr)
    scan_keys     = split(PRNGKey(array_number), num_batches)
    log2n         = int(math.log2(n))
    recursive_times = int(math.log2(math.log2(chi)))
    do_print = False
    def scan_body(_, key_batch_base):
        key_batch   = split(key_batch_base, (len_p, batch_size))


        def p_step(carry, inputs):
            single_p, key_p = inputs
            single_plaq_active = batch_get_plaq_active(key_p, n, single_p)

            t_arr      = batch_tensor_set_bulk(n, single_p, single_plaq_active, False)
            t_arr_BC   = batch_tensor_set_bulk(n, single_p, single_plaq_active, True)
            t_arr_AB   = batch_tensor_set_AB  (n, single_p, single_plaq_active)
            t_arr_B    = batch_tensor_set_B   (n, single_p, single_plaq_active, True)
            t_arr_AB_P0= batch_tensor_set_B   (n, single_p, single_plaq_active, False)

            region_sets = {
                "AB": t_arr_AB,
                "B": t_arr_B,
                "AB_P0" : t_arr_AB_P0,
                "ABC"   : t_arr,
                "BC"    : t_arr_BC,
            }

            out, prob = {}, {}
            bound_T       = kron_power(boundary_T_tensor(single_p), 2**recursive_times)
            inv_bound_T   = kron_power(inverse_boundary_T(single_p), 2**recursive_times)
            conduct_y     = True

            for name, arr_ in region_sets.items():

                L, RG_scale  = recursive_coarse_grain(arr_, recursive_times)
                A0, B0, C0, D0, rg = batch_split_quad(L);  RG_scale += rg
                
                A, B, C, D, rg  = batch_first_HOTRGx(A0, B0, C0, D0, chi, bound_T); RG_scale += rg
                A, B, C, D, rg  = batch_first_HOTRGy(A, B, C, D, chi, bound_T, inv_bound_T); RG_scale += rg
                #print(A.shape)
                for _ in range(log2n - recursive_times - 2):
                    if _ != log2n - recursive_times - 3:
                        A, B, C, D, rg = batch_HOTRGx(A, B, C, D, chi, do_print); RG_scale += rg + jnp.log(jnp.max(A)) + jnp.log(jnp.max(B)) + jnp.log(jnp.max(C)) + jnp.log(jnp.max(D))
                        A, B, C, D, rg = batch_HOTRGy(A, B, C, D, chi, do_print); RG_scale += rg + jnp.log(jnp.max(A)) + jnp.log(jnp.max(B)) + jnp.log(jnp.max(C)) + jnp.log(jnp.max(D))
                    else:
                        A, B, C, D, rg = batch_HOTRGx(A, B, C, D, chi, do_print); RG_scale += rg
                        #jax.debug.print("name:{}, _:{}, max_A:{}, max_B:{}, max_C:{}, max_D:{}", name, _, jnp.max(A),jnp.max(B), jnp.max(C), jnp.max(D))
                        A, B, C, D, rg = batch_HOTRGy(A, B, C, D, chi, do_print); RG_scale += rg
                    #jax.debug.print("name:{}, _:{}, max_A:{}, max_B:{}, max_C:{}, max_D:{}", name, _,jnp.max(A), jnp.max(B),jnp.max(C), jnp.max(D))
                A, B, C, D, rg    = batch_HOTRGx(A, B, C, D, chi, do_print); RG_scale += rg

                arr_coarse        = batch_combine_quad(A, B, C, D)
                #jax.debug.print("name:{}, max_A:{}, max_B:{}, max_C:{}, max_D:{}", name, jnp.max(A),jnp.max(B),jnp.max(C),jnp.max(D))
                #print(A.shape, B.shape, C.shape, D.shape)
                #jax.debug.print("name:{}, A:{}, B:{}, C:{}, D:{}", name, A, B, C, D)
                #jax.debug.print("name: {}, RG_scale: {}", name, RG_scale)
                if name in ("AB", "ABC", "AB_P0"):
                    str_ini, str_col = einsum_strs_initial(3), einsum_strs_column(3)
                else:
                    str_ini, str_col = einsum_strs_initial(2), einsum_strs_column(2)

                out[name], prob[name] = batch_log_prob_bulk(
                    arr_coarse, str_ini, str_col, bound_T, inv_bound_T, conduct_y
                )
                #jax.debug.print("name: {}, out_name1: {}", name, out[name])
                out[name] += RG_scale
                #jax.debug.print("name: {}, out_name2: {}", name, out[name]/jnp.log(2))
            return carry, (out, prob)

        _, (outs, probs) = lax.scan(p_step, None, (p_arr, key_batch))

        return None, (outs, probs)

    @jax.jit
    def scan_fn(keys):
        _, scan_out = jax.lax.scan(scan_body, None, keys)
        return jax.tree_util.tree_map(lambda x: jnp.transpose(x, (1, 0, 2)), scan_out)


    # ---------------- run once & profile -------------------------------
    def run_scan(scan_keys, do_timing=False):
        #warm = scan_fn(scan_keys)
        #jax.tree_util.tree_map(lambda x: x.block_until_ready(), warm)
        t0 = time.perf_counter()
        result = scan_fn(scan_keys)
        if do_timing:
            jax.tree_util.tree_map(lambda x: x.block_until_ready(), result)
            print(f"→ scan + reshape runtime: {time.perf_counter() - t0:.3f}s")
        return result

    log_Pr, _ = run_scan(scan_keys, do_timing=False)
    # ------------- post‑processing (unchanged) -------------------------
    #print(jnp.mean(log_Pr["B"]/jnp.log(2), axis = (-1, -2)))
    #print(jnp.mean(log_Pr["AB_P0"]/jnp.log(2), axis = (-1, -2)))
    #print(jnp.mean(log_Pr["AB"]/jnp.log(2), axis = (-1, -2)))
    #print(jnp.mean(log_Pr["ABC"]/jnp.log(2), axis = (-1, -2)))
    #print(jnp.mean(log_Pr["BC"]/jnp.log(2), axis = (-1, -2)))
    delta_M1 = log_Pr["AB"]     + log_Pr["BC"] - log_Pr["ABC"] - log_Pr["B"]
    delta_P0 = log_Pr["AB_P0"]  + log_Pr["BC"] - log_Pr["ABC"] - log_Pr["B"]
    # ---------------------------------------------------------------------
    # 2.  mask for finite values  (True → keep;  False → drop)
    # ---------------------------------------------------------------------
    mask_M1 = jnp.isfinite(delta_M1)
    mask_P0 = jnp.isfinite(delta_P0)

    # number of good samples per (…, i, j) block
    n_good_M1 = jnp.sum(mask_M1, axis=(-2, -1), keepdims=False)
    n_good_P0 = jnp.sum(mask_P0, axis=(-2, -1), keepdims=False)

    # avoid divide‑by‑zero if an entire block is bad
    n_good_M1 = jnp.maximum(n_good_M1, 1)
    n_good_P0 = jnp.maximum(n_good_P0, 1)

    # ---------------------------------------------------------------------
    # 3.  masked means / stds
    # ---------------------------------------------------------------------
    mean_M1 = jnp.sum(jnp.where(mask_M1, delta_M1, 0.0), axis=(-2, -1)) / n_good_M1
    mean_P0 = jnp.sum(jnp.where(mask_P0, delta_P0, 0.0), axis=(-2, -1)) / n_good_P0

    var_M1 = jnp.sum(jnp.where(mask_M1, (delta_M1 - mean_M1[:, None, None]) ** 2, 0.0),
                     axis=(-2, -1)) / n_good_M1
    var_P0 = jnp.sum(jnp.where(mask_P0, (delta_P0 - mean_P0[:, None, None]) ** 2, 0.0),
                     axis=(-2, -1)) / n_good_P0

    # ---------------------------------------------------------------------
    # 4.  final CMI estimates (bits) --------------------------------------
    # ---------------------------------------------------------------------
    CMI_M1 = -mean_M1 / jnp.log(2) + 1.0
    std_CMI_M1 = jnp.sqrt(var_M1) / jnp.log(2)

    CMI_P0 = -mean_P0 / jnp.log(2)
    std_CMI_P0 = jnp.sqrt(var_P0) / jnp.log(2)

    print("CMI (M1) :", CMI_M1)
    print("±σ(M1)  :", std_CMI_M1)
    print("CMI (P0) :", CMI_P0)
    print("±σ(P0)  :", std_CMI_P0)

    prefix = (f"../domain_wall_m1_data/local_array{array_number}"
              f"_n{n}_batch{batch_size}_numsamp{num_samples}_chi{chi}")
    jnp.save(f"{prefix}_p_arr.npy",     p_arr)
    jnp.save(f"{prefix}_M1.npy",        CMI_M1)
    jnp.save(f"{prefix}_std_M1.npy",    std_CMI_M1)
    jnp.save(f"{prefix}_P0.npy",        CMI_P0)
    jnp.save(f"{prefix}_std_P0.npy",    std_CMI_P0)

# ---------------------------------------------------------------------
if __name__ == "__main__":
    main()
