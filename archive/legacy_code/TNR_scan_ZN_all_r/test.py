#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ---------------------------------------------------------------------
#  Environment & imports
# ---------------------------------------------------------------------
import os, time, argparse
from pathlib import Path
import datetime as _dt

# ---- your project‑specific helpers ---------------------------------
import jax
from HOTRG import *
from tensor_contraction import *
from tensor_set import *

jax.config.update("jax_enable_x64", True)
# sanity & warmup to force a real GPU kernel and print the device
print("JAX devices:", jax.devices())

def normalized_e_k(n, T=0.31):
    # compute unnormalized values
    e_vals = jnp.exp(jnp.cos(2 * jnp.pi * jnp.arange(n) / n) / T)
    # normalize
    e_vals /= e_vals.sum()
    return e_vals

def main() -> None:
    # ---------- command‑line switchboard -----------------------------
    parser = argparse.ArgumentParser(
        description="Compute domain‑wall M1 CMI via batched HOTRG / Metropolis"
    )
    parser.add_argument("--n", type=int, default=8,
                        help="Lattice parameter (power of 2)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Parallel chains per JAX launch")
    parser.add_argument("--num-samples", type=int, default=1,
                        help="Total chains (grouped into batches)")
    parser.add_argument("--p-arr", type=float, nargs="+",
            default= [[0.11,]], help="List of p values")
    parser.add_argument("--chi", type=int, default=12,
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
    recursive_times = int(math.log2(math.log(chi, N)))

    def scan_body(_, key_batch_base):
        key_batch = split(key_batch_base, (len_p, batch_size))

        def p_step(carry, inputs):
            single_p, key_p = inputs
            single_plaq_active = batch_get_plaq_active(key_p, n, single_p)
            out, prob = {}, {}
            bound_T = kron_power(boundary_T_tensor(single_p), 2 ** recursive_times)
            inv_bound_T = kron_power(inverse_boundary_T(single_p), 2 ** recursive_times)

            for name in ("AB_P0",):
                if name == "AB":
                    arr_ = batch_tensor_set_AB(n, single_p, single_plaq_active)
                elif name == "B":
                    arr_ = batch_tensor_set_B(n, single_p, single_plaq_active, True)
                elif name == "AB_P0":
                    arr_ = batch_tensor_set_B(n, single_p, single_plaq_active, False)
                elif name == "ABC":
                    arr_ = batch_tensor_set_bulk(n, single_p, single_plaq_active, False)
                elif name == "BC":
                    arr_ = batch_tensor_set_bulk(n, single_p, single_plaq_active, True)

                L, RG_scale = recursive_coarse_grain(arr_, recursive_times)
                A0, B0, C0, D0, rg = batch_split_quad(L);
                RG_scale += rg
                jax.debug.print("RG_sclae:{}", RG_scale)
                A, B, C, D, rg = batch_first_HOTRGx(A0, B0, C0, D0, chi, bound_T);
                RG_scale += rg
                jax.debug.print("RG_scale:{}", RG_scale)
                A, B, C, D, rg = batch_first_HOTRGy(A, B, C, D, chi, bound_T, inv_bound_T);
                RG_scale += rg
                jax.debug.print("RG_scale:{}", RG_scale)
                while(A.shape[2] > 5):
                    A, B, C, D, rg = batch_HOTRGx(A, B, C, D, chi);
                    RG_scale += rg
                    A, B, C, D, rg = batch_HOTRGy(A, B, C, D, chi);
                    RG_scale += rg
                A, B, C, D, rg = batch_HOTRGx(A, B, C, D, chi);
                RG_scale += rg
                print("final", A.shape, B.shape, C.shape, D.shape)
                arr_coarse = batch_combine_quad(A, B, C, D)
                print("arr_coarse", arr_coarse.shape)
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
    print("log_Pr:", log_Pr)
    '''
    # ------------- post‑processing (unchanged) -------------------------
    print("B", jnp.mean(log_Pr["B"]/jnp.log(2), axis = (-1, -2)))
    print("AB_P0", jnp.mean(log_Pr["AB_P0"]/jnp.log(2), axis = (-1, -2)))
    print("AB", jnp.mean(log_Pr["AB"]/jnp.log(2), axis = (-1, -2)))
    print("ABC", jnp.mean(log_Pr["ABC"]/jnp.log(2), axis = (-1, -2)))
    print("BC", jnp.mean(log_Pr["BC"]/jnp.log(2), axis = (-1, -2)))
    delta_M1 = log_Pr["AB"] + log_Pr["BC"] - log_Pr["ABC"] - log_Pr["B"]
    delta_P0 = log_Pr["AB_P0"] + log_Pr["BC"] - log_Pr["ABC"] - log_Pr["B"]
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
    CMI_M1 = -mean_M1 / jnp.log(N) + 1.0
    std_CMI_M1 = jnp.sqrt(var_M1) / jnp.log(N)

    CMI_P0 = -mean_P0 / jnp.log(N)
    std_CMI_P0 = jnp.sqrt(var_P0) / jnp.log(N)

    print("CMI (M1) :", CMI_M1)
    print("±σ(M1)  :", std_CMI_M1)
    print("CMI (P0) :", CMI_P0)
    print("±σ(P0)  :", std_CMI_P0)
    prefix = (f"../domain_wall_m1_data/local_array{array_number}"
              f"_n{n}_batch{batch_size}_numsamp{num_samples}_chi{chi}_Z{p_arr.shape[1]+1}_2ndtest")
    jnp.save(f"{prefix}_ABC.npy", log_Pr["ABC"])
    jnp.save(f"{prefix}_AB.npy", log_Pr["AB"])
    jnp.save(f"{prefix}_B.npy", log_Pr["B"])
    jnp.save(f"{prefix}_AB_P0.npy", log_Pr["AB_P0"])
    jnp.save(f"{prefix}_BC.npy", log_Pr["BC"])
    jnp.save(f"{prefix}_p_arr.npy", p_arr)
    jnp.save(f"{prefix}_M1.npy", CMI_M1)
    jnp.save(f"{prefix}_std_M1.npy", std_CMI_M1)
    jnp.save(f"{prefix}_P0.npy", CMI_P0)
    jnp.save(f"{prefix}_std_P0.npy", std_CMI_P0)
    '''
# ---------------------------------------------------------------------
if __name__ == "__main__":
    main()
