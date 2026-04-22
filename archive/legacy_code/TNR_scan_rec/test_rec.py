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


def normalized_e_k(n, T):
    # compute unnormalized values
    e_vals = jnp.exp(jnp.cos(2 * jnp.pi * jnp.arange(n) / n) / T)
    # normalize
    e_vals /= e_vals.sum()
    return e_vals

# =====================================================================
def main() -> None:
    # ---------- command‑line switchboard -----------------------------
    parser = argparse.ArgumentParser(
        description="Compute domain‑wall M1 CMI via batched HOTRG / Metropolis"
    )
    parser.add_argument("--n", type=int, default=4, help="Lattice parameter (power of 2)")
    parser.add_argument("--batch-size", type=int, default=10, help="Parallel chains per JAX launch")
    parser.add_argument("--num-samples", type=int, default=100, help="Total chains (grouped into batches)")
    parser.add_argument("--chi", type=int, default=4, help="HOTRG bond dimension χ")
    parser.add_argument("--array-number", type=int, default=2, help="SLURM array‑task ID (seeding & filenames)")
    parser.add_argument("--region", type=str, default="AB_P0")
    parser.add_argument("--svd_eps", type=float, default=1e-20)
    parser.add_argument("--T", type=float, default=0.30)
    parser.add_argument("--xA_size", type=int, default=1)
    parser.add_argument("--xB_size", type=int, default=1)
    parser.add_argument("--xC_size", type=int, default=1)
    parser.add_argument("--yA_size", type=int, default=1)
    parser.add_argument("--yB_size", type=int, default=1)
    parser.add_argument("--yC_size", type=int, default=1)
    args = parser.parse_args()

    # ---------- unpack ------------------------------------------------
    n = args.n
    T = args.T
    xA = args.xA_size ; xB = args.xB_size ; xC = args.xC_size
    yA = args.yA_size ; yB = args.yB_size ; yC = args.yC_size
    batch_size = args.batch_size
    num_samples = args.num_samples
    chi = args.chi
    p_arr = jnp.array([[0.11]])
    N = p_arr[0].shape[0] + 1
    array_number = args.array_number
    name = args.region
    num_batches = num_samples // batch_size
    len_p = len(p_arr)
    scan_keys = split(PRNGKey(array_number), num_batches)
    recursive_times = int(math.log2(math.log(chi, N)))
    
    fn_map = {
        "AB": lambda n, p, a: batch_tensor_set_AB(n, p, a, False, xA, yA, xB, yB, xC, yC),
        "B": lambda n, p, a: batch_tensor_set_B(n, p, a, True, xA, yA, xB, yB, xC, yC),
        "AB_P0": lambda n, p, a: batch_tensor_set_B(n, p, a, False, xA, yA, xB, yB, xC, yC),
        "ABC": lambda n, p, a: batch_tensor_set_bulk(n, p, a, False, xA, yA, xB, yB, xC, yC),
        "BC": lambda n, p, a: batch_tensor_set_bulk(n, p, a, True, xA, yA, xB, yB, xC, yC),
    }
    def scan_body(_, key_batch_base):
        key_batch = split(key_batch_base, (len_p, batch_size))

        def p_step(carry, inputs):
            single_p, key_p = inputs
            single_plaq_active = batch_get_plaq_active(key_p, n, single_p, xA, yA, xB, yB, xC, yC)
            out, prob = {}, {}
            bound_T = kron_power(boundary_T_tensor(single_p), 2 ** recursive_times)
            inv_bound_T = kron_power(inverse_boundary_T(single_p), 2 ** recursive_times)
            arr_ = fn_map[name](n, single_p, single_plaq_active)
            print(arr_.shape)
            L, RG_scale = recursive_coarse_grain(arr_, recursive_times)
            A0, B0, C0, D0, rg = batch_split_quad(L);
            RG_scale += rg
            #jax.debug.print("RG_scale:{}", RG_scale)
            A, B, C, D, rg = batch_first_HOTRGx(A0, B0, C0, D0, chi, bound_T);
            RG_scale += rg
            #jax.debug.print("RG_scale:{}", RG_scale)
            A, B, C, D, rg = batch_first_HOTRGy(A, B, C, D, chi, bound_T, inv_bound_T);
            RG_scale += rg
            #jax.debug.print("RG_scale:{}", RG_scale)
            while(A.shape[2] > 5):
                A, B, C, D, rg = batch_HOTRGx(A, B, C, D, chi);
                RG_scale += rg
                A, B, C, D, rg = batch_HOTRGy(A, B, C, D, chi);
                RG_scale += rg
            while(A.shape[2] > 2 and C.shape[2] > 2):
                A, B, C, D, rg = batch_HOTRGx(A, B, C, D, chi);
                RG_scale += rg
            
            #print("final", A.shape, B.shape, C.shape, D.shape)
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
    print(name, jnp.mean(log_Pr[name]))
    prefix = (f"../domain_wall_m1_data/local_array{array_number}"
              f"_n{n}_batch{batch_size}_numsamp{num_samples}_chi{chi}_Z{p_arr.shape[1]+1}_svdeps{1e-30}_utileps{1e-7}_T{T}")
    jnp.save(f"{prefix}_p_arr.npy", p_arr)
    jnp.save(f"{prefix}_region_{name}.npy", log_Pr[name]/jnp.log(N))

# ---------------------------------------------------------------------
if __name__ == "__main__":
    main()
