#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ---------------------------------------------------------------------
#  Environment & imports
# ---------------------------------------------------------------------
import os, math, time, argparse, sys
from pathlib import Path
import datetime as _dt

import jax
import jax.numpy as jnp
from jax import lax
from jax.random import PRNGKey, split

os.environ["XLA_FLAGS"] = (
    "--xla_gpu_triton_gemm_any=True "
    "--xla_gpu_enable_latency_hiding_scheduler=true "
)

# ---- your project-specific helpers ---------------------------------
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


def normalized_e_k(n, T):
    # compute unnormalized values
    e_vals = jnp.exp(jnp.cos(2 * jnp.pi * jnp.arange(n) / n) / T)
    # normalize
    e_vals /= e_vals.sum()
    return e_vals


def _atomic_save(path: Path, array):
    """Write to a temp path then atomically replace, to avoid partial files."""
    jnp.save(path, array)
    print(f"💾 saved: {path}")


# =====================================================================
def main() -> None:
    # ---------- command-line switchboard -----------------------------
    parser = argparse.ArgumentParser(
        description="Compute domain-wall M1 CMI via batched HOTRG / Metropolis"
    )
    parser.add_argument("--n", type=int, default=2, help="Lattice parameter (power of 2)")
    parser.add_argument("--batch-size", type=int, default=5, help="Parallel chains per JAX launch")
    parser.add_argument("--num-samples", type=int, default=100, help="Total chains (grouped into batches)")
    parser.add_argument("--array-number", type=int, default=1, help="SLURM array-task ID (seeding & filenames)")
    parser.add_argument("--region", type=str, default="AB_P0")
    parser.add_argument("--T", type=float, default=0.30)
    parser.add_argument("--xA_size", type=int, default=1)
    parser.add_argument("--xB_size", type=int, default=1)
    parser.add_argument("--xC_size", type=int, default=1)
    parser.add_argument("--yA_size", type=int, default=1)
    parser.add_argument("--yB_size", type=int, default=1)
    parser.add_argument("--yC_size", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    args = parser.parse_args()

    # ---------- unpack ------------------------------------------------
    n = args.n
    T = args.T
    xA = args.xA_size ; xB = args.xB_size ; xC = args.xC_size
    yA = args.yA_size ; yB = args.yB_size ; yC = args.yC_size
    batch_size = args.batch_size
    num_samples = args.num_samples
    p_arr = jnp.array([[0.02], [0.03], [0.04], [0.05], [0.06], [0.07], [0.08], [0.09], [0.10], [0.105], [0.11], [0.115], [0.12], [0.13], [0.14], [0.15], [0.16], [0.18], [0.20]])
    array_number = args.array_number
    num_batches = num_samples // batch_size
    len_p = len(p_arr)
    N = p_arr[0].shape[0] + 1
    name = args.region

    # ---------- build output paths & early exit if present ------------
    data_dir = Path("../domain_wall_m1_data")
    Z = p_arr.shape[1] + 1  # equals N
    prefix = data_dir / (
        f"uniform_array{array_number}_n{n}_batch{batch_size}_numsamp{num_samples}_Z{Z}_lenp{len_p}"
    )
    p_arr_path   = Path(f"{prefix}_p_arr_naive.npy")
    region_path  = Path(f"{prefix}_region_{name}_naive.npy")
    '''
    if region_path.exists() and not args.force:
        print(f"✅ Output already exists: {region_path}\n↪️  Skipping job.")
        return  # or: sys.exit(0)
    '''
    # ---------- proceed only if not skipped ---------------------------
    scan_keys = split(PRNGKey(array_number), num_batches)

    fn_map = {
        "B_P0":   lambda n, p, a: batch_tensor_set_AB(n, p, a, "B_P0"),
        "AB_P0":  lambda n, p, a: batch_tensor_set_AB(n, p, a, "AB_P0"),
        "ABC_P0": lambda n, p, a: batch_tensor_set_bulk(n, p, a, False),
        "BC_P0":  lambda n, p, a: batch_tensor_set_bulk(n, p, a, True),
    }

    def scan_body(_, key_batch_base):
        # keys for: (p, batch_size)
        key_batch = split(key_batch_base, (len_p, batch_size))

        def p_step(carry, inputs):
            single_p, key_p = inputs
            # sample active plaquettes / disorder per p
            single_plaq_active = batch_get_plaq_active(key_p, n, single_p)

            # Build the full (untruncated) tensor network for this region
            arr_full = fn_map[name](n, single_p, single_plaq_active)

            # Derive contraction recipe from current lattice linear size
            x = arr_full.shape[2]  # adjust if your layout differs
            str_ini = einsum_strs_initial(x)
            str_col = einsum_strs_column(x)
            bound_T = jnp.diag(T_tensor(single_p))

            # Contract exactly (no RG scaling terms)
            out_val, prob_val = batch_log_prob_bulk(arr_full, str_ini, str_col, bound_T, True)
            out = {name: out_val}
            prob = {name: prob_val}
            return carry, (out, prob)

        _, (outs, probs) = lax.scan(p_step, None, (p_arr, key_batch))
        return None, (outs, probs)

    @jax.jit
    def scan_fn(keys):
        _, scan_out = jax.lax.scan(scan_body, None, keys)
        # transpose to (len_p, num_batches, batch_size)
        return jax.tree_util.tree_map(lambda x: jnp.transpose(x, (1, 0, 2)), scan_out)

    # ---------------- run once & (optionally) profile -----------------
    def run_scan(scan_keys, do_timing=False):
        t0 = time.perf_counter()
        result = scan_fn(scan_keys)
        if do_timing:
            jax.tree_util.tree_map(lambda x: x.block_until_ready(), result)
            print(f"→ exact scan + reshape runtime: {time.perf_counter() - t0:.3f}s")
        return result

    log_Pr, _ = run_scan(scan_keys, do_timing=False)

    print(log_Pr[name].shape)
    print(name, jnp.mean(log_Pr[name]) / jnp.log(N))

    # Ensure directory exists and save
    data_dir.mkdir(parents=True, exist_ok=True)
    _atomic_save(p_arr_path, p_arr)
    _atomic_save(region_path, jnp.mean(log_Pr[name] / jnp.log(N), axis = (1, 2)))


# ---------------------------------------------------------------------
if __name__ == "__main__":
    main()
