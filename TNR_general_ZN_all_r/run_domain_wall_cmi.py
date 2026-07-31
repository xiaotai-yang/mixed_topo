#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
import os
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["XLA_FLAGS"] = (
    "--xla_gpu_triton_gemm_any=True "
    "--xla_gpu_enable_latency_hiding_scheduler=true "
)

import jax

from HOTRG import *
from tensor_contraction import *
from tensor_set import *
from tnr_shared.hotrg_scan import run_hotrg_pipeline


jax.config.update("jax_enable_x64", True)

Z3_SOL = [
    [0.0797307524207472, 0.0797307524207472],
    [0.09, 0.06999464],
    [0.1, 0.06144188],
    [0.11, 0.05368716],
    [0.12, 0.04663863],
    [0.13, 0.04022051],
    [0.14, 0.03437178],
    [0.15, 0.02904078],
    [0.16, 0.02418544],
    [0.17, 0.01977021],
    [0.18, 0.01576642],
    [0.19, 0.01214937],
    [0.2, 0.00890375],
    [0.21, 0.00601881],
    [0.22, 0.0034969],
    [0.23, 0.00136795],
    [0.2376, 0.0001],
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute domain-wall CMI via batched HOTRG and Metropolis sampling"
    )
    parser.add_argument("--n", type=int, default=16, help="Lattice parameter (power of 2)")
    parser.add_argument("--batch-size", type=int, default=1, help="Parallel chains per JAX launch")
    parser.add_argument("--num-samples", type=int, default=1, help="Total chains (grouped into batches)")
    parser.add_argument(
        "--p-arr",
        type=float,
        nargs="+",
        default=None,
        help="Flat list of p values grouped in pairs, e.g. --p-arr 0.09 0.07 0.10 0.06",
    )
    parser.add_argument("--chi", type=int, default=16, help="HOTRG bond dimension chi")
    parser.add_argument("--array-number", type=int, default=2, help="Array-task ID for seeding and filenames")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "calculation_output" / "domain_wall_hotrg",
        help="Directory for generated NumPy arrays",
    )
    args = parser.parse_args()

    n = args.n
    batch_size = args.batch_size
    num_samples = args.num_samples
    chi = args.chi
    array_number = args.array_number
    output_dir = args.output_dir.expanduser().resolve()

    if n <= 0 or n & (n - 1):
        parser.error("--n must be a positive power of two")
    if batch_size <= 0 or num_samples <= 0:
        parser.error("--batch-size and --num-samples must both be positive")
    if num_samples % batch_size != 0:
        parser.error("--num-samples must be divisible by --batch-size")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.p_arr is None:
        p_arr = jnp.array(Z3_SOL[0:1], dtype=jnp.float64)
    else:
        flat_p = jnp.array(args.p_arr, dtype=jnp.float64)
        if flat_p.size % 2 != 0:
            parser.error("--p-arr expects an even number of floats grouped in pairs")
        p_arr = flat_p.reshape((-1, 2))

    num_batches = num_samples // batch_size
    len_p = len(p_arr)
    scan_keys = split(PRNGKey(array_number), num_batches)
    N = p_arr[0].shape[0] + 1
    if chi < N:
        parser.error(f"--chi must be at least the local tensor dimension ({N})")
    recursive_times = int(math.log2(math.log(chi, N)))
    num_xy_steps = max(0, int(math.log2(n) - recursive_times - 2))

    def scan_body(_, key_batch_base):
        key_batch = split(key_batch_base, (len_p, batch_size))

        def p_step(carry, inputs):
            single_p, key_p = inputs
            single_plaq_active = batch_get_plaq_active(key_p, n, single_p)

            region_sets = {
                "AB": batch_tensor_set_AB(n, single_p, single_plaq_active),
                "B": batch_tensor_set_B(n, single_p, single_plaq_active, True),
                "AB_P0": batch_tensor_set_B(n, single_p, single_plaq_active, False),
                "ABC": batch_tensor_set_bulk(n, single_p, single_plaq_active, False),
                "BC": batch_tensor_set_bulk(n, single_p, single_plaq_active, True),
            }

            out, prob = {}, {}
            bound_t = kron_power(boundary_T_tensor(single_p), 2**recursive_times)
            inv_bound_t = kron_power(inverse_boundary_T(single_p), 2**recursive_times)

            for name, arr_ in region_sets.items():
                coarse_lattice, rg_scale = recursive_coarse_grain(arr_, recursive_times)
                arr_coarse, rg_scale = run_hotrg_pipeline(
                    coarse_lattice,
                    rg_scale,
                    split_quad=batch_split_quad,
                    first_x_step=lambda A0, B0, C0, D0: batch_first_HOTRGx(
                        A0, B0, C0, D0, chi, bound_t
                    ),
                    first_y_step=lambda A, B, C, D: batch_first_HOTRGy(
                        A, B, C, D, chi, bound_t, inv_bound_t
                    ),
                    x_step=lambda A, B, C, D: batch_HOTRGx(A, B, C, D, chi),
                    y_step=lambda A, B, C, D: batch_HOTRGy(A, B, C, D, chi),
                    combine_quad=batch_combine_quad,
                    num_xy_steps=num_xy_steps,
                    final_x_step=lambda A, B, C, D: batch_HOTRGx(A, B, C, D, chi),
                )
                x = arr_coarse.shape[2]
                str_ini = einsum_strs_initial(x)
                str_col = einsum_strs_column(x)
                out[name], prob[name] = batch_log_prob_bulk(arr_coarse, str_ini, str_col)
                out[name] += rg_scale
            return carry, (out, prob)

        _, (outs, probs) = lax.scan(p_step, None, (p_arr, key_batch))
        return None, (outs, probs)

    @jax.jit
    def scan_fn(keys):
        _, scan_out = jax.lax.scan(scan_body, None, keys)
        return jax.tree_util.tree_map(lambda x: jnp.transpose(x, (1, 0, 2)), scan_out)

    def run_scan(keys, do_timing=False):
        t0 = time.perf_counter()
        result = scan_fn(keys)
        if do_timing:
            jax.tree_util.tree_map(lambda x: x.block_until_ready(), result)
            print(f"scan + reshape runtime: {time.perf_counter() - t0:.3f}s")
        return result

    log_pr, _ = run_scan(scan_keys, do_timing=False)
    delta_m1 = log_pr["AB"] + log_pr["BC"] - log_pr["ABC"] - log_pr["B"]
    delta_p0 = log_pr["AB_P0"] + log_pr["BC"] - log_pr["ABC"] - log_pr["B"]

    mask_m1 = jnp.isfinite(delta_m1)
    mask_p0 = jnp.isfinite(delta_p0)
    n_good_m1 = jnp.maximum(jnp.sum(mask_m1, axis=(-2, -1)), 1)
    n_good_p0 = jnp.maximum(jnp.sum(mask_p0, axis=(-2, -1)), 1)

    mean_m1 = jnp.sum(jnp.where(mask_m1, delta_m1, 0.0), axis=(-2, -1)) / n_good_m1
    mean_p0 = jnp.sum(jnp.where(mask_p0, delta_p0, 0.0), axis=(-2, -1)) / n_good_p0

    var_m1 = jnp.sum(
        jnp.where(mask_m1, (delta_m1 - mean_m1[:, None, None]) ** 2, 0.0),
        axis=(-2, -1),
    ) / n_good_m1
    var_p0 = jnp.sum(
        jnp.where(mask_p0, (delta_p0 - mean_p0[:, None, None]) ** 2, 0.0),
        axis=(-2, -1),
    ) / n_good_p0

    cmi_m1 = -mean_m1 / jnp.log(N) + 1.0
    std_cmi_m1 = jnp.sqrt(var_m1) / jnp.log(N)
    cmi_p0 = -mean_p0 / jnp.log(N)
    std_cmi_p0 = jnp.sqrt(var_p0) / jnp.log(N)

    print("CMI (M1):", cmi_m1)
    print("+-sigma (M1):", std_cmi_m1)
    print("CMI (P0):", cmi_p0)
    print("+-sigma (P0):", std_cmi_p0)

    prefix = output_dir / (
        f"local_array{array_number}"
        f"_n{n}_batch{batch_size}_numsamp{num_samples}"
        f"_chi{chi}_Z{N}"
    )
    jnp.save(f"{prefix}_p_arr.npy", p_arr)
    jnp.save(f"{prefix}_M1.npy", cmi_m1)
    jnp.save(f"{prefix}_std_M1.npy", std_cmi_m1)
    jnp.save(f"{prefix}_P0.npy", cmi_p0)
    jnp.save(f"{prefix}_std_P0.npy", std_cmi_p0)


if __name__ == "__main__":
    main()
