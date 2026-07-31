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

REGION_NAMES = (
    "B_P0",
    "AB_P0",
    "ABC_P0",
    "BC_P0",
    "AB_P0_prime",
    "ABC_P0_prime",
    "B_M1",
    "BC_M1",
    "ABC_M1",
    "AB_M1",
)


def region_tensor_set(name, n, single_p, single_plaq_active):
    fn_map = {
        "B_P0": lambda: batch_tensor_set_AB(n, single_p, single_plaq_active, "B_P0"),
        "AB_P0": lambda: batch_tensor_set_AB(n, single_p, single_plaq_active, "AB_P0"),
        "ABC_P0": lambda: batch_tensor_set_bulk(n, single_p, single_plaq_active, False),
        "BC_P0": lambda: batch_tensor_set_bulk(n, single_p, single_plaq_active, True),
        "AB_P0_prime": lambda: batch_tensor_set_P0_prime(n, single_p, single_plaq_active, "AB_P0_prime"),
        "ABC_P0_prime": lambda: batch_tensor_set_P0_prime(n, single_p, single_plaq_active, "ABC_P0_prime"),
        "B_M1": lambda: batch_tensor_set_B_M1_block1(n, single_p, single_plaq_active),
        "BC_M1": lambda: batch_tensor_set_BC_M1_block1(n, single_p, single_plaq_active),
        "ABC_M1": lambda: batch_tensor_set_ABC_M1_block1(n, single_p, single_plaq_active, "ABC_M1"),
        "AB_M1": lambda: batch_tensor_set_ABC_M1_block1(n, single_p, single_plaq_active, "AB_M1"),
    }
    return fn_map[name]()


def is_prime_region(name: str) -> bool:
    return name in {"AB_P0_prime", "ABC_P0_prime"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute uniform-noise CMI via batched HOTRG and optional delayed contraction"
    )
    parser.add_argument("--n", type=int, default=16, help="Lattice parameter (power of 2)")
    parser.add_argument("--batch-size", type=int, default=1, help="Parallel chains per JAX launch")
    parser.add_argument("--num-samples", type=int, default=1, help="Total chains (grouped into batches)")
    parser.add_argument("--chi", type=int, default=8, help="HOTRG bond dimension chi")
    parser.add_argument("--array-number", type=int, default=1, help="Array-task ID for seeding and filenames")
    parser.add_argument(
        "--region",
        choices=REGION_NAMES,
        default="ABC_M1",
        help="Region contribution to evaluate",
    )
    parser.add_argument(
        "--save-tensor",
        type=str,
        default="True",
        help="If true, save coarse tensors instead of contracting immediately",
    )
    parser.add_argument("--svd_eps", type=float, default=1e-30)
    parser.add_argument(
        "--p-arr",
        type=float,
        nargs="+",
        default=None,
        help="Optional Z2 probabilities; defaults to the manuscript scan grid",
    )
    parser.add_argument("--T", type=float, default=0.30)
    parser.add_argument("--xA_size", type=int, default=1)
    parser.add_argument("--xB_size", type=int, default=1)
    parser.add_argument("--xC_size", type=int, default=1)
    parser.add_argument("--yA_size", type=int, default=1)
    parser.add_argument("--yB_size", type=int, default=1)
    parser.add_argument("--yC_size", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "calculation_output" / "uniform",
        help="Directory for probabilities and RG scale arrays",
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=PROJECT_ROOT / "calculation_output" / "uniform_scratch",
        help="Directory for optional saved coarse tensors",
    )
    args = parser.parse_args()

    n = args.n
    batch_size = args.batch_size
    num_samples = args.num_samples
    chi = args.chi
    array_number = args.array_number
    name = args.region
    save_tensor = str(args.save_tensor).lower() == "true"
    prime_region = is_prime_region(name)
    output_dir = args.output_dir.expanduser().resolve()
    scratch_dir = args.scratch_dir.expanduser().resolve()

    if n <= 0 or n & (n - 1):
        parser.error("--n must be a positive power of two")
    if chi < 2:
        parser.error("--chi must be at least 2 for the Z2 calculation")
    if batch_size <= 0 or num_samples <= 0:
        parser.error("--batch-size and --num-samples must both be positive")
    if num_samples % batch_size != 0:
        parser.error("--num-samples must be divisible by --batch-size")
    if prime_region and save_tensor:
        parser.error("Prime regions currently support direct contraction only; set --save-tensor False")
    if prime_region and n > 6:
        parser.error("Prime regions are currently supported only for exact contraction with n <= 6")
    output_dir.mkdir(parents=True, exist_ok=True)

    p_values = args.p_arr or [
        0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
        0.105, 0.11, 0.115, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18, 0.20,
    ]
    if any(p < 0.0 or p > 0.5 for p in p_values):
        parser.error("--p-arr values must lie in [0, 0.5]")
    p_arr = jnp.asarray(p_values, dtype=jnp.float64).reshape((-1, 1))
    num_batches = num_samples // batch_size
    len_p = len(p_arr)
    N = p_arr[0].shape[0] + 1
    recursive_times = int(math.log2(math.log(chi, N)))
    num_xy_steps = max(0, int(math.log2(n) - recursive_times - 2))
    scan_keys = split(PRNGKey(array_number), num_batches)

    stem = (
        f"uniform_array{array_number}"
        f"_n{n}_batch{batch_size}_numsamp{num_samples}"
        f"_chi{chi}_Z{p_arr.shape[1] + 1}_lenp{p_arr.shape[0]}"
        f"_svdeps{args.svd_eps}_utileps{1e-9}"
    )
    prefix = output_dir / stem
    prefix_tensor = scratch_dir / stem
    output_path = Path(f"{prefix}_region_{name}.npy")
    if output_path.exists():
        print(f"Output already exists: {output_path}\nSkipping job.")
        return

    def scan_body(_, key_batch_base):
        key_batch = split(key_batch_base, (len_p, batch_size))

        def p_step(carry, inputs):
            single_p, key_p = inputs
            if prime_region:
                single_plaq_active = batch_get_plaq_active_prime(key_p, n, single_p)
            else:
                single_plaq_active = batch_get_plaq_active(key_p, n, single_p)
            arr_ = region_tensor_set(name, n, single_p, single_plaq_active)

            if n <= 6:
                arr_for_prob = arr_
                rg_scale = jnp.zeros(arr_.shape[0], dtype=jnp.float64)
                if prime_region:
                    bound_t_for_contract = jnp.ones((1,), dtype=arr_.dtype)
                    use_bound = False
                else:
                    bound_t_for_contract = jnp.diag(T_tensor(single_p))
                    use_bound = True
            else:
                bound_t = kron_power(jnp.diag(T_tensor(single_p)), 2**recursive_times)
                coarse_lattice, rg_scale = recursive_coarse_grain(arr_, recursive_times)
                arr_for_prob, rg_scale = run_hotrg_pipeline(
                    coarse_lattice,
                    rg_scale,
                    split_quad=batch_split_quad,
                    first_x_step=lambda A0, B0, C0, D0: batch_first_HOTRGx(
                        A0, B0, C0, D0, chi, bound_t
                    ),
                    first_y_step=lambda A, B, C, D: batch_first_HOTRGy(
                        A, B, C, D, chi, bound_t
                    ),
                    x_step=lambda A, B, C, D: batch_HOTRGx(A, B, C, D, chi),
                    y_step=lambda A, B, C, D: batch_HOTRGy(A, B, C, D, chi),
                    combine_quad=batch_combine_quad,
                    num_xy_steps=num_xy_steps,
                    final_x_step=lambda A, B, C, D: batch_HOTRGx(A, B, C, D, chi),
                )
                bound_t_for_contract = jnp.ones((1,), dtype=arr_for_prob.dtype)
                use_bound = False

            if save_tensor:
                return carry, (rg_scale, arr_for_prob)

            x = arr_for_prob.shape[2]
            str_ini = einsum_strs_initial(x)
            str_col = einsum_strs_column(x)
            log_pr, prob = batch_log_prob_bulk(
                arr_for_prob,
                str_ini,
                str_col,
                bound_t_for_contract,
                use_bound,
            )
            return carry, ({name: log_pr + rg_scale}, {name: prob})

        if save_tensor:
            _, (rg_scale, arrs_over_p) = lax.scan(p_step, None, (p_arr, key_batch))
            return None, (rg_scale, arrs_over_p)

        _, (outs, probs) = lax.scan(p_step, None, (p_arr, key_batch))
        return None, (outs, probs)

    @jax.jit
    def scan_fn(keys):
        _, scan_out = jax.lax.scan(scan_body, None, keys)
        if save_tensor:
            return scan_out
        return jax.tree_util.tree_map(lambda x: jnp.transpose(x, (1, 0, 2)), scan_out)

    def run_scan(keys, do_timing=False):
        t0 = time.perf_counter()
        result = scan_fn(keys)
        if do_timing:
            jax.tree_util.tree_map(lambda x: x.block_until_ready(), result)
            print(f"scan + reshape runtime: {time.perf_counter() - t0:.3f}s")
        return result

    if save_tensor:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        rg_scale, arr_coarse_all = run_scan(scan_keys, do_timing=False)
        jnp.save(f"{prefix}_p_arr.npy", p_arr)
        jnp.save(f"{prefix_tensor}_region_{name}_arr_coarse.npy", arr_coarse_all)
        jnp.save(f"{prefix}_region_{name}_RG_scale.npy", rg_scale)
        print("Saved coarse tensors:", arr_coarse_all.shape)
        return

    log_pr, _ = run_scan(scan_keys, do_timing=False)
    idx = jnp.argwhere(jnp.isnan(log_pr[name]))
    print(idx)
    print(log_pr[name].shape)
    print(name, jnp.mean(log_pr[name]) / jnp.log(N))
    jnp.save(f"{prefix}_p_arr.npy", p_arr)
    jnp.save(f"{prefix}_region_{name}.npy", log_pr[name] / jnp.log(N))


if __name__ == "__main__":
    main()
