#!/usr/bin/env python3

import argparse
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, vmap

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tensor_contraction import *


jax.config.update("jax_enable_x64", True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute log-probabilities from saved coarse tensors"
    )
    parser.add_argument("--n", type=int, default=16, help="Lattice parameter (power of 2)")
    parser.add_argument("--batch-size", type=int, default=1, help="Parallel chains per JAX launch")
    parser.add_argument("--num-samples", type=int, default=1, help="Total chains (grouped into batches)")
    parser.add_argument("--chi", type=int, default=8, help="HOTRG bond dimension chi")
    parser.add_argument("--array-number", type=int, default=1, help="Array-task ID for seeding and filenames")
    parser.add_argument("--region", type=str, default="ABC_M1")
    parser.add_argument("--svd_eps", type=float, default=1e-30)
    parser.add_argument("--utileps", type=float, default=1e-9)
    parser.add_argument(
        "--p-arr",
        type=float,
        nargs="+",
        default=None,
        help="Probabilities used by the coarse-tensor run; must match exactly",
    )
    parser.add_argument("--T", type=float, default=0.30)
    parser.add_argument("--xA_size", type=int, default=1)
    parser.add_argument("--xB_size", type=int, default=1)
    parser.add_argument("--xC_size", type=int, default=1)
    parser.add_argument("--yA_size", type=int, default=1)
    parser.add_argument("--yB_size", type=int, default=1)
    parser.add_argument("--yC_size", type=int, default=1)
    parser.add_argument("--mapmode", type=str, default="scan", help="Mapping mode: vmap or scan")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "calculation_output" / "uniform",
        help="Directory containing RG scales and receiving log-probability arrays",
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=PROJECT_ROOT / "calculation_output" / "uniform_scratch",
        help="Directory containing saved coarse tensors",
    )
    args = parser.parse_args()

    if args.batch_size <= 0 or args.num_samples <= 0:
        parser.error("--batch-size and --num-samples must both be positive")
    if args.num_samples % args.batch_size != 0:
        parser.error("--num-samples must be divisible by --batch-size")
    if args.mapmode not in {"scan", "vmap"}:
        parser.error("--mapmode must be one of: scan, vmap")
    output_dir = args.output_dir.expanduser().resolve()
    scratch_dir = args.scratch_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    p_values = args.p_arr or [
        0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
        0.105, 0.11, 0.115, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18, 0.20,
    ]
    if any(p < 0.0 or p > 0.5 for p in p_values):
        parser.error("--p-arr values must lie in [0, 0.5]")
    p_arr = jnp.asarray(p_values, dtype=jnp.float64).reshape((-1, 1))

    stem = (
        f"uniform_array{args.array_number}"
        f"_n{args.n}_batch{args.batch_size}_numsamp{args.num_samples}"
        f"_chi{args.chi}_Z{p_arr.shape[1] + 1}_lenp{p_arr.shape[0]}"
        f"_svdeps{args.svd_eps}_utileps{args.utileps}"
    )
    prefix_arr = scratch_dir / stem
    prefix = output_dir / stem
    logpr_path = Path(f"{prefix}_region_{args.region}_logPr.npy")
    if logpr_path.exists():
        print(f"Output already exists: {logpr_path}\nSkipping job.")
        return

    arr_path = f"{prefix_arr}_region_{args.region}_arr_coarse.npy"
    rg_path = f"{prefix}_region_{args.region}_RG_scale.npy"
    p_path = f"{prefix}_p_arr.npy"
    print(f"Loading coarse tensor from:\n  {arr_path}")
    arr_all = jnp.load(arr_path)
    rg_scale = jnp.load(rg_path)
    p_arr = jnp.load(p_path)
    N = p_arr[0].shape[0] + 1

    def per_entry(arr_bp):
        x = arr_bp.shape[2]
        str_ini = einsum_strs_initial(x)
        str_col = einsum_strs_column(x)
        return batch_log_prob_bulk(
            arr_bp,
            str_ini,
            str_col,
            jnp.ones((1,), dtype=arr_bp.dtype),
            False,
        )

    if args.mapmode == "vmap":
        per_batch = jax.jit(vmap(vmap(per_entry, in_axes=0, out_axes=0), in_axes=0, out_axes=0))
        log_pr, prob = per_batch(arr_all)
    else:
        def scan_over_p(arr_b):
            def body(carry, arr_bp):
                out, prob = per_entry(arr_bp)
                return carry, (out, prob)

            _, (outs, probs) = lax.scan(body, None, arr_b)
            return outs, probs

        def scan_over_batches(arr_all_):
            def body(carry, arr_b):
                outs, probs = scan_over_p(arr_b)
                return carry, (outs, probs)

            _, (outs_b, probs_b) = lax.scan(body, None, arr_all_)
            return outs_b, probs_b

        log_pr, prob = jax.jit(scan_over_batches)(arr_all)

    log_pr = log_pr / jnp.log(N)
    log_pr += rg_scale / jnp.log(N)
    jnp.save(logpr_path, log_pr)

    idx_nan = jnp.argwhere(jnp.isnan(log_pr))
    print(f"NaN indices: {np.array(idx_nan)}")
    print(f"Mean logPr: {float(jnp.mean(log_pr))}")


if __name__ == "__main__":
    main()
