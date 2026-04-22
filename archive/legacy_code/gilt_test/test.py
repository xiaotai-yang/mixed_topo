#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ---------------------------------------------------------------------
#  Environment & imports
# ---------------------------------------------------------------------
import os, time, argparse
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

def normalized_e_k(n, T=0.31):
    # compute unnormalized values
    k_range = jnp.arange(n)
    e_vals = jnp.exp(jnp.cos(2 * jnp.pi * k_range / n) / T)
    # normalize
    e_vals /= e_vals.sum()
    return e_vals

# =====================================================================
def main() -> None:
    # ---------- command‑line switchboard -----------------------------
    parser = argparse.ArgumentParser(
        description="Compute domain‑wall M1 CMI via batched HOTRG / Metropolis"
    )
    parser.add_argument("--n", type=int, default=8,
                        help="Lattice parameter (power of 2)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Parallel chains per JAX launch")
    parser.add_argument("--num-samples", type=int, default=3,
                        help="Total chains (grouped into batches)")
    parser.add_argument("--p-arr", type=float, nargs="+",
                        default= [normalized_e_k(6)[1:]], help="List of p values")
    parser.add_argument("--chi", type=int, default=36,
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
    #log2n = int(math.log2(n))
    recursive_times = int(math.log2(math.log(chi, N)))
    def scan_body(_, key_batch_base):
        key_batch = split(key_batch_base, (len_p, batch_size))

        def p_step(carry, inputs):
            single_p, key_p = inputs
            single_plaq_active = batch_get_plaq_active(key_p, n, single_p)
            out, prob = {}, {}
            arr_ = batch_tensor_set_bulk(n, single_p, single_plaq_active, False)

            L, RG_scale = recursive_coarse_grain(arr_, recursive_times)
            A, B, C, D, rg = batch_split_quad(L);
            RG_scale += rg

            while(A.shape[1] > 1):
                A, B, C, D, rg = batch_HOTRGx(A, B, C, D, chi);
                RG_scale += rg
                A, B, C, D, rg = batch_HOTRGy(A, B, C, D, chi);
                RG_scale += rg
            rg_ABCD = jnp.log(jnp.einsum("abcd, cefg, hdij, igkl->", jnp.squeeze(A), jnp.squeeze(B), jnp.squeeze(C), jnp.squeeze(D)))
            exact_ABCD, _ = batch_log_prob_bulk(arr_, einsum_strs_initial(n), einsum_strs_column(n))

            out["rg"] = rg_ABCD + RG_scale
            out["exact"] = exact_ABCD

            return carry, (out,)

        _, (outs,) = lax.scan(p_step, None, (p_arr, key_batch))

        return None, (outs, )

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


    log_Pr = run_scan(scan_keys, do_timing=False)
    print(log_Pr)


# ---------------------------------------------------------------------
if __name__ == "__main__":
    main()
