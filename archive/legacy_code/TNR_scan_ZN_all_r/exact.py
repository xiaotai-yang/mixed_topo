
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
    parser.add_argument("--n", type=int, default=3, help="Lattice parameter (power of 2)")
    parser.add_argument("--batch-size", type=int, default=1, help="Parallel chains per JAX launch")
    parser.add_argument("--num-samples", type=int, default=1, help="Total chains (grouped into batches)")
    parser.add_argument("--array-number", type=int, default=1, help="SLURM array-task ID (seeding & filenames)")
    parser.add_argument("--N", type=int, default=6)
    parser.add_argument("--region", type=str, default="BC")
    parser.add_argument("--T", type=float, default=0.30)
    parser.add_argument("--xA_size", type=int, default=1)
    parser.add_argument("--xB_size", type=int, default=1)
    parser.add_argument("--xC_size", type=int, default=1)
    parser.add_argument("--yA_size", type=int, default=1)
    parser.add_argument("--yB_size", type=int, default=1)
    parser.add_argument("--yC_size", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    parser.add_argument("--mode", type=str, default="exact")
    args = parser.parse_args()

    # ---------- unpack ------------------------------------------------
    n = args.n
    T = [0.1,]
    xA = args.xA_size ; xB = args.xB_size ; xC = args.xC_size
    yA = args.yA_size ; yB = args.yB_size ; yC = args.yC_size
    N = args.N
    batch_size = args.batch_size
    num_samples = args.num_samples
    p_arr = jnp.array([[i * 0.01] for i in range(1, 16)] + [[0.17], [0.20], [0.25]])
    p_arr = vmap(normalized_e_k, in_axes=(None, 0))(N, jnp.array(T))[:, 1:]
    print(p_arr.shape)
    array_number = args.array_number
    num_batches = num_samples // batch_size
    len_p = len(p_arr)
    N = p_arr[0].shape[0] + 1
    name = args.region
    mode = args.mode
    # ---------- build output paths & early exit if present ------------
    data_dir = Path("../domain_wall_m1_data")
    Z = p_arr.shape[1] + 1  # equals N
    prefix = data_dir / (
        f"array{array_number}_n{n}_batch{batch_size}_numsamp{num_samples}_Z{Z}_lenp{len_p}"
    )
    p_arr_path   = Path(f"{prefix}_p_arr.npy")
    region_path  = Path(f"{prefix}_region_{name}.npy")

    # ---------- proceed only if not skipped ---------------------------
    scan_keys = split(PRNGKey(array_number), num_batches)

    def _build_region_tensors(region: str, n, p, plaq_active):
        print(region)
        if region == "AB":
            return batch_tensor_set_AB(n, p, plaq_active)
        elif region == "B":
            return batch_tensor_set_B(n, p, plaq_active, True)
        elif region == "AB_P0":
            return batch_tensor_set_B(n, p, plaq_active, False)
        elif region == "ABC":
            return batch_tensor_set_bulk(n, p, plaq_active, False)
        elif region == "BC":
            return batch_tensor_set_bulk(n, p, plaq_active, True)
        else:
            raise ValueError(f"Unknown region: {region}")

    @partial(jax.jit, static_argnums=(0, 1))  # region and mode are static
    def run_scan(region, mode, keys):
        # region is captured by the inner functions below

        def body(carry, key_batch_base):
            key_batch = split(key_batch_base, (len_p, batch_size))

            def p_step(carry, inputs):
                single_p, key_p = inputs
                print(single_p)
                plaq = batch_get_plaq_active(key_p, n, single_p)
                arr  = _build_region_tensors(region, n, single_p, plaq)
                print(arr.shape)
                arr = arr.at[:, :, 0].set(jnp.einsum('yzijkl, ia->yzajkl', arr[:, :, 0], inverse_boundary_T(single_p)))
    

                x = arr.shape[2]
                str_ini = einsum_strs_initial(x)
                str_col = einsum_strs_column(x)

                out_val, prob_val = batch_log_prob_bulk(arr, str_ini, str_col)
                return carry, (out_val, prob_val)

            # xs can be any pytree; here it’s a tuple
            return lax.scan(p_step, None, (p_arr, key_batch))

        # outer scan over batches of keys
        _, (outs, probs) = lax.scan(body, None, keys)
        # e.g. reshape/transpose here if you like
        return outs

    # usage:
    log_Pr = run_scan(name, mode, scan_keys)
    

    print(log_Pr.shape)
    print(name, jnp.mean(log_Pr) / jnp.log(N))

    # Ensure directory exists and save
    data_dir.mkdir(parents=True, exist_ok=True)
    print(p_arr.shape)
    _atomic_save(p_arr_path, p_arr)
    _atomic_save(region_path, jnp.mean(log_Pr / jnp.log(N), axis =(0, -1)))


# ---------------------------------------------------------------------
if __name__ == "__main__":
    main()
