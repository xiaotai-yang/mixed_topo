from tqdm.auto import tqdm
from util_P0 import *
from P0_tensor_contraction import *
from P0_prob import *
from P0_metropolis import *
from jax import vmap
import argparse

def main():
    parser = argparse.ArgumentParser(description="Compute domain-wall M1 CMI via batched Metropolis")
    parser.add_argument("--n",           type=int,   default=4,
                        help="Lattice parameter n")
    parser.add_argument("--l",           type=int,   default=1,)
    parser.add_argument("--m",           type=int,   default=1,)
    parser.add_argument("--batch-size",  type=int,   default=100,
                        help="Number of parallel chains")
    parser.add_argument("--num-samples", type=int,   default=10000,
                        help="Length of each Metropolis chain")
    parser.add_argument("--p-arr",       type=float, nargs="+",
                        default=[0.02, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14,0.15, 0.16, 0.18, 0.2, 0.3, 0.4],
                        help="List of p values to sweep over")
    parser.add_argument("--array-number", type=int,  default=5,
                        help="SLURM array task ID (for seeding & filenames)")
    args = parser.parse_args()

    n            = args.n
    l            = args.l
    m            = args.m
    batch_size   = args.batch_size
    num_samples  = args.num_samples
    p_arr        = jnp.array(args.p_arr)
    array_number = args.array_number

    xbc, ybc = (2 * l + m) * n, (2 * l + m) * n
    xabc, yabc = (4 * l + m) * n, (4 * l + m) * n

    str_ini_bc, str_column_bc = einsum_strs_initial((2 * l + m) * n), einsum_strs_column((2 * l + m) * n)
    str_ini_abc, str_column_abc = einsum_strs_initial((4 * l + m) * n), einsum_strs_column((4 * l + m) * n)

    # used for AB
    str_col_AB = einsum_P0_col(n, 2)
    str_shrink_AB = einsum_P0_shrink(n, 1, 2)
    str_expand_AB = einsum_P0_expand(n, 1, 2)

    # used for B
    str_B_col = einsum_P0_col(n, 1)
    str_shrink_B = einsum_P0_shrink(n, 1, 1)
    str_expand_B = einsum_P0_expand(n, 1, 1)

    # storage for each p
    w_b   = []
    w_bc  = []
    w_ab  = []
    w_abc = []

    # loop over p values
    for i, p in enumerate(p_arr):
        # derive four base keys from (array_number, i)
        base_seed = array_number * len(p_arr) * 4
        kB_, kBC_, kAB_, kABC_ = (
            PRNGKey(base_seed + 4*i + 0),
            PRNGKey(base_seed + 4*i + 1),
            PRNGKey(base_seed + 4*i + 2),
            PRNGKey(base_seed + 4*i + 3),
        )
        for i in range(array_number):
            kB_ = split(kB_)[0]; kBC_ = split(kBC_)[0]; kAB_ = split(kAB_)[0]; kABC_ = split(kABC_)[0]
        keyB   = split(kB_,   batch_size)
        keyBC  = split(kBC_,  batch_size)
        keyAB  = split(kAB_,  batch_size)
        keyABC = split(kABC_, batch_size)

        # run all four batched samplers
        wb,   keyB   = batch_metro_annulus (n,     p, num_samples, keyB,   str_ini_bc, str_column_bc, str_shrink_B, str_B_col, str_expand_B)
        wbc,  keyBC  = batch_metro_bulk(xbc,  ybc, p, num_samples, keyBC,  str_ini_bc, str_column_bc)
        wabc, keyABC = batch_metro_bulk(xabc, yabc,p, num_samples, keyABC, str_ini_abc, str_column_abc)
        wab,  keyAB  = batch_metro_annulus (n,     p, num_samples, keyAB,  str_ini_abc, str_column_abc, str_shrink_AB, str_col_AB, str_expand_AB)

        # collect
        w_b.append(wb)
        w_bc.append(wbc)
        w_ab.append(wab)
        w_abc.append(wabc)

    # build a filename prefix with all the parameters + array_number
    prefix = (f"domain_wall_p0/array{array_number}"
              f"_n{n}"
              f"_batch{batch_size}"
              f"_numsamp{num_samples}")

    # save them
    jnp.save(f"{prefix}_w_b.npy",   jnp.array(w_b))
    jnp.save(f"{prefix}_w_bc.npy",  jnp.array(w_bc))
    jnp.save(f"{prefix}_w_ab.npy",  jnp.array(w_ab))
    jnp.save(f"{prefix}_w_abc.npy", jnp.array(w_abc))
    jnp.save(f"{prefix}_p_arr.npy", p_arr)

if __name__ == "__main__":
    main()