import jax
import jax.numpy as jnp
from M1_coord_index import *
# ——— import your original functions here ———
# from your_module import (
#     is_coord_valid_B, coord_to_index_B, index_to_coord_B,
#     is_coord_valid_AB, get_global_index_from_coord, get_coord_from_global_index
# )

def test_region_B(n):
    print(f"--- Region B (n={n}) ---")
    for i in range(3*n):
        for j in range(2*n-1):
            # 1) skip invalid coords
            if not bool(is_coord_valid_B(i, j, n)):
                continue
            # 2) test round-trip
            idx = coord_to_index_B(i, j, n)
            i2, j2 = index_to_coord_B(idx, n)
            ok = (int(i2)==i and int(j2)==j)
            print(f"(B)({i:2d},{j:2d}) → idx={int(idx):3d} → ({int(i2):2d},{int(j2):2d})"
                  + (" ✅" if ok else "  ❌"))

def test_region_AB(n):
    print(f"--- Region AB (n={n}) ---")
    num_plaq_main = 14 * n * n - 4 * n
    # middle edges count = 3*(n−2)
    num_middle    = 3 * (n - 2)
    for i in range(5*n):
        for j in range(3*n-1):
            # 1) skip invalid coords
            if not bool(is_coord_valid_AB(i, j, n)):
                continue
            # 2) test round-trip
            gidx = get_global_index_from_coord(i, j, n, num_plaq_main, num_middle)
            # here gidx should always be ≥0
            i2, j2 = get_coord_from_global_index(n, gidx, num_plaq_main, num_middle)
            ok = (int(i2)==i and int(j2)==j)
            print(f"(AB)({i:2d},{j:2d}) → gidx={int(gidx):4d} → ({int(i2):2d},{int(j2):2d})"
                  + (" ✅" if ok else "  ❌"))

if __name__ == "__main__":
    test_region_B(4)
    test_region_AB(4)
