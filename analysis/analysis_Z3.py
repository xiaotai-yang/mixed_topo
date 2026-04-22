import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3‑D projection)



'''
# ------------------------------------------------------------------
# Load the uploaded Z3 data
# ------------------------------------------------------------------
p_arr   = np.load("/mnt/data/array1_n4_batch2_numsamp50_Z3_p_arr_c.npy")  # shape (N, 2) with columns p1, p2
M1      = np.load("/mnt/data/array1_n4_batch2_numsamp50_Z3_M1_c.npy")     # shape (N,)
P0      = np.load("/mnt/data/array1_n4_batch2_numsamp50_Z3_P0_c.npy")     # shape (N,)
std_M1  = np.load("/mnt/data/array1_n4_batch2_numsamp50_Z3_std_M1_c.npy") # shape (N,)
std_P0  = np.load("/mnt/data/array1_n4_batch2_numsamp50_Z3_std_P0_c.npy") # shape (N,)

p1 = p_arr[:, 0]
p2 = p_arr[:, 1]

# ------------------------------------------------------------------
# Figure 1: 3‑D scatter of M1 violation with vertical error bars
# ------------------------------------------------------------------
fig1 = plt.figure(figsize=(8, 6))
ax1 = fig1.add_subplot(111, projection="3d")

ax1.scatter(p1, p2, M1, marker="o")

# Add vertical (z‑axis) error bars for each point
for x, y, z, err in zip(p1, p2, M1, std_M1):
    ax1.plot([x, x], [y, y], [z - err, z + err])

ax1.set_xlabel(r"$p_1$")
ax1.set_ylabel(r"$p_2$")
ax1.set_zlabel(r"$\delta_1$ (M1 violation)")
ax1.set_title("Z$_3$ toric code: M1 violation vs. $(p_1,p_2)$")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------------
# Figure 2: 3‑D scatter of P0 violation with vertical error bars
# ------------------------------------------------------------------
fig2 = plt.figure(figsize=(8, 6))
ax2 = fig2.add_subplot(111, projection="3d")

ax2.scatter(p1, p2, P0, marker="o")

for x, y, z, err in zip(p1, p2, P0, std_P0):
    ax2.plot([x, x], [y, y], [z - err, z + err])

ax2.set_xlabel(r"$p_1$")
ax2.set_ylabel(r"$p_2$")
ax2.set_zlabel(r"$\delta_0$ (P0 violation)")
ax2.set_title("Z$_3$ toric code: P0 violation vs. $(p_1,p_2)$")

plt.tight_layout()
plt.show()
'''

import os
import numpy as np
from matplotlib.lines import Line2D

def load_toric_data(n, batch_list, numsamp, array_range, data_dir):
    M1_runs = []; std_M1_runs = []
    P0_runs = []; std_P0_runs = []
    p_arr = None

    for batch in batch_list:
        for arr in array_range:
            prefix = f"array{arr}_n{n}_batch{batch}_numsamp{numsamp}_Z3"
            paths = {
                "M1":     os.path.join(data_dir, f"{prefix}_M1_c.npy"),
                "std_M1": os.path.join(data_dir, f"{prefix}_std_M1_c.npy"),
                "P0":     os.path.join(data_dir, f"{prefix}_P0_c.npy"),
                "std_P0": os.path.join(data_dir, f"{prefix}_std_P0_c.npy"),
                "p_arr":  os.path.join(data_dir, f"{prefix}_p_arr_c.npy")
            }
            # skip if any core file is missing
            if not all(os.path.exists(paths[k]) for k in ("M1","std_M1","P0","std_P0")):
                continue

            # load p_arr once
            if p_arr is None and os.path.exists(paths["p_arr"]):
                p_arr = np.load(paths["p_arr"])

            M1_runs.append(    np.load(paths["M1"])    )
            std_M1_runs.append(np.load(paths["std_M1"]))
            P0_runs.append(    np.load(paths["P0"])    )
            std_P0_runs.append(np.load(paths["std_P0"]))

    if not M1_runs:
        raise RuntimeError(f"No data found for n={n}")
    return (
        p_arr,
        np.vstack(M1_runs),
        np.vstack(std_M1_runs),
        np.vstack(P0_runs),
        np.vstack(std_P0_runs),
    )

# ——————————————————————————————————————————————
# now zip over your two parameter sets
# ——————————————————————————————————————————————

data_dir = "domain_wall_m1_data"

param_specs = [
    # (n,      batch_list, numsamp,  array_range)
    (3,      [50],       2000,      range(100)),
    (4,      [1],        50,        range(200)),
]

datasets = {}
for n, batch_list, numsamp, arr_range in param_specs:
    p_arr, M1_arr, std_M1_arr, P0_arr, std_P0_arr = load_toric_data(
        n, batch_list, numsamp, arr_range, data_dir
    )

    # compute means and propagated errors
    mu1  = M1_arr.mean(axis=0)
    err1 = np.sqrt((std_M1_arr**2).sum(axis=0)) / np.sqrt(numsamp * M1_arr.shape[0])
    mu0  = P0_arr.mean(axis=0)
    err0 = np.sqrt((std_P0_arr**2).sum(axis=0)) / np.sqrt(numsamp * P0_arr.shape[0])

    datasets[n] = {
        "p1":  p_arr[:,0],
        "p2":  p_arr[:,1],
        "mu1": mu1,  "err1": err1,
        "mu0": mu0,  "err0": err0,
    }

# now `datasets[3]` and `datasets[4]` hold your two runs

print("Loaded keys:", datasets.keys())
print("n=3  shape:", datasets[3]["mu1"].shape)
print("n=4  shape:", datasets[4]["mu1"].shape)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

specs = {
    3: dict(color="C0", alpha=0.7, label="n=3"),
    4: dict(color="C1", alpha=0.7, label="n=4"),
}

for n, spec in specs.items():
    p1 = datasets[n]["p1"]
    p2 = datasets[n]["p2"]
    z = datasets[n]["mu0"]

    # 1) filter to your region of interest AND one side of diagonal
    base_mask = (p1 + p2 <= 0.6) & (p1 <= p2)
    p1b, p2b, zb = p1[base_mask], p2[base_mask], z[base_mask]

    # 2) reflect those points across p1=p2
    p1r, p2r, zr = p2b, p1b, zb

    # 3) stack originals + reflected
    p1_all = np.concatenate([p1b, p1r])
    p2_all = np.concatenate([p2b, p2r])
    z_all = np.concatenate([zb, zr])

    # now plot the full symmetric trisurf
    surf = ax.plot_trisurf(
        p1_all, p2_all, z_all,
        color=spec["color"],
        alpha=spec["alpha"],
        edgecolor="none",
    )
    proxies = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=specs[n]["color"],
               markersize=10, alpha=specs[n]["alpha"])
        for n in (3, 4)
    ]
    ax.legend(proxies, [specs[n]["label"] for n in (3, 4)], title="batch n")

ax.set_xlabel(r"$p_1$")
ax.set_ylabel(r"$p_2$")
ax.set_zlabel(r"$\delta_{0}$ (P0 violation)")
ax.set_title("Z$_3$ toric code: P0 surface, symmetric across $p_1=p_2$")

plt.tight_layout()
plt.show()

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

specs = {
    3: dict(color="C0", alpha=0.7, label="n=3"),
    4: dict(color="C1", alpha=0.7, label="n=4"),
}

for n, spec in specs.items():
    p1 = datasets[n]["p1"]
    p2 = datasets[n]["p2"]
    z = datasets[n]["mu1"]
    print(z)
    # 1) filter to your region of interest AND one side of diagonal
    base_mask = (p1 + p2 <= 0.6) & (p1 <= p2)
    p1b, p2b, zb = p1[base_mask], p2[base_mask], z[base_mask]

    # 2) reflect those points across p1=p2
    p1r, p2r, zr = p2b, p1b, zb

    # 3) stack originals + reflected
    p1_all = np.concatenate([p1b, p1r])
    p2_all = np.concatenate([p2b, p2r])
    z_all = np.concatenate([zb, zr])

    # now plot the full symmetric trisurf
    surf = ax.plot_trisurf(
        p1_all, p2_all, z_all,
        color=spec["color"],
        alpha=spec["alpha"],
        edgecolor="none",
    )
    proxies = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=specs[n]["color"],
               markersize=10, alpha=specs[n]["alpha"])
        for n in (3, 4)
    ]
    ax.legend(proxies, [specs[n]["label"] for n in (3, 4)], title="batch n")

ax.set_xlabel(r"$p_1$")
ax.set_ylabel(r"$p_2$")
ax.set_zlabel(r"$\delta_{1}$ (M1 violation)")
ax.set_title("Z$_3$ toric code: M1 surface, symmetric across $p_1=p_2$")

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharey=True)

# Unpack the 2x2 array into individual axes
ax0, ax1 = axes[0]
ax2, ax3 = axes[1]

for n, (marker, color) in zip((3, 4), [("o", "C0"), ("s", "C1")]):
    p1  = datasets[n]["p1"]
    p2  = datasets[n]["p2"]
    mu0 = datasets[n]["mu0"]
    mu1 = datasets[n]["mu1"]

    # 1) slice at p1 = 0
    mask0    = np.isclose(p1, 1e-4)
    p2_0     = p2[mask0]
    mu0_0    = mu0[mask0]
    mu1_0    = mu1[mask0]
    order0   = np.argsort(p2_0)          # get sort order
    p2_0_s   = p2_0[order0]              # sorted p2
    mu0_0_s  = mu0_0[order0]             # mu0 in that order
    mu1_0_s  = mu1_0[order0]
    ax0.plot(
        p2_0_s, mu0_0_s,
        marker=marker, linestyle="-",
        color=color, label=f"$n={n}$"
    )

    ax1.plot(
        p2_0_s, mu1_0_s,
        marker=marker, linestyle="-",
        color=color, label=f"$n={n}$"
    )

    # 2) slice along p1 = p2
    maskd    = np.isclose(p1, p2)
    p_diag   = p1[maskd]                 # same as p2[maskd]
    mu0_diag = mu0[maskd]
    mu1_diag = mu1[maskd]
    orderd   = np.argsort(p_diag)
    p_diag_s = p_diag[orderd]
    mu0_d_s  = mu0_diag[orderd]
    mu1_d_s = mu1_diag[orderd]
    ax2.plot(
        p_diag_s, mu0_d_s,
        marker=marker, linestyle="--",
        color=color, label=f"$n={n}$"
    )
    ax3.plot(
        p_diag_s, mu1_d_s,
        marker=marker, linestyle="--",
        color=color, label=f"$n={n}$"
    )
extra_y = np.array([
    -1.37698641e-08,  2.64607292e-02,  4.33723366e-02,  1.88050104e-01,
     4.72084878e-01,  5.54796683e-01,  7.76368179e-01,  8.12098766e-01,
     6.52494066e-01,  6.35849413e-01,  4.79180884e-01,  3.65281480e-01,
     3.18202764e-01,  1.19772003e-01,  5.35431475e-02,  3.07489605e-02,
    -1.20937046e-02, -3.93938100e-03, -6.10807140e-03,  4.36662129e-03
])

# Inside your for loop, after the ax0.plot() for mu0_0_s:
ax0.plot(
    p2_0_s, extra_y,
    marker="^", linestyle=":",
    color="C2", label="chi=8, sample=400"
)
# cosmetics
ax0.set_title("Slice at $p_1 = 0$")
ax0.set_xlabel("$p_2$")
ax0.set_ylabel(r"$\delta_{0}$ (P0 violation)")
ax0.legend()

extra_y_ax1 = np.array([
    -1.31776654e-08,  1.61713955e-02,  4.84813311e-02,  1.80809501e-01,
     4.90083665e-01,  8.69372747e-01,  9.63148173e-01,  1.06556954e+00,
     1.29711984e+00,  1.49278497e+00,  1.37571848e+00,  1.29563145e+00,
     1.23629128e+00,  1.15767586e+00,  1.07750178e+00,  1.03583674e+00,
     1.01026134e+00,  1.00476830e+00,  1.01054179e+00,  1.00479069e+00
])
ax1.plot(
    p2_0_s, extra_y_ax1,
    marker="^", linestyle=":",
    color="C2", label="chi=8, sample=400"
)
ax1.set_title("Slice at $p_1 = 0$")
ax1.set_xlabel("$p_2$")
ax1.set_ylabel(r"$\delta_{1}$ (M1 violation)")
ax1.legend()

ax2.set_title("P0 Slice along $p_1 = p_2$")
ax2.set_xlabel("$p$")
ax2.legend()

ax3.set_title("M1 Slice along $p_1 = p_2$")
ax3.set_xlabel("$p$")
ax3.legend()

fig.suptitle("2D Cross‐sections of P0‐violation for $n=3,4$")
plt.tight_layout()
plt.show()