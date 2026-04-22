import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec, ticker
import matplotlib as mpl


# ------------------------------------------------------------------
# 1) load & average the original (“global”) data for M1 & P0
# ------------------------------------------------------------------
n_list       = [3, 4]
batch_list   = [20, 2]
numsamp_list = [2500, 500]

CMI_M1 = {}
ERR_M1 = {}
CMI_P0 = {}
ERR_P0 = {}

for n, bs, ns in zip(n_list, batch_list, numsamp_list):
    # pick your array indices as before
    if   n==3: idxs = np.arange(40)
    elif n==4: idxs = np.arange(200)


    M1_runs, P0_runs = [], []
    s1_runs, s0_runs = [], []
    for i in idxs:
        pre = f"domain_wall_m1_data/array{i}_n{n}_batch{bs}_numsamp{ns}_Z5"
        if not all(os.path.exists(f"{pre}_{k}.npy") for k in ("M1_c","std_M1_c","P0_c","std_P0_c")):
            continue
        M1_runs.append(np.load(f"{pre}_M1_c.npy"))
        s1_runs.append(np.load(f"{pre}_std_M1_c.npy"))
        P0_runs.append(np.load(f"{pre}_P0_c.npy"))
        s0_runs.append(np.load(f"{pre}_std_P0_c.npy"))
    if not M1_runs:
        continue

    M1_arr = np.vstack(M1_runs)
    s1_arr = np.vstack(s1_runs)
    P0_arr = np.vstack(P0_runs)
    s0_arr = np.vstack(s0_runs)
    nruns = M1_arr.shape[0]

    # mean & propagated error
    μ1 = M1_arr.mean(axis=0)
    ε1 = np.sqrt((s1_arr**2).sum(axis=0)) / np.sqrt(ns) / nruns
    μ0 = P0_arr.mean(axis=0)
    ε0 = np.sqrt((s0_arr**2).sum(axis=0)) / np.sqrt(ns) / nruns

    # pad to length 25
    CMI_M1[n] = μ1
    ERR_M1[n] = ε1
    CMI_P0[n] = μ0
    ERR_P0[n] = ε0

CMI_M1_RG = {}
ERR_M1_RG = {}
CMI_P0_RG = {}
ERR_P0_RG = {}
n_list_RG       = [4, 4, 6, 6, 6, 8, 8, 8, 10, 10, 12, 12, 12, 14, 16, 16, 16, 16, 16]
batch_list_RG   = [10, 2, 1, 1, 1, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
numsamp_list_RG = [1000, 200, 50, 50, 50, 300, 50, 15, 50, 20, 30, 20, 10, 10, 150, 150, 25, 15, 15]
chi_list        = [12, 16, 14, 16, 18, 12, 16, 18, 14, 16, 12, 14, 16, 16, 11, 12, 13, 14, 16]

for n, chi,  bs, ns in zip(n_list_RG, chi_list, batch_list_RG, numsamp_list_RG):
    # pick your array indices as before
    idxs = np.arange(800) + 1
    M1_runs, P0_runs = [], []
    s1_runs, s0_runs = [], []
    for i in idxs:
        pre = f"domain_wall_m1_data/local_array{i}_n{n}_batch{bs}_numsamp{ns}_chi{chi}"
        if not all(os.path.exists(f"{pre}_{k}.npy") for k in ("M1","std_M1","P0","std_P0")):
            continue
        M1_runs.append(np.load(f"{pre}_M1.npy"))
        s1_runs.append(np.load(f"{pre}_std_M1.npy"))
        P0_runs.append(np.load(f"{pre}_P0.npy"))
        s0_runs.append(np.load(f"{pre}_std_P0.npy"))
    if not M1_runs:
        continue

    M1_arr = np.vstack(M1_runs)
    s1_arr = np.vstack(s1_runs)
    P0_arr = np.vstack(P0_runs)
    s0_arr = np.vstack(s0_runs)
    nruns = M1_arr.shape[0]

    # mean & propagated error
    μ1 = M1_arr.mean(axis=0)
    ε1 = np.sqrt((s1_arr**2).sum(axis=0)) / np.sqrt(ns) / nruns
    μ0 = P0_arr.mean(axis=0)
    ε0 = np.sqrt((s0_arr**2).sum(axis=0)) / np.sqrt(ns) / nruns

    # pad to length 25
    CMI_M1_RG[n, chi] = μ1
    ERR_M1_RG[n, chi] = ε1
    CMI_P0_RG[n, chi] = μ0
    ERR_P0_RG[n, chi] = ε0
print(CMI_M1_RG)
'''
# ------------------------------------------------------------------
# 4) apply your LaTeX/serif styles
# ------------------------------------------------------------------
mpl.rcParams['font.family']      = 'serif'
mpl.rcParams['font.serif']       = ['Latin Modern Roman','Computer Modern Roman']
mpl.rcParams['mathtext.fontset'] = 'cm'
mpl.rcParams.update({
    'font.size':       14,
    'axes.titlesize':  16,
    'axes.labelsize':  16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 12,
    'figure.titlesize':18,
})
mpl.rcParams['figure.constrained_layout.use'] = True
plt.rcParams['axes.linewidth']      = 1.5
plt.rcParams['xtick.major.width']   = 1.5
plt.rcParams['ytick.major.width']   = 1.5

fmt2 = ticker.FormatStrFormatter('%.2f')
'''
# ------------------------------------------------------------------
# 5) Figure 1: broken‐axis CMI for M1
# ------------------------------------------------------------------
fig, axL = plt.subplots(
    1,1, figsize=(6,8), sharey=True,
)
# plot original n‐curves

for n in [3, 4]:
    if n not in CMI_M1: continue
    y, e = CMI_M1[n], ERR_M1[n]
    axL.errorbar(n, y, yerr=e, fmt='o-', ms=3, capsize=3, label=f"n={n}", alpha = 0.5)

for (n, chi) in zip(n_list_RG, chi_list):
    print(n, chi)
    y, e = CMI_M1_RG[n, chi], ERR_M1_RG[n, chi]
    axL.errorbar(n, y, yerr=e, fmt='o-', ms=3, capsize=3, label=f"n={n}_chi={chi}", alpha = 0.5)

# broken‐axis styling
axL.set_xlabel("r", fontsize=28)
axL.set_ylabel(r"$\delta_{1}$", fontsize=28)
axL.set_title("Violation of M1", fontsize=28)
axL.spines['right'].set_visible(False)
axL.tick_params(labelright=False)
axL.grid(True)
axL.legend()
plt.savefig("CMI_M1_vs_p_with_new.png")
plt.show()

fig, axL = plt.subplots(
    1,1, figsize=(6,8), sharey=True,
)
for n in [3, 4]:
    if n not in CMI_M1: continue
    y, e = CMI_M1[n], ERR_M1[n]
    axL.errorbar(n, np.log(y), yerr=1/y*e, fmt='o-', ms=3, capsize=3, label=f"n={n}", alpha = 0.5)

for (n, chi) in zip(n_list_RG, chi_list):
    if chi == 16:
        y, e = CMI_M1_RG[n, chi], ERR_M1_RG[n, chi]
        axL.errorbar(n, np.log(y), yerr=1/y*e, fmt='o-', ms=3, capsize=3, label=f"n={n}_chi={chi}", alpha = 0.5)

# broken‐axis styling
axL.set_xlabel("r", fontsize=28)
axL.set_ylabel(r"$\log\delta_{1}$", fontsize=28)
axL.set_title("Violation of M1", fontsize=28)
axL.spines['right'].set_visible(False)
axL.tick_params(labelright=False)
axL.grid(True)
axL.legend()
plt.savefig("CMI_M1_vs_p_with_new.png")
plt.show()

# ---- Figure 2: CMI for P0 ----
fig, bxL = plt.subplots(1, 1, figsize=(6, 8))

# original P0
for n in [3, 4]:
    if n not in CMI_P0:
        continue
    y, e = CMI_P0[n], ERR_P0[n]
    bxL.errorbar(n, y, yerr=e, fmt='o-', capsize=3, label=f"n={n}", alpha = 0.5)  # keep
    # bxL.errorbar(n, y, yerr=e, fmt='o-', capsize=3)  # <-- remove this

for (n, chi) in zip(n_list_RG, chi_list):

    y, e = CMI_P0_RG[n, chi], ERR_P0_RG[n, chi]
    bxL.errorbar(n, y, yerr=e, fmt='o-', capsize=3, label=f"n={n}_chi={chi}", alpha = 0.5)  # keep
    # bxL.errorbar(n, y, yerr=e, fmt='o-', capsize=3)  # <-- remove this

bxL.set_xlabel("r", fontsize=24)
bxL.set_ylabel(r"$\delta_{0}$", fontsize=24)
bxL.set_title("Violation of P0", fontsize=24)
bxL.grid(True)
bxL.legend()
plt.savefig("CMI_P0_vs_n_with_new.png")
plt.show()
