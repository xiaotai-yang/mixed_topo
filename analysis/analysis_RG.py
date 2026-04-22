import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec, ticker
import matplotlib as mpl

# ------------------------------------------------------------------
# 0) the p‐grid (length 25) used everywhere
# ------------------------------------------------------------------
p = np.array([
    0., 0.01, 0.02, 0.03, 0.04, 0.05,
    0.06, 0.07, 0.08, 0.09, 0.10, 0.11,
    0.12, 0.13, 0.14, 0.15, 0.16, 0.18,
    0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50
])
maskL = p <= 0.2
maskR = (p > 0.2) & (p <= 0.25)



# ------------------------------------------------------------------
# 1) load & average the original (“global”) data for M1 & P0
# ------------------------------------------------------------------
n_list       = [4, 6, 8]
batch_list   = [100, 50, 2]
numsamp_list = [400000,10000, 200]

CMI_M1 = {}
ERR_M1 = {}
CMI_P0 = {}
ERR_P0 = {}

for n, bs, ns in zip(n_list, batch_list, numsamp_list):
    # pick your array indices as before
    if   n==4: idxs = np.arange(6)
    elif n==5: idxs = np.arange(101)
    elif n==6: idxs = np.arange(151)
    elif n==7: idxs = np.arange(500)
    else:      idxs = np.arange(100)

    M1_runs, P0_runs = [], []
    s1_runs, s0_runs = [], []
    for i in idxs:
        pre = f"domain_wall_m1_data/array{i}_n{n}_batch{bs}_numsamp{ns}"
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
    CMI_M1[n] = np.concatenate(([0.], μ1, [1.]))
    ERR_M1[n] = np.concatenate(([0.], ε1, [0.]))
    CMI_P0[n] = np.concatenate(([0.], μ0, [1.]))
    ERR_P0[n] = np.concatenate(([0.], ε0, [0.]))

np.save("CMI_M1_n8.npy", CMI_M1[8])
np.save("ERR_M1_n8.npy", ERR_M1[8])
np.save("CMI_P0_n8.npy", CMI_P0[8])
np.save("ERR_P0_n8.npy", ERR_P0[8])

# ------------------------------------------------------------------
CMI_M1_RG = {}
ERR_M1_RG = {}
CMI_P0_RG = {}
ERR_P0_RG = {}
n_list_RG       = [8, 8, 16, 16, 32, 32, 64, 128]
batch_list_RG   = [50, 20, 10, 10, 5, 2, 1, 1]
numsamp_list_RG = [5000, 200, 100, 100, 100, 50, 16, 2]
chi_list = [4, 6, 4, 6, 6, 7, 8, 8, 8]
for n, chi,  bs, ns in zip(n_list_RG, chi_list, batch_list_RG, numsamp_list_RG):
    # pick your array indices as before
    if   n == 8 and chi==4: idxs = np.arange(20)+1
    elif (chi==7 & n == 64): idxs = np.arange(200)+1
    elif n == 128: idxs = np.arange(126)+1
    else: idxs = np.arange(250) + 1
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
    CMI_M1_RG[n, chi] = np.concatenate(([0.], μ1, [1.]))
    ERR_M1_RG[n, chi] = np.concatenate(([0.], ε1, [0.]))
    CMI_P0_RG[n, chi] = np.concatenate(([0.], μ0, [1.]))
    ERR_P0_RG[n, chi] = np.concatenate(([0.], ε0, [0.]))

np.save("CMI_M1_RG.npy_n16_chi6", CMI_M1_RG[16, 6])
np.save("ERR_M1_RG.npy_n16_chi6", ERR_M1_RG[16, 6])
np.save("CMI_P0_RG.npy_n16_chi6", CMI_P0_RG[16, 6])
np.save("ERR_P0_RG.npy_n16_chi6", ERR_P0_RG[16, 6])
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

# ------------------------------------------------------------------
# 5) Figure 1: broken‐axis CMI for M1
# ------------------------------------------------------------------
fig, (axL, axR) = plt.subplots(
    1,2, figsize=(6,8), sharey=True,
    gridspec_kw={'width_ratios':[8,1],'wspace':.05},
    constrained_layout=True
)
# plot original n‐curves

for n in [4, 6, 8]:
    if n not in CMI_M1: continue
    y, e = CMI_M1[n], ERR_M1[n]
    axL.errorbar(p[maskL], y[maskL], yerr=e[maskL], fmt='o-', ms=3, capsize=3, label=f"n={n}")
    axR.errorbar(p[maskR], y[maskR], yerr=e[maskR], fmt='o-', ms=3, capsize=3)

for (n, chi) in zip(n_list_RG, chi_list):
    y, e = CMI_M1_RG[n, chi], ERR_M1_RG[n, chi]
    axL.errorbar(p[maskL], y[maskL], yerr=e[maskL], fmt='o-', ms=3, capsize=3, label=f"n={n}_chi={chi}")
    axR.errorbar(p[maskR], y[maskR], yerr=e[maskR], fmt='o-', ms=3, capsize=3)

# broken‐axis styling
axL.set_xlim(0,0.2);  axR.set_xlim(0.2,0.5)
axL.set_xlabel("Error rate", fontsize=28)
axL.set_ylabel(r"$\delta_{1}$", fontsize=28)
axL.set_title("Violation of M1", fontsize=28)
axL.spines['right'].set_visible(False)
axR.spines['left'].set_visible(False)
axL.tick_params(labelright=False); axR.tick_params(labelleft=False)
d=.015; kw=dict(color='k',clip_on=False)
axL.plot((1-d,1+d),(-d,+d), transform=axL.transAxes, **kw)
axL.plot((1-d,1+d),(1-d,1+d), transform=axL.transAxes, **kw)
axR.plot((-d,+d),(-d,+d), transform=axR.transAxes, **kw)
axR.plot((-d,+d),(1-d,1+d), transform=axR.transAxes, **kw)
axL.set_xticks([0,.05,.1,.15,.2]); axR.set_xticks([.5])
axL.xaxis.set_major_formatter(fmt2); axR.xaxis.set_major_formatter(fmt2)
axL.grid(True); axR.grid(True)
axL.legend(loc=(0.45,0.05), fontsize=12, frameon=False)

plt.savefig("CMI_M1_vs_p_with_new.png")
plt.show()

# ------------------------------------------------------------------
# 6) Figure 2: broken‐axis CMI for P0
# ------------------------------------------------------------------
fig = plt.figure(figsize=(6,8))
gs  = gridspec.GridSpec(1,2, figure=fig, width_ratios=[8,1], wspace=.05)
bL  = fig.add_subplot(gs[0,0])
bR  = fig.add_subplot(gs[0,1], sharey=bL)

# original P0
for n in [4, 6, 8]:
    if n not in CMI_P0: continue
    y,e = CMI_P0[n], ERR_P0[n]
    print(n, y, e)
    bL.errorbar(p[maskL], y[maskL], yerr=e[maskL], fmt='o-', ms=3, capsize=3, label=f"n={n}")
    bR.errorbar(p[maskR], y[maskR], yerr=e[maskR], fmt='o-', ms=3, capsize=3)

for (n, chi) in zip(n_list_RG, chi_list):
    y, e = CMI_P0_RG[n, chi], ERR_P0_RG[n, chi]
    print(n, chi, y, e)
    bL.errorbar(p[maskL], y[maskL], yerr=e[maskL], fmt='o-', ms=3, capsize=3, label=f"n={n}_chi={chi}")
    bR.errorbar(p[maskR], y[maskR], yerr=e[maskR], fmt='o-', ms=3, capsize=3)


bL.set_xlim(0,0.2);  bR.set_xlim(0.2,0.5)
bL.set_xlabel("Error rate", fontsize=32)
bL.set_ylabel(r"$\delta_{0}$", fontsize=32)
bL.set_title("Violation of P0", fontsize=24)
bL.spines['right'].set_visible(False)
bR.spines['left'].set_visible(False)
bL.tick_params(labelright=False); bR.tick_params(labelleft=False)
bL.plot((1-d,1+d),(-d,+d), transform=bL.transAxes, **kw)
bL.plot((1-d,1+d),(1-d,1+d), transform=bL.transAxes, **kw)
bR.plot((-d,+d),(-d,+d), transform=bR.transAxes, **kw)
bR.plot((-d,+d),(1-d,1+d), transform=bR.transAxes, **kw)
bL.set_xticks([0,.05,.1,.15,.2]); bR.set_xticks([.5])
bL.xaxis.set_major_formatter(fmt2); bR.xaxis.set_major_formatter(fmt2)
bL.grid(True); bR.grid(True)
bL.legend(loc=(0.6,0.7), fontsize=12, frameon=False)

plt.savefig("CMI_P0_vs_p_with_new.png")
plt.show()
