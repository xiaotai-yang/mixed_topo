import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.gridspec import GridSpec

batch_size_  = [100, 50,  50,   10,  2]
num_samples_ = [400000, 50000, 10000, 1000, 200]
n_           = [4,    5,     6,   7,  8]

batch_size_2 = [200, 200, 10, 10, 2]
num_samples_2 = [2500000, 500000, 20000, 2500, 200]

p1 = np.array([
    0., 0.01, 0.02, 0.03, 0.04, 0.05,
    0.06, 0.07, 0.08, 0.09, 0.10, 0.11,
    0.12, 0.13, 0.14, 0.15, 0.16, 0.18,
    0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50
])

p2 = np.array([0.105, 0.108, 0.109, 0.1095, 0.111, 0.112, 0.115])

p = np.array([ 0., 0.01, 0.02, 0.03, 0.04, 0.05,
    0.06, 0.07, 0.08, 0.09, 0.10, 0.105, 0.108, 0.109, 0.1095, 0.11, 0.111, 0.112, 0.115,
    0.12, 0.13, 0.14, 0.15, 0.16, 0.18,
    0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])

p = np.array([
    0., 0.01, 0.02, 0.03, 0.04, 0.05,
    0.06, 0.07, 0.08, 0.09, 0.10, 0.11,
    0.12, 0.13, 0.14, 0.15, 0.16, 0.18,
    0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50
])
CMI_M1_all = {}
CMI_P0_all = {}
std_CMI_M1_ = {}
std_CMI_P0_ = {}

for (n, batch_size, num_samples, batch_size2, num_samples2) in zip(n_, batch_size_, num_samples_, batch_size_2, num_samples_2):
    # choose your array indices
    if n == 4:
        a = np.arange(6); b = np.arange(500, 505)
    elif n == 5:
        a = np.arange(101) ; b = np.arange(500, 510)
    elif n == 6:
        a = np.arange(151); b = np.arange(500, 600)
    elif n == 7:
        a = np.arange(500); b = np.arange(505, 800)
    elif n == 8:
        a = np.arange(100); b = np.arange(500, 600)
    CMI_M1_list, std_M1_list = [], []
    CMI_P0_list, std_P0_list = [], []
    CMI_M1_list2, std_M1_list2 = [], []
    CMI_P0_list2, std_P0_list2 = [], []
    length = None

    for array_number in a:

        prefix = (
            f"domain_wall_m1_data/array{array_number}"
            f"_n{n}_batch{batch_size}_numsamp{num_samples}"
        )
        # check existence of all four files
        keys = ("M1", "std_M1", "P0", "std_P0")
        if not all(os.path.exists(f"{prefix}_{k}.npy") for k in keys):
            continue

        M1     = np.load(f"{prefix}_M1.npy")
        std_M1 = np.load(f"{prefix}_std_M1.npy")
        P0     = np.load(f"{prefix}_P0.npy")
        std_P0 = np.load(f"{prefix}_std_P0.npy")
        if length is None:
            length = M1.shape[0]

        CMI_M1_list.append(M1)
        std_M1_list.append(std_M1)
        CMI_P0_list.append(P0)
        std_P0_list.append(std_P0)

    # stack & average
    CMI_M1_arr = np.vstack(CMI_M1_list)
    CMI_P0_arr = np.vstack(CMI_P0_list)
    std_M1_arr = np.vstack(std_M1_list)
    std_P0_arr = np.vstack(std_P0_list)

    CMI_M1 = CMI_M1_arr.mean(axis=0)
    CMI_P0 = CMI_P0_arr.mean(axis=0)
    num = CMI_M1_arr.shape[0]

    std_CMI_M1 = np.sqrt((std_M1_arr**2).sum(axis=0)) / np.sqrt(num_samples) / num
    std_CMI_P0 = np.sqrt((std_P0_arr**2).sum(axis=0)) / np.sqrt(num_samples) / num

    '''
    for array_number in b:
        prefix = (f"domain_wall_m1_data/array{array_number}"
            f"_n{n}_batch{batch_size2}_numsamp{num_samples2}")

        keys = ("M1", "std_M1", "P0", "std_P0")
        if not all(os.path.exists(f"{prefix}_{k}.npy") for k in keys):
            continue
        M1 = np.load(f"{prefix}_M1.npy")
        std_M1 = np.load(f"{prefix}_std_M1.npy")
        P0 = np.load(f"{prefix}_P0.npy")
        std_P0 = np.load(f"{prefix}_std_P0.npy")
        if length is None:
            length = M1.shape[0]

        CMI_M1_list2.append(M1)
        std_M1_list2.append(std_M1)
        CMI_P0_list2.append(P0)
        std_P0_list2.append(std_P0)
    
    # stack & average
    CMI_M1_arr2 = np.vstack(CMI_M1_list2)
    CMI_P0_arr2 = np.vstack(CMI_P0_list2)
    std_M1_arr2 = np.vstack(std_M1_list2)
    std_P0_arr2 = np.vstack(std_P0_list2)

    CMI_M1_2 = CMI_M1_arr2.mean(axis=0)
    CMI_P0_2 = CMI_P0_arr2.mean(axis=0)

    num = CMI_M1_arr2.shape[0]
    std_CMI_M1_2 = np.sqrt((std_M1_arr2 ** 2).sum(axis=0)) / np.sqrt(num_samples2) / num
    std_CMI_P0_2 = np.sqrt((std_P0_arr2 ** 2).sum(axis=0)) / np.sqrt(num_samples2) / num

    if not CMI_M1_list:
        continue
    print(CMI_P0[:11])
    print(CMI_P0_2)
    CMI_M1 = np.concatenate((CMI_M1[:10], CMI_M1_2[:4], [CMI_M1[10]], CMI_M1_2[4:], CMI_M1[11:]))
    std_CMI_M1 = np.concatenate((std_CMI_M1[:10], std_CMI_M1_2[:4], [std_CMI_M1[10]], std_CMI_M1_2[4:], std_CMI_M1[11:]))
    CMI_P0 = np.concatenate((CMI_P0[:10], CMI_P0_2[:4], [CMI_P0[10]], CMI_P0_2[4:], CMI_P0[11:]))
    std_CMI_P0 = np.concatenate((std_CMI_P0[:10], std_CMI_P0_2[:4], [std_CMI_P0[10]], std_CMI_P0_2[4:], std_CMI_P0[11:]))
    print(CMI_P0)
    '''
    # --- THIS IS THE FIX: pad each curve to length 25 ---
    CMI_plot_M1    = np.concatenate(([0.],    CMI_M1,    [1.]))
    std_plot_M1    = np.concatenate(([0.],    std_CMI_M1,[0.]))
    CMI_plot_P0    = np.concatenate(([0.],    CMI_P0,    [0.]))
    std_plot_P0    = np.concatenate(([0.],    std_CMI_P0,[0.]))

    # store padded curves for bottom‐row
    CMI_M1_all[n] = CMI_plot_M1
    CMI_P0_all[n] = CMI_plot_P0
    std_CMI_M1_[n] = std_plot_M1
    std_CMI_P0_[n] = std_plot_P0



import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FormatStrFormatter
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import rc

# 1) don’t invoke an external TeX engine
# 2) request a CM/LM‐style serif face for all normal text
#    ─ you must have "Latin Modern Roman" or "Computer Modern Roman" TTF installed
mpl.rcParams['font.family']   = 'serif'
mpl.rcParams['font.serif']    = ['Latin Modern Roman', 'Computer Modern Roman']

# 3) tell MathText to render math in CM
mpl.rcParams['mathtext.fontset'] = 'cm'

# 4) bump up all the relevant sizes
mpl.rcParams.update({
    'font.size'        : 14,   # default text
    'axes.titlesize'   : 16,   # plt.title(…)
    'axes.labelsize'   : 16,   # x/y labels
    'xtick.labelsize'  : 14,
    'ytick.labelsize'  : 14,
    'legend.fontsize'  : 12,
    'figure.titlesize' : 18,   # fig.suptitle(…)
})

# 5) (Optional) use constrained_layout to avoid manual tight_layout()
mpl.rcParams['figure.constrained_layout.use'] = True
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams.update({'figure.autolayout': False})

myred = "#cc1f36"
myblue = "#1969BA"
# assume p, n_, CMI_M1_all, CMI_P0_all, std_CMI_M1_, std_CMI_P0_ are already defined

# ----------------------------------------------------------------
# 1) Figure 1: broken‐axis CMI for M1
# ----------------------------------------------------------------
fig, (ax1L, ax1R) = plt.subplots(
    1, 2,
    figsize=(6,8),
    sharey=True,
    gridspec_kw={
      "width_ratios":[8,1],
      "wspace":0.05
    },
    constrained_layout=True
)
for n in n_:
    if n not in CMI_M1_all:
        continue
    y   = CMI_M1_all[n]
    err = std_CMI_M1_[n]
    mL  = p <= 0.2
    mR  = p >  0.2

    ax1L.errorbar(p[mL], y[mL], yerr=err[mL],
                  fmt='o-', ms=3, capsize=3, label=f"n={n}")
    ax1R.errorbar(p[mR], y[mR], yerr=err[mR],
                  fmt='o-', ms=3, capsize=3)

# configure broken axes
ax1L.set_xlim(0, 0.2)
ax1R.set_xlim(0.2, 0.5)
ax1L.set_xlabel("Error rate", fontsize = 28)
ax1L.set_ylabel(r"$\delta_{1}$", fontsize=28)
ax1L.set_title("Violation of M1", fontsize=28)

# remove inner spines and draw slashes
ax1L.spines['right'].set_visible(False)
ax1R.spines['left'].set_visible(False)
ax1L.tick_params(labelright=False)
ax1R.tick_params(labelleft=False)

d = .015
kw = dict(transform=ax1L.transAxes, color='k', clip_on=False)
ax1L.plot((1-d,1+d),(-d,+d), **kw)
ax1L.plot((1-d,1+d),(1-d,1+d), **kw)
kw.update(transform=ax1R.transAxes)
ax1R.plot((-d,+d),(-d,+d), **kw)
ax1R.plot((-d,+d),(1-d,1+d), **kw)

# ticks & two‐decimal formatting (no 0.025)
ax1L.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
ax1R.set_xticks([0.50])
fmt = FormatStrFormatter('%.2f')
ax1L.xaxis.set_major_formatter(fmt)
ax1R.xaxis.set_major_formatter(fmt)
ax1L.grid(True)   # major grid on left panel
ax1R.grid(True)   # major grid on right panel
ax1L.legend(loc=(0.45, 0.05), fontsize=28, frameon=False)
plt.savefig("figure/CMI_M1_vs_p_old.png")
plt.show()


fig, ax2 = plt.subplots(figsize=(8, 6), constrained_layout=True)

for n in n_:
    if n not in CMI_M1_all:
        continue
    y   = CMI_M1_all[n][11:20]
    err = std_CMI_M1_[n][11:20]

    ax2.errorbar(p[11:20], y, yerr=err, fmt='o-', ms=3, capsize=3, label=f"n={n}")

ax2.set_xlabel("Error rate", fontsize=20)
ax2.set_ylabel(r"$\delta_{1}$", fontsize=20)
ax2.set_title("M1 violation around the critical point", fontsize=22)
ax2.grid(True)
ax2.legend(fontsize=14, frameon=False)

# More precise x-axis ticks and labels
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
ax2.xaxis.set_major_locator(MultipleLocator(0.002))
ax2.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))

plt.savefig("figure/CMI_M1_vs_p_critical_old.png")
plt.show()


# ----------------------------------------------------------------
# 2) Figure 2: broken‐axis CMI for P0
# ----------------------------------------------------------------
fig = plt.figure(figsize=(6, 8))
gs  = GridSpec(1, 2, figure=fig, width_ratios=[8,1], wspace=0.05)

b1L = fig.add_subplot(gs[0, 0])
b1R = fig.add_subplot(gs[0, 1], sharey=b1L)

for n in n_:
    if n not in CMI_P0_all:
        continue
    y   = CMI_P0_all[n]
    err = std_CMI_P0_[n]
    mL  = p <= 0.2
    mR  = p >  0.2

    b1L.errorbar(p[mL], y[mL], yerr=err[mL],
                 fmt='o-', ms=3, capsize=3, label=f"n={n}")
    b1R.errorbar(p[mR], y[mR], yerr=err[mR],
                 fmt='o-', ms=3, capsize=3)

b1L.set_xlim(0, 0.2)
b1R.set_xlim(0.2, 0.5)
b1L.set_xlabel("Error rate", fontsize = 32)
b1L.set_ylabel("$\delta_{0}$", fontsize=32)
b1L.set_title("Violation of P0", fontsize=24)

b1L.spines['right'].set_visible(False)
b1R.spines['left'].set_visible(False)
b1L.tick_params(labelright=False)
b1R.tick_params(labelleft=False)

d = .015
kw = dict(transform=b1L.transAxes, color='k', clip_on=False)
b1L.plot((1-d,1+d),(-d,+d), **kw)
b1L.plot((1-d,1+d),(1-d,1+d), **kw)
kw.update(transform=b1R.transAxes)
b1R.plot((-d,+d),(-d,+d), **kw)
b1R.plot((-d,+d),(1-d,1+d), **kw)
b1R.yaxis.label.set_fontsize(32)
b1L.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
b1R.set_xticks([0.50])
b1L.xaxis.set_major_formatter(fmt)
b1R.xaxis.set_major_formatter(fmt)
b1L.grid(True)   # major grid on left panel
b1R.grid(True)   # major grid on right panel
b1L.legend(loc=(0.6, 0.7), fontsize=24, frameon=False)
plt.savefig("figure/CMI_P0_vs_p_old.png")
plt.show()


fig, ax2 = plt.subplots(figsize=(8, 6), constrained_layout=True)
for n in n_:
    if n not in CMI_M1_all:
        continue
    y   = CMI_P0_all[n][11:20]
    err = std_CMI_P0_[n][11:20]

    ax2.errorbar(p[11:20], y, yerr=err, fmt='o-', ms=3, capsize=3, label=f"n={n}")

ax2.set_xlabel("Error rate", fontsize=20)
ax2.set_ylabel(r"$\delta_{1}$", fontsize=20)
ax2.set_title("P0 violation around the critical point", fontsize=22)
ax2.grid(True)
ax2.legend(fontsize=14, frameon=False)

# More precise x-axis ticks and labels
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
ax2.xaxis.set_major_locator(MultipleLocator(0.002))
ax2.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))

plt.savefig("figure/CMI_P0_vs_p_critical_old.png")
plt.show()

# ----------------------------------------------------------------
# 3) Figure 3: 2×2 subplots of log‐y vs n at different p
# ----------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(8, 12), sharex=True)

# top‐left: M1 at |p - 0.11| > 0.01
idxs    = np.where(np.abs(p - 0.11) > 0.01)[0]
p_idxs  = [17, 18, 19, 20]

for pi in p_idxs:
    pp = p[pi]
    yv = [CMI_M1_all[n][pi] - 1 for n in n_ if n in CMI_M1_all]
    axes[0, 0].plot(n_, yv, marker='o', label=f"p={pp:.2f}")
axes[0, 0].set_yscale('log')
axes[0, 0].set(ylabel="$\delta_1$− 1")
axes[0, 0].legend(fontsize=16, frameon=False)
axes[0, 0].yaxis.label.set_fontsize(24)
axes[0, 0].grid(True)
# top‐right: P0 at |p - 0.11| > 0.01
for pi in p_idxs:
    pp = p[pi]
    yv = [CMI_P0_all[n][pi] for n in n_ if n in CMI_P0_all]
    axes[0, 1].plot(n_, yv, marker='o', label=f"p={pp:.2f}")
axes[0, 1].set_yscale('log')
axes[0, 1].set(ylabel="$\delta_0$")
axes[0, 1].legend(fontsize=16, frameon=False)
axes[0, 1].yaxis.label.set_fontsize(24)
axes[0, 1].grid(True)
# bottom‐left: M1 at low p = [0.02–0.05]
low_p = [2, 3, 4, 5]
for pi in low_p:
    pp = p[pi]
    yv = [CMI_M1_all[n][pi] for n in n_ if n in CMI_M1_all]
    axes[1, 0].plot(n_, yv, marker='o', label=f"p={pp:.2f}")
axes[1, 0].set_yscale('log')
axes[1, 0].set(ylabel="$\delta_1$")
axes[1, 0].legend(fontsize=16, frameon=False)
axes[1, 0].yaxis.label.set_fontsize(24)
axes[1, 0].grid(True)
# bottom‐right: P0 at low p = [0.02–0.05]
for pi in low_p:
    pp = p[pi]
    yv = [CMI_P0_all[n][pi] for n in n_ if n in CMI_P0_all]
    axes[1, 1].plot(n_, yv, marker='o', label=f"p={pp:.2f}")
axes[1, 1].set_yscale('log')
axes[1, 1].set(ylabel="$\delta_0$")
axes[1, 1].legend(fontsize=16, frameon=False)
axes[1, 1].yaxis.label.set_fontsize(24)
axes[1, 1].grid(True)
# common x‐label across the bottom
fig.supxlabel("n", fontsize=32)

plt.savefig("figure/CMI_log_vs_n_old.png")
plt.show()


