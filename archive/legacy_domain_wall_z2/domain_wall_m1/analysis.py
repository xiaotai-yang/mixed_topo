import numpy as np
import matplotlib.pyplot as plt


batch_size_ = [ 2000, 1000, 100 ]
num_samples_ = [ 2000000, 250000, 50000]
n_ = [4, 5, 6]
for (n, batch_size, num_samples) in zip(n_, batch_size_, num_samples_):

    p = np.array([0.,0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14,0.15, 0.16, 0.18, 0.2,0.25,0.3,0.35, 0.4, 0.45, 0.5])
    
    if n == 4:
        a = np.arange(6).astype(np.int32)
    if n == 5:
        a = np.array([0,1,2,4,5,6,7,8,9,10])
    if n == 6:
        a = np.arange(21).astype(np.int32)
    count = 0
    for i in a:

        array_number = i

        prefix = (f"domain_wall_m1_data/array{array_number}"
                      f"_n{n}"
                      f"_batch{batch_size}"
                      f"_numsamp{num_samples}")
        if count  == 0:
            CMI_M1 = np.load(f"{prefix}_M1.npy")
            std_CMI_M1 = np.load(f"{prefix}_std_M1.npy")
            CMI_P0 = np.load(f"{prefix}_P0.npy")
            std_CMI_P0 = np.load(f"{prefix}_std_P0.npy")
            count+=1
        else:
            CMI_M1 = np.concatenate((CMI_M1, np.load(f"{prefix}_M1.npy")), axis = 0)
            std_CMI_M1  = np.concatenate((std_CMI_M1, np.load(f"{prefix}_std_M1.npy")), axis = 0)
            CMI_P0 = np.concatenate((CMI_P0, np.load(f"{prefix}_P0.npy")), axis = 0)
            std_CMI_P0 = np.concatenate((std_CMI_P0, np.load(f"{prefix}_std_P0.npy")), axis = 0)
    std_CMI = np.std(w_ab+w_bc-w_abc-w_b, axis = (-1, -2))
    CMI = -np.mean(w_ab+w_bc-w_abc-w_b, axis = (-1, -2))

    CMI = CMI/np.log(2)+1
    std_CMI = std_CMI/np.log(2)
    CMI_plot = np.concatenate((np.array([0.]), CMI, np.array([1.])), axis = 0)
    std_CMI_plot = np.concatenate((np.array([0.]), std_CMI, np.array([0.])), axis = 0)
    plt.errorbar(p, CMI_plot, yerr = std_CMI_plot, fmt = 'o',ms = 2 ,capsize = 3, label = f"n = {n}")
    plt.xlabel("error rate")
    plt.ylabel("CMI/log2")
    plt.legend()
    plt.savefig(f"domain_wall_m1_data/array{array_number}_n{n}.png")
