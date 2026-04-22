# -*- coding: utf-8 -*-
""" mainTNR.py
---------------------------------------------------------------------
Script file for initializing a partition function (here the classical \
Ising model) before passing to a Tensor Network Renormalization (TNR) \
coarse-graining routine. The magnetization, free energy and internal \
energy are then computed and compared against the exact results. Produces \
a binary MERA defined from disentanglers 'upC' and isometries 'wC' for \
the ground state of the transverse field quantum Ising model.

by Glen Evenbly (c) for www.tensors.net, (v1.1) - last modified 29/1/2019
"""

#### Preamble
import numpy as np
from numpy import linalg as LA
from ncon import ncon
from doTNR import doTNR

##### Example 1: square lattice classical Ising model (sub-critical) #####
###########################################################

##### Set bond dimensions and options
chiM = 8
chiS = 4
chiU = 4
chiH = 6
chiV = 6

relTemp = 0.995  # temp relative to the crit temp, in [0,inf]
numlevels = 12  # number of coarse-grainings

OPTS_dtol = 1e-10  # eigenvalue threshold for automatic truncate indication of indices
OPTS_disiter = 2000  # maximum number of iterations in disentangler optimization
OPTS_miniter = 200  # minimum number of iterations in disentangler optimization
OPTS_dispon = True  # display information during optimization
OPTS_convtol = 0.01  # threshold for relative error change to stop disentangler optimization

###### Define partition function (classical Ising)
Tc = (2 / np.log(1 + np.sqrt(2)))
Tval = relTemp * Tc
betaval = 1 / Tval
Jtemp = np.zeros((2, 2, 2));
Jtemp[0, 0, 0] = 1;
Jtemp[1, 1, 1] = 1
Etemp = np.array([[np.exp(betaval), np.exp(-betaval)], [np.exp(-betaval), np.exp(betaval)]])

Ainit = ncon([Jtemp, Jtemp, Jtemp, Jtemp, Etemp, Etemp, Etemp, Etemp],
             [[-1, 8, 1], [-2, 2, 3], [-3, 4, 5], [-4, 6, 7], [1, 2], [3, 4], [5, 6], [7, 8]])
Xloc = (1 / np.sqrt(2)) * np.array([[1.0, 1.0], [1.0, -1.0]])
Ainit = ncon([Ainit, Xloc, Xloc, Xloc, Xloc], [[1, 2, 3, 4], [1, -1], [2, -2], [3, -3], [4, -4]])
Atemp = ncon([Ainit, Ainit, Ainit, Ainit], [[-2, -3, 3, 1], [3, -4, -5, 2], [-1, 1, 4, -8], [4, 2, -6, -7]]).reshape(4,
                                                                                                                     4,
                                                                                                                     4,
                                                                                                                     4)
Anorm = np.zeros(numlevels + 1);
Anorm[0] = LA.norm(Atemp[:])
A = [0 for x in range(numlevels + 1)];
A[0] = Atemp / Anorm[0]

###### Initialize tensor lists
SPerrs = np.zeros((numlevels, 4))
qC = [0 for x in range(numlevels)]
sC = [0 for x in range(numlevels)]
uC = [0 for x in range(numlevels)]
yC = [0 for x in range(numlevels)]
vC = [0 for x in range(numlevels)]
wC = [0 for x in range(numlevels)]

###### Do iterations of TNR
for k in range(numlevels):
    A[k + 1], qC[k], sC[k], uC[k], yC[k], vC[k], wC[k], Anorm[k + 1], SPerrs[k, :] = doTNR(A[k],
                                                                                           [chiM, chiS, chiU, chiH,
                                                                                            chiV],
                                                                                           dtol=OPTS_dtol,
                                                                                           disiter=OPTS_disiter,
                                                                                           miniter=OPTS_miniter,
                                                                                           dispon=OPTS_dispon,
                                                                                           convtol=OPTS_convtol)
    print('RGstep: %d, Truncation Errors: %e, %e, %e, %e' % (k, SPerrs[k, 0], SPerrs[k, 1], SPerrs[k, 2], SPerrs[k, 3]))

"""
evalTNR: evaluates outputs from TNR algorithm to compute several \
quantities for the Ising model (free energy, internal energy)
"""


def evalTNR(numlevels, Tval, A, vC, wC, uC, Anorm):
    ##### Evaluate free energy density as a function of system size
    NumSpins = 2 ** (2 * np.int64(np.array(range(1, 21))) + 1)
    FreeEnergy = np.zeros(numlevels);
    for k in range(1, numlevels + 1):
        Hgauge = ncon([vC[k - 1], vC[k - 1]], [[1, 2, -1], [2, 1, -2]])
        Vgauge = ncon([wC[k - 1], wC[k - 1]], [[1, 2, -1], [2, 1, -2]])
        FreeEnergy[k - 1] = -Tval * (sum((4 ** np.int64(np.array(range(k, -1, -1)))) * np.log(Anorm[:(k + 1)])) +
                                     np.log(ncon([A[k], Hgauge, Vgauge], [[1, 3, 2, 4], [1, 2], [3, 4]]))) / NumSpins[k]

    ##### Define quantum Hamiltonian
    maglambda = 1 / (np.sinh(2 / Tval) ** 2)
    sX = np.array([[0, 1], [1, 0]])
    sZ = np.array([[1, 0], [0, -1]])
    sI = np.array([[1, 0], [0, 1]])
    hloc = (-np.kron(sX, sX) - (maglambda / 2) * (np.kron(sZ, sI) + np.kron(sI, sZ))).reshape(4, 4)
    hbig = (0.5 * np.kron(np.eye(8), np.kron(hloc, sI)) + np.kron(np.eye(4), np.kron(hloc, np.eye(4))) +
            0.5 * np.kron(sI, np.kron(hloc, np.eye(8))))

    ##### Change gauge on disentanglers 'u'
    gaugeX = np.eye(4).reshape(2, 2, 2, 2).transpose(1, 0, 2, 3).reshape(4, 4)
    upC = [0 for x in range(numlevels)]
    upC[0] = ncon([uC[0], gaugeX], [[-1, 1, -3, -4], [1, -2]])
    for k in range(1, numlevels):
        uF, sF, vhF = LA.svd(ncon([wC[k - 1], wC[k - 1]], [[1, 2, -1], [2, 1, -2]]))
        gaugeX = uF @ vhF
        upC[k] = ncon([uC[k], gaugeX], [[-1, 1, -3, -4], [1, -2]])

    ##### Evaluate average local reduced density matrix from the binary MERA
    chitop = wC[numlevels - 1].shape[2];
    rhothree = [0 for x in range(numlevels + 1)]
    rhothree[0] = np.zeros((chitop ** 3, chitop ** 3)).reshape(chitop, chitop, chitop, chitop, chitop, chitop)
    rhothree[0][0, 0, 0, 0, 0, 0] = 1
    for k in range(numlevels - 1, -1, -1):
        rhoL = ncon([rhothree[0], wC[k], wC[k], wC[k], upC[k], upC[k], wC[k], wC[k], wC[k], upC[k], upC[k]],
                    [[3, 12, 6, 2, 7, 5], [1, 14, 2], [15, 8, 7], [9, 4, 5], [-4, -5, 14, 15], [-6, 10, 8, 9],
                     [1, 16, 3], [17, 13, 12], [11, 4, 6], [-1, -2, 16, 17], [-3, 10, 13, 11]])
        rhoR = ncon([rhothree[0], wC[k], wC[k], wC[k], upC[k], upC[k], wC[k], wC[k], wC[k], upC[k], upC[k]],
                    [[3, 13, 6, 2, 7, 5], [1, 8, 2], [9, 14, 7], [15, 4, 5], [10, -4, 8, 9], [-5, -6, 14, 15],
                     [1, 11, 3], [12, 16, 13], [17, 4, 6], [10, -1, 11, 12], [-2, -3, 16, 17]]);
        rhothree[0] = 0.5 * (rhoL + rhoR);

    IntEnergy = np.trace(hbig @ rhothree[0].reshape(64, 64)) / 2

    ##### Magnetization
    sXcg = [0 for x in range(numlevels + 1)]
    sXcg[0] = (1 / 4) * (np.kron(np.eye(8), sX) + np.kron(np.eye(4), np.kron(sX, sI)) +
                         np.kron(sI, np.kron(sX, np.eye(4))) + np.kron(sX, np.eye(8))).reshape(4, 4, 4, 4)
    for k in range(numlevels):
        sXcg[k + 1] = ncon([sXcg[k], upC[k], upC[k], wC[k], wC[k], wC[k], wC[k]],
                           [[3, 4, 1, 2], [1, 2, 6, 9], [3, 4, 7, 10], [5, 6, -1], [9, 8, -2], [5, 7, -3], [10, 8, -4]])

    dtemp = LA.eigvalsh(sXcg[numlevels].reshape((sXcg[numlevels].shape[0]) ** 2, (sXcg[numlevels].shape[2]) ** 2))
    ExpectX = max(abs(dtemp))

    ##### Compare with exact results (thermodynamic limit)
    N = 1000000;
    x = np.linspace(0, np.pi, N + 1)
    y = np.log(np.cosh(2 * betaval) * np.cosh(2 * betaval) + (1 / maglambda) * np.sqrt(
        1 + maglambda ** 2 - 2 * maglambda * np.cos(2 * x)))
    FreeExact = -Tval * ((np.log(2) / 2) + 0.25 * sum(y[1:(N + 1)] + y[:N]) / N)
    RelFreeErr = abs((FreeEnergy[numlevels - 1] - FreeExact) / FreeExact)

    x = np.linspace(0, 2 * np.pi, N + 1)
    y = np.sqrt((maglambda - 1) ** 2 + 4 * maglambda * np.sin(x / 2) ** 2)
    IntExact = -0.5 * sum(y[1:(N + 1)] + y[:N]) / N
    RelIntErr = abs((IntEnergy - IntExact) / IntExact)

    ExpectXExact = 0
    if maglambda < 1:
        ExpectXExact = (1 - np.sinh(2 * betaval) ** (-4)) ** (1 / 8)

    return RelFreeErr, RelIntErr, ExpectX, ExpectXExact


# Evaluate obserables of interest
RelFreeErr, RelIntErr, ExpectX, ExpectXExact = evalTNR(numlevels, Tval, A, vC, wC, uC, Anorm)
print('----------------- Final Results -----------------')
print('Mag: %f, ExactMag: %f, Err_FreeEn: %e, Err_IntEn: %e, RGsteps: %d' % (
    ExpectX, ExpectXExact, RelFreeErr, RelIntErr, numlevels))