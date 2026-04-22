from os import WCONTINUED

from util import *
from functools import partial
# ---------------------------------------------------------------------------
# Build the optimal **left/right** projector for a y‑plaquette
# (only einsum, no ncon)
# ---------------------------------------------------------------------------

svd_eps = 1e-30 ; eig_eps = 1e-100

def _do_print(val):
    jax.debug.print("rel_err_x1: {}", val)
    return None

def _normalize_grid(T):
    """
    T: (Y, X, chi, chi, chi, chi)
    Returns (T_scaled, total_log_scale) where each (y,x) block is divided by
    its own max|.| and we sum log(max|.|) over all sites.
    """
    absT = jnp.abs(T)                                      # real dtype
    per_site_max = jnp.max(absT, axis=(2,3,4,5))           # (Y, X)
    # guard zeros to avoid NaNs; if max==0, scale=1 and log contribution=0
    tiny = jnp.finfo(absT.dtype).tiny
    scale = jnp.where(per_site_max > tiny, per_site_max, jnp.ones_like(per_site_max))
    T_scaled = T / scale[..., None, None, None, None]
    log_scale = jnp.sum(jnp.log(scale))                    # scalar
    return T_scaled, log_scale

def _eigh_to_UR(Umat, dvec, chi, eps):
    # reshape eigenvectors to (chi, chi, chi^2) and build R via t'
    U3 = Umat.reshape(chi, chi, chi * chi)
    # t_i = Tr(reshape(U[:,i]))
    t = jnp.einsum('aab->b', U3)
    # smooth filter
    d_norm = dvec / (jnp.max(dvec) + 1e-30)
    tprime = t / (1.0 + (eps / (jnp.abs(d_norm + 1e-30))) ** 2)
    # R = sum_i U[:,:,i] * t'_i
    R = jnp.einsum('abc,c->ab', U3, tprime)
    # SVD of R
    Ru, Rs, Rv = jnp.linalg.svd(R)
    return U3, dvec, Ru, Rs, Rv

def _update_Ud(U3, dvec, Ru, Rs, Rv, chi):
    # half projectors
    sqrtS = jnp.sqrt(jnp.maximum(Rs, 0.0))
    L = Ru @ jnp.diag(sqrtS)          # (chi, chi)
    R = jnp.diag(sqrtS) @ Rv          # (chi, chi)
    D = jnp.diag(dvec)                # (chi^2, chi^2)

    # Update U spectrally without rebuilding big env:
    # U'_{def} = sum_{abc} U_{abc} L_{ad} R_{eb} D_{fc}
    U_upd = jnp.einsum('abc,ad,eb,fc->def', U3, L, R, D)  # (chi, chi, chi^2)

    # New spectral factors from SVD of reshaped U_upd
    Umat, S, _ = jnp.linalg.svd(U_upd.reshape(chi * chi, chi * chi))
    S = S / jnp.sum(S)      # stabilize scale (keeps d ~ O(1))
    return Umat, S


def ygilt_top(A, B, C, D, chi, n_gilt = 2, eps = 1e-6):
    def _build_envs_once(A, B, C, D):
        # your original local norms
        AA = jnp.einsum('abcd, abCD-> cCdD', A, A)
        BB = jnp.einsum('abcd, AbcD-> aAdD', B, B)
        CC = jnp.einsum('abcd, aBCd-> bBcC', C, C)
        DD = jnp.einsum('abcd, ABcd-> aAbB', D, D)

        # your original "top" and "bottom" environments (two vertical bonds)
        top = jnp.einsum('aAbB, cCdD, bBeE, eEdD -> acAC', AA, BB, CC, DD)
        top = top.reshape(chi * chi, chi * chi)

        return top


    # -- first (only) big env build + eigendecomp -----------------------------
    top_env = _build_envs_once(A, B, C, D)

    d_top, U_top_mat = jnp.linalg.eigh(top_env) ; d_top = jnp.sqrt(jnp.clip(d_top, 1e-30))

    # initial U3, d, and (Ru,Rs,Rv) for both bonds
    U_top, d_top, Ru_t, Rs_t, Rv_t = _eigh_to_UR(U_top_mat, d_top, chi, eps)

    for _ in range(max(0, int(n_gilt) - 1)):
        # update spectral factors via previous half-projectors
        U_top_mat, d_top = _update_Ud(U_top, d_top, Ru_t, Rs_t, Rv_t, chi)
        U_top, d_top, Ru_t, Rs_t, Rv_t = _eigh_to_UR(U_top_mat, d_top, chi, eps)

    Lt = Ru_t @ jnp.diag(jnp.sqrt(jnp.maximum(Rs_t, 0.0)))
    Rt = jnp.diag(jnp.sqrt(jnp.maximum(Rs_t, 0.0))) @ Rv_t

    # Insert once at the end (equivalent to applying at each round but cheaper on envs)
    A_new = jnp.einsum('abcd,ce->abed', A, Lt)   # A.up (index 2) <- Lt
    B_new = jnp.einsum('abcd,ea->ebcd', B, Rt)   # B.up   (index 0) <- Rt

    return A_new, B_new, C, D

def ygilt_bot(A, B, C, D, chi, n_gilt = 2, eps = 1e-6):
    def _build_envs_once(A, B, C, D):
        # your original local norms
        AA = jnp.einsum('abcd, abCD-> cCdD', A, A)
        BB = jnp.einsum('abcd, AbcD-> aAdD', B, B)
        CC = jnp.einsum('abcd, aBCd-> bBcC', C, C)
        DD = jnp.einsum('abcd, ABcd-> aAbB', D, D)

        bot = jnp.einsum('aAbB, aAcC, bBdD, eEcC -> deDE', AA, BB, CC, DD)
        bot = bot.reshape(chi * chi, chi * chi)
        return bot


    # -- first (only) big env build + eigendecomp -----------------------------
    bot_env = _build_envs_once(A, B, C, D)
    d_bot, U_bot_mat = jnp.linalg.eigh(bot_env) ; d_bot = jnp.sqrt(jnp.clip(d_bot, 1e-30))

    # initial U3, d, and (Ru,Rs,Rv) for both bonds
    U_bot, d_bot, Ru_b, Rs_b, Rv_b = _eigh_to_UR(U_bot_mat, d_bot, chi, eps)

    for _ in range(max(0, int(n_gilt) - 1)):
        # update spectral factors via previous half-projectors
        U_bot_mat, d_bot = _update_Ud(U_bot, d_bot, Ru_b, Rs_b, Rv_b, chi)
        U_bot, d_bot, Ru_b, Rs_b, Rv_b = _eigh_to_UR(U_bot_mat, d_bot, chi, eps)

    Lb = Ru_b @ jnp.diag(jnp.sqrt(jnp.maximum(Rs_b, 0.0)))
    Rb = jnp.diag(jnp.sqrt(jnp.maximum(Rs_b, 0.0))) @ Rv_b

    C_new = jnp.einsum('abcd,ce->abed', C, Lb)   # C.down (index 2) <- Lb
    D_new = jnp.einsum('abcd,ea->ebcd', D, Rb)   # D.down (index 0) <- Rb
    return A, B, C_new, D_new

def xgilt_left(A, B, C, D, chi, n_gilt = 2, eps = 1e-6):
    def _build_envs_once(A, B, C, D):
        # your original local norms
        AA = jnp.einsum('abcd, abCD-> cCdD', A, A)
        BB = jnp.einsum('abcd, AbcD-> aAdD', B, B)
        CC = jnp.einsum('abcd, aBCd-> bBcC', C, C)
        DD = jnp.einsum('abcd, ABcd-> aAbB', D, D)

        # your original "top" and "bottom" environments (two vertical bonds)
        left = jnp.einsum('aAbB, aAcC, dDeE, eEcC -> dbDB', AA, BB, CC, DD)
        left = left.reshape(chi * chi, chi * chi)
        return left

     # -- first (only) big env build + eigendecomp -----------------------------
    left_env = _build_envs_once(A, B, C, D)
    d_left, U_left_mat = jnp.linalg.eigh(left_env); d_left = jnp.sqrt(jnp.clip(d_left, 1e-30))

    # initial U3, d, and (Ru,Rs,Rv) for both bonds
    U_left, d_left, Ru_l, Rs_l, Rv_l = _eigh_to_UR(U_left_mat, d_left, chi, eps)

    for _ in range(max(0, int(n_gilt) - 1)):
        # update spectral factors via previous half-projectors
        U_left_mat, d_left = _update_Ud(U_left, d_left, Ru_l, Rs_l, Rv_l, chi)
        U_left, d_left, Ru_l, Rs_l, Rv_l = _eigh_to_UR(U_left_mat, d_left, chi, eps)

    Ll = Ru_l @ jnp.diag(jnp.sqrt(jnp.maximum(Rs_l, 0.0)))
    Rl = jnp.diag(jnp.sqrt(jnp.maximum(Rs_l, 0.0))) @ Rv_l

    # Insert once at the end (equivalent to applying at each round but cheaper on envs)
    A_new = jnp.einsum('abcd,ed->abce', A, Rl)   # A.up (index 2) <- Lt
    C_new = jnp.einsum('abcd,be->aecd', C, Ll)   # C.down (index 2) <- Lb

    return A_new, B, C_new, D

def xgilt_right(A, B, C, D, chi, n_gilt = 2, eps = 1e-6):
    def _build_envs_once(A, B, C, D):
        # your original local norms
        AA = jnp.einsum('abcd, abCD-> cCdD', A, A)
        BB = jnp.einsum('abcd, AbcD-> aAdD', B, B)
        CC = jnp.einsum('abcd, aBCd-> bBcC', C, C)
        DD = jnp.einsum('abcd, ABcd-> aAbB', D, D)

        # your original "top" and "bottom" environments (two vertical bonds)
        right = jnp.einsum('aAbB, aAcC, bBdD, dDeE -> ecEC', AA, BB, CC, DD)
        right = right.reshape(chi * chi, chi * chi)
        return right

     # -- first (only) big env build + eigendecomp -----------------------------
    right_env = _build_envs_once(A, B, C, D)
    d_right, U_right_mat = jnp.linalg.eigh(right_env); d_right = jnp.sqrt(jnp.clip(d_right, 1e-30))

    # initial U3, d, and (Ru,Rs,Rv) for both bonds
    U_right, d_right, Ru_r, Rs_r, Rv_r = _eigh_to_UR(U_right_mat, d_right, chi, eps)

    for _ in range(max(0, int(n_gilt) - 1)):
        # update spectral factors via previous half-projectors
        U_right_mat, d_right = _update_Ud(U_right, d_right, Ru_r, Rs_r, Rv_r, chi)
        U_right, d_right, Ru_r, Rs_r, Rv_r = _eigh_to_UR(U_right_mat, d_right, chi, eps)

    Lr = Ru_r @ jnp.diag(jnp.sqrt(jnp.maximum(Rs_r, 0.0)))
    Rr = jnp.diag(jnp.sqrt(jnp.maximum(Rs_r, 0.0))) @ Rv_r

    # Insert once at the end (equivalent to applying at each round but cheaper on envs)
    B_new = jnp.einsum('abcd,ed->abce', B, Rr)   # B.up   (index 0) <- Rt
    D_new = jnp.einsum('abcd,be->aecd', D, Lr)   # D.down (index 0) <- Rb
    return A, B_new, C, D_new


def yProjectorABCD(A, B, C, D, chi):
    """
    Contract the 2×2 plaquette
              |               |
         ---  A -- |     |--- B ---
              |    |     |    |
                   ------|
              |    |     |    |
         ---  C -- |     |--- D ---
              |               |
    indices in order left-up-right-down

    new_A:              new_B:
         |                     |
         b                     b
         |                     |
    --a------            -----------c--
            |            |
    new_A   ---h      h---   new_B
            |            |
    --e------            -----------f--
         |                     |
         g                     g
         |                     |
    """
    lenA1, lenB1, lenC1, lenD1 = A.shape[2], B.shape[0], C.shape[2], D.shape[0]
    AC_double = jnp.einsum("abcd,edfg,abCD,eDFg->cfCF", A, C, A, C)
    BD_double = jnp.einsum("abcd,edfg,AbcD,EDfg->aeAE", B, D, B, D)
    # dAC, RAC =  randomized_eig(AC_double.reshape(lenA1*lenC1, -1), chi)
    # dBD, RBD =  randomized_eig(BD_double.reshape(lenB1*lenD1, -1), chi)
    dAC, UAC = jnp.linalg.eigh((AC_double.reshape(lenA1*lenC1, -1) + AC_double.reshape(lenA1*lenC1, -1).T)/2)
    dBD, UBD = jnp.linalg.eigh((BD_double.reshape(lenB1*lenD1, -1) + BD_double.reshape(lenB1*lenD1, -1).T)/2)

    RAC = jnp.sqrt(jnp.clip(dAC, eig_eps))[:, None] * UAC.T
    RBD = UBD * jnp.sqrt(jnp.clip(dBD, eig_eps))
    R = RAC @ RBD
    # R is of shape (b ** 2, chi)
    U, S, Vh = jnp.linalg.svd(R)
    #jax.debug.print("S2:{}", S)

    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))
    smax = jnp.max(S)
    cut = jnp.maximum(1e-300, 1e-6 * smax)
    inv_sqrt = jnp.where(S > cut, 1.0 / jnp.sqrt(S), 0.0)
    s0 = jnp.maximum(S[0], cut)
    P1 = (RBD @ (Vh.T * inv_sqrt)).reshape(lenA1, lenC1, chi) # shape (b, b, chi)
    P2 = ((inv_sqrt[:, None] * U.T ) @ RAC).reshape(chi, lenB1, lenD1) # shape (chi, b, b)

    new_A = jnp.einsum("abcd,edfg,cfh->abhge", A, C, P1)
    new_B = jnp.einsum("hae,abcd,edfg->hbcfg", P2, B, D)
    #jax.debug.print("S0:{}", S[0])
    return new_A/s0, new_B/s0, jnp.log(s0)*2

def yProjectorABCD2(new_B, new_A, chi):
    lenB1 = new_B.shape[2] ; lenB2 = new_B.shape[3]
    lenA1 = new_A.shape[0] ; lenA2 = new_A.shape[-1]
    new_B_double = jnp.einsum("hbcfg,hbCFg->cfCF", new_B, new_B)
    new_A_double = jnp.einsum("abhge,AbhgE->aeAE", new_A, new_A)
    dB, RB = jnp.linalg.eigh((new_B_double.reshape(lenB1*lenB2, -1) + new_B_double.reshape(lenB1*lenB2, -1).T)/2)
    dA, RA = jnp.linalg.eigh((new_A_double.reshape(lenA1*lenA2, -1) + new_A_double.reshape(lenA1*lenA2, -1).T)/2)
    RB = jnp.sqrt(jnp.clip(dB, eig_eps))[:, None] * RB.T
    RA = RA * jnp.sqrt(jnp.clip(dA, eig_eps))
    R = RB @ RA
    U, S, Vh = jnp.linalg.svd(R)

    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))
    smax = jnp.max(S)
    cut = jnp.maximum(1e-300, 1e-6 * smax)
    inv_sqrt = jnp.where(S > cut, 1.0 / jnp.sqrt(S), 0.0)
    s0 = jnp.maximum(S[0], cut)
    P1 = (RA @ (Vh.T * inv_sqrt)).reshape(lenA1, lenA2, chi) # shape (b, b, chi)
    P2 = ((inv_sqrt[:, None] * U.T ) @ RB).reshape(chi, lenB1, lenB2) # shape (chi, b, b)
    RG_B = jnp.einsum("hbcfg,cfi->hbig", new_B, P1)
    RG_A = jnp.einsum("iae,abhge->ibhg", P2, new_A)
    #jax.debug.print("S0:{}, B_max:{}, A_max:{}, B_min:{}, A_min:{}", S[0],  RG_B.max(), RG_A.max(), RG_B.min(), RG_A.min())
    return RG_B/s0, RG_A/s0, jnp.log(s0)*2

def xProjectorABCD(A, B, C, D, chi):
    """
    Contract the 2×2 plaquette
              |               |
         ---  A --        --- B ---
              |               |
              |---------------|
                      |
                      |
              |---------------|
              |               |
         ---  C --        --- D ---
              |               |
    indices in order left-up-right-down

        |                   |                       |
        b                   e                       h
        |                   |                       |
    -a---     new_A         ---f-         -----------------------
        |                   |             |                     |
         -------------------        --a---         new_C        --f-
                 |                        |                     |
                 h                        d                     g
                 |                        |                     |
    """
    lenA1, lenB1, lenC1, lenD1 = A.shape[3], B.shape[3], C.shape[1], D.shape[1]
    AB_double = jnp.einsum("abcd,cefg,abCD,CefG->dgDG", A, B, A, B)
    CD_double = jnp.einsum("abcd,cefg,aBCd,CEfg->beBE", C, D, C, D)
    # dAC, RAC =  randomized_eig(AC_double.reshape(lenA1*lenC1, -1), chi)
    # dBD, RBD =  randomized_eig(BD_double.reshape(lenB1*lenD1, -1), chi)
    dAB, RAB = jnp.linalg.eigh((AB_double.reshape(lenA1 * lenB1, -1) + AB_double.reshape(lenA1 * lenB1, -1).T)/2)
    dCD, RCD = jnp.linalg.eigh((CD_double.reshape(lenC1 * lenD1, -1) + CD_double.reshape(lenC1 * lenD1, -1).T)/2)
    RAB = jnp.sqrt(jnp.clip(dAB, eig_eps))[:, None] * RAB.T
    RCD = RCD * jnp.sqrt(jnp.clip(dCD, eig_eps))
    R = RAB @ RCD
    # R is of shape (b ** 2, chi)
    U, S, Vh = jnp.linalg.svd(R)

    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))
    smax = jnp.max(S)
    cut = jnp.maximum(1e-300, 1e-6 * smax)
    inv_sqrt = jnp.where(S > cut, 1.0 / jnp.sqrt(S), 0.0)
    s0 = jnp.maximum(S[0], cut)
    P1 = (RCD @ (Vh.T * inv_sqrt)).reshape(lenA1, lenB1, chi) # shape (b, b, chi)
    P2 = ((inv_sqrt[:, None] * U.T ) @ RAB).reshape(chi, lenC1, lenD1) # shape (chi, b, b)

    new_A = jnp.einsum("abcd,cefg,dgh->abefh", A, B, P1)
    new_C = jnp.einsum("hbe,abcd,cefg->ahfgd", P2, C, D)
    #ABCD = jnp.einsum("abcd, cefg, hdij, igkl->abefkljh", A, B, C, D)
    #jax.debug.print("diff:{}", jnp.linalg.norm(jnp.einsum("abefh,AhFGD->abefFGDA", new_A, new_C) - ABCD))
    #jax.debug.print("S0:{}", S[0])
    return new_A/s0, new_C/s0, jnp.log(s0)*2

def xProjectorABCD2(new_C, new_A, chi):
    lenC1 = new_C.shape[3] ; lenC2 = new_C.shape[4]
    lenA1 = new_A.shape[1] ; lenA2 = new_A.shape[2]

    new_C_double = jnp.einsum("ahfgd,ahfGD->dgDG", new_C, new_C)
    new_A_double = jnp.einsum("abefh,aBEfh->beBE", new_A, new_A)
    dC, RC = jnp.linalg.eigh((new_C_double.reshape(lenC1 * lenC2, -1) + new_C_double.reshape(lenC1 * lenC2, -1).T)/2)
    dA, RA = jnp.linalg.eigh((new_A_double.reshape(lenA1 * lenA2, -1) + new_A_double.reshape(lenA1 * lenA2, -1).T)/2)
    RC = jnp.sqrt(jnp.clip(dC, eig_eps))[:, None] * RC.T
    RA = RA * jnp.sqrt(jnp.clip(dA, eig_eps))

    R = RC @ RA                                      # overlap matrix
    U, S, Vh = jnp.linalg.svd(R)

    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U, S, Vh = U[:, :chi], S[:chi], Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))

    smax = jnp.max(S)
    cut = jnp.maximum(1e-300, 1e-6 * smax)
    inv_sqrt = jnp.where(S > cut, 1.0 / jnp.sqrt(S), 0.0)
    s0 = jnp.maximum(S[0], cut)

    # P₁ : (g, d) → χ         (labelled g d i)
    P1 = (RA @ (Vh.T * inv_sqrt)).reshape(lenC2, lenC1, chi)
    # P₂ : χ → (b, e)         (labelled i b e)
    P2 = ((inv_sqrt[:, None] * U.T) @ RC).reshape(chi, lenA1, lenA2)

    RG_C = jnp.einsum("ahfgd,dgi->ahfi",  new_C, P1)
    RG_A = jnp.einsum("ibe,abefh->aifh",  P2,   new_A)
    #RG_CA = jnp.einsum("ahfi,AiFH->ahfFHA", RG_C, RG_A)
    #new_CA = jnp.einsum("ahfgd,AdgFH->ahfFHA", new_C, new_A)
    #jax.debug.print("diff:{}", jnp.linalg.norm(new_CA - RG_CA))
    #jax.debug.print("S0:{}, C_max:{}, A_max:{}, C_min:{}, A_min:{}", S[0],  RG_C.max(), RG_A.max(), RG_C.min(), RG_A.min())
    return RG_C/s0, RG_A/s0, jnp.log(s0)*2


batch_ygilt_top = vmap(vmap(ygilt_top, (0, 0, 0, 0, None, None, None)), (0, 0, 0, 0, None, None, None))
batch_ygilt_bot = vmap(vmap(ygilt_bot, (0, 0, 0, 0, None, None, None)), (0, 0, 0, 0, None, None, None))
batch_xgilt_left = vmap(vmap(xgilt_left, (0, 0, 0, 0, None, None, None)), (0, 0, 0, 0, None, None, None))
batch_xgilt_right = vmap(vmap(xgilt_right, (0, 0, 0, 0, None, None, None)), (0, 0, 0, 0, None, None, None))

batch_yprojector = vmap(vmap(yProjectorABCD, (0, 0, 0, 0, None)), (0, 0, 0, 0, None))
batch_xprojector = vmap(vmap(xProjectorABCD, (0, 0, 0, 0, None)), (0, 0, 0, 0, None))
batch_yprojector2 = vmap(vmap(yProjectorABCD2, (0, 0, None)), (0, 0, None))
batch_xprojector2 = vmap(vmap(xProjectorABCD2, (0, 0, None)), (0, 0, None))

partial_batch_yprojector = vmap(yProjectorABCD, (0, 0, 0, 0, None))
partial_batch_xprojector = vmap(xProjectorABCD, (0, 0, 0, 0, None))
partial_batch_yprojector2 = vmap(yProjectorABCD2, (0, 0, None))
partial_batch_xprojector2 = vmap(xProjectorABCD2, (0, 0, None))

edge_yprojector = vmap(yProjectorABCD, (0, 0, 0, 0, None))
edge_xprojector = vmap(xProjectorABCD, (0, 0, 0, 0, None))
edge_yprojector2 = vmap(yProjectorABCD2, (0, 0, None))
edge_xprojector2 = vmap(xProjectorABCD2, (0, 0, None))

@partial(jax.jit, static_argnums=(-1,), donate_argnums=(0, 1, 2, 3))
def y_row_first_stream(A_row, B_row, C_row, D_row, bound_T, chi):
    """
    Stream a single row:
      - first column -> yProjectorABCD -> new_A0,new_B0
      - left boundary on new_A0 -> RG_A_ini
      - for j=1..W-1: (new_B_prev, new_Aj) -> yProjectorABCD2 -> RG_B_{j-1}, RG_A_j
      - right boundary on final new_B_prev -> RG_B_end
    Returns:
      RG_A_full: (W, b, h, g)
      RG_B_full: (W, h, b, g)
      rg_scale:  scalar
    """

    new_A0, new_B0, rg1_0 = yProjectorABCD(A_row[0], B_row[0], C_row[0], D_row[0], chi)
    RG_A_ini = jnp.tile(jnp.einsum("abhge, e, a -> bhg", new_A0, bound_T, bound_T)[None, :, :, :],  (chi, 1, 1, 1))/chi  # (b,h,g)

    def step(carry, xj):
        new_B_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Bj, rg1 = yProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_B_jm1, RG_A_j, rg2 = yProjectorABCD2(new_B_prev, new_Aj, chi)
        # outputs have shapes: RG_B_jm1: (h,b,g), RG_A_j: (b,h,g)
        return (new_Bj, rg1_acc + rg1, rg2_acc + rg2), (RG_B_jm1, RG_A_j)

    # scan columns 1..W-1
    (new_B_last, rg1_sum, rg2_sum), (RG_B_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_B0, rg1_0, jnp.array(0.0, new_B0.dtype)),
        (A_row[1:], B_row[1:], C_row[1:], D_row[1:])
    )
    # boundary on the right
    RG_B_end = jnp.tile(jnp.einsum("hbcfg, c, f -> hbg", new_B_last, bound_T, bound_T)[:, :, None, :], (1, 1, chi, 1)) / chi  # (h,b,g)

    # stitch full sequences (no tile/concat-churn)
    RG_A_full = jnp.concatenate((
        RG_A_ini[None, ...],   # (1, b,h,g)
        RG_A_seq               # (W-1, b,h,g)
    ), axis=0)                                           # (W, b,h,g)
    RG_B_full = jnp.concatenate((
        RG_B_seq,              # (W-1, h,b,g)
        RG_B_end[None, ...]    # (1,   h,b,g)
    ), axis=0)                                           # (W, h,b,g)
    return RG_A_full, RG_B_full, jnp.sum(rg1_sum) + jnp.sum(rg2_sum)

@partial(jax.jit, static_argnums=(-1,), donate_argnums=(0, 1, 2, 3))
def y_row_first_stream_oddx(A_row, B_row, C_row, D_row, bound_T, chi):
    """
    Stream a single row:
      - first column -> yProjectorABCD -> new_A0,new_B0
      - left boundary on new_A0 -> RG_A_ini
      - for j=1..W-1: (new_B_prev, new_Aj) -> yProjectorABCD2 -> RG_B_{j-1}, RG_A_j
      - right boundary on final new_B_prev -> RG_B_end
    Returns:
      RG_A_full: (W, b, h, g)
      RG_B_full: (W, h, b, g)
      rg_scale:  scalar
    """

    new_A0, new_B0, rg1_0 = yProjectorABCD(A_row[0], B_row[0], C_row[0], D_row[0], chi)
    RG_A_ini = jnp.tile(jnp.einsum("abhge, e, a -> bhg", new_A0, bound_T, bound_T)[None, :, :, :],  (chi, 1, 1, 1))/chi  # (b,h,g)

    def step(carry, xj):
        new_B_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Bj, rg1 = yProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_B_jm1, RG_A_j, rg2 = yProjectorABCD2(new_B_prev, new_Aj, chi)
        # outputs have shapes: RG_B_jm1: (h,b,g), RG_A_j: (b,h,g)
        return (new_Bj, rg1_acc + rg1, rg2_acc + rg2), (RG_B_jm1, RG_A_j)
    # scan columns 1..W-1
    (new_B_last, rg1_sum, rg2_sum), (RG_B_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_B0, rg1_0, jnp.array(0.0, new_B0.dtype)),
        (A_row[1:-1], B_row[1:], C_row[1:-1], D_row[1:])
    )
    # boundary on the right
    A_end = jnp.tile(jnp.einsum("abcd, edfg, c, f->abge", A_row[-1], C_row[-1], bound_T, bound_T)[:, :, None], (1, 1, chi, 1, 1))/chi
    RG_B_end, RG_A_end, rg3 = yProjectorABCD2(new_B_last, A_end, chi)
    # stitch full sequences (no tile/concat-churn)
    RG_A_full = jnp.concatenate((
        RG_A_ini[None, ...],   # (1, b,h,g)
        RG_A_seq          ,     # (W-1, b,h,g)
        RG_A_end[None, ...]
    ), axis=0)                                           # (W, b,h,g)
    RG_B_full = jnp.concatenate((
        RG_B_seq,              # (W-1, h,b,g)
        RG_B_end[None, ...]    # (1,   h,b,g)
    ), axis=0)                                           # (W, h,b,g)
    return RG_A_full, RG_B_full,  jnp.sum(rg1_sum) + jnp.sum(rg2_sum)+ jnp.sum(rg3)




@partial(jax.jit, static_argnums=(-1,), donate_argnums=(0, 1, 2, 3))
def y_row_stream(A_row, B_row, C_row, D_row, chi):
    """
    Stream a single row:
      - first column -> yProjectorABCD -> new_A0,new_B0
      - left boundary on new_A0 -> RG_A_ini
      - for j=1..W-1: (new_B_prev, new_Aj) -> yProjectorABCD2 -> RG_B_{j-1}, RG_A_j
      - right boundary on final new_B_prev -> RG_B_end
    Returns:
      RG_A_full: (W, b, h, g)
      RG_B_full: (W, h, b, g)
      rg_scale:  scalar
    """

    new_A0, new_B0, rg1_0 = yProjectorABCD(A_row[0], B_row[0], C_row[0], D_row[0], chi)
    RG_A_ini = jnp.sum(new_A0, axis=-1)
    def step(carry, xj):
        new_B_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Bj, rg1 = yProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_B_jm1, RG_A_j, rg2 = yProjectorABCD2(new_B_prev, new_Aj, chi)
        # outputs have shapes: RG_B_jm1: (h,b,g), RG_A_j: (b,h,g)
        return (new_Bj, rg1_acc + rg1, rg2_acc + rg2), (RG_B_jm1, RG_A_j)

    # scan columns 1..W-1
    (new_B_last, rg1_sum, rg2_sum), (RG_B_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_B0, rg1_0, jnp.array(0.0, new_B0.dtype)),
        (A_row[1:], B_row[1:], C_row[1:], D_row[1:])
    )
    # boundary on the right
    RG_B_end = jnp.sum(new_B_last, axis = -2)
    # stitch full sequences (no tile/concat-churn)
    RG_A_full = jnp.concatenate((
        RG_A_ini[None, ...],   # (1, b,h,g)
        RG_A_seq               # (W-1, b,h,g)
    ), axis=0)                                           # (W, b,h,g)

    RG_B_full = jnp.concatenate((
        RG_B_seq,              # (W-1, h,b,g)
        RG_B_end[None, ...]    # (1,   h,b,g)
    ), axis=0)                                           # (W, h,b,g)

    return RG_A_full, RG_B_full, jnp.sum(rg1_sum) + jnp.sum(rg2_sum)

@partial(jax.jit, static_argnums=(-1,), donate_argnums=(0, 1, 2, 3))
def y_row_stream_oddx(A_row, B_row, C_row, D_row, chi):
    """
    Stream a single row:
      - first column -> yProjectorABCD -> new_A0,new_B0
      - left boundary on new_A0 -> RG_A_ini
      - for j=1..W-1: (new_B_prev, new_Aj) -> yProjectorABCD2 -> RG_B_{j-1}, RG_A_j
      - right boundary on final new_B_prev -> RG_B_end
    Returns:
      RG_A_full: (W, b, h, g)
      RG_B_full: (W, h, b, g)
      rg_scale:  scalar
    """

    new_A0, new_B0, rg1_0 = yProjectorABCD(A_row[0], B_row[0], C_row[0], D_row[0], chi)
    RG_A_ini = jnp.sum(new_A0, axis=-1)
    def step(carry, xj):
        new_B_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Bj, rg1 = yProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_B_jm1, RG_A_j, rg2 = yProjectorABCD2(new_B_prev, new_Aj, chi)
        # outputs have shapes: RG_B_jm1: (h,b,g), RG_A_j: (b,h,g)
        return (new_Bj, rg1_acc + rg1, rg2_acc + rg2), (RG_B_jm1, RG_A_j)

    # scan columns 1..W-1
    (new_B_last, rg1_sum, rg2_sum), (RG_B_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_B0, rg1_0, jnp.array(0.0, new_B0.dtype)),
        (A_row[1:-1], B_row[1:], C_row[1:-1], D_row[1:])
    )
    # boundary on the right
    RG_B_end, RG_A_end, rg3 = yProjectorABCD2(new_B_last, jnp.einsum('abcd, edfg->abcge', A_row[-1], C_row[-1]), chi)
    # stitch full sequences (no tile/concat-churn)
    RG_A_full = jnp.concatenate((
        RG_A_ini[None, ...],   # (1, b,h,g)
        RG_A_seq,               # (W-1, b,h,g)
        RG_A_end[None, ...]
    ), axis=0)                                           # (W, b,h,g)

    RG_B_full = jnp.concatenate((
        RG_B_seq,              # (W-1, h,b,g)
        RG_B_end[None, ...]    # (1,   h,b,g)
    ), axis=0)                                           # (W, h,b,g)

    return RG_A_full, RG_B_full, jnp.sum(rg1_sum) + jnp.sum(rg2_sum) + rg3


@partial(jax.jit, static_argnums=(4,), donate_argnums=(0, 1, 2, 3))
def y_last_row_stream(A_row, B_row, C_row, D_row, chi, bound_T):
    """
    Stream a single row:
      - first column -> yProjectorABCD -> new_A0,new_B0
      - left boundary on new_A0 -> RG_A_ini
      - for j=1..W-1: (new_B_prev, new_Aj) -> yProjectorABCD2 -> RG_B_{j-1}, RG_A_j
      - right boundary on final new_B_prev -> RG_B_end
    Returns:
      RG_A_full: (W, b, h, g)
      RG_B_full: (W, h, b, g)
      rg_scale:  scalar
    """

    new_A0, new_B0, rg1_0 = yProjectorABCD(A_row[0], B_row[0], C_row[0], D_row[0], chi)
    RG_A_ini = jnp.einsum("abhge, e->abhg", new_A0, bound_T)
    def step(carry, xj):
        new_B_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Bj, rg1 = yProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_B_jm1, RG_A_j, rg2 = yProjectorABCD2(new_B_prev, new_Aj, chi)
        # outputs have shapes: RG_B_jm1: (h,b,g), RG_A_j: (b,h,g)
        return (new_Bj, rg1_acc + rg1, rg2_acc + rg2), (RG_B_jm1, RG_A_j)

    # scan columns 1..W-1
    (new_B_last, rg1_sum, rg2_sum), (RG_B_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_B0, rg1_0, jnp.array(0.0, new_B0.dtype)),
        (A_row[1:], B_row[1:], C_row[1:], D_row[1:])
    )
    # boundary on the right
    RG_B_end = jnp.einsum("hbcfg, f->hbcg", new_B_last, bound_T)
    # stitch full sequences (no tile/concat-churn)
    RG_A_full = jnp.concatenate((
        RG_A_ini[None, ...],   # (1, b,h,g)
        RG_A_seq               # (W-1, b,h,g)
    ), axis=0)                                           # (W, b,h,g)

    RG_B_full = jnp.concatenate((
        RG_B_seq,              # (W-1, h,b,g)
        RG_B_end[None, ...]    # (1,   h,b,g)
    ), axis=0)                                           # (W, h,b,g)

    return RG_A_full, RG_B_full, jnp.sum(rg1_sum) + jnp.sum(rg2_sum)

@partial(jax.jit, static_argnums=(4,), donate_argnums=(0, 1, 2, 3))
def y_last_row_odd_stream(A_row, B_row, C_row, D_row, chi, bound_T):
    """
    Stream a single row:
      - first column -> yProjectorABCD -> new_A0,new_B0
      - left boundary on new_A0 -> RG_A_ini
      - for j=1..W-1: (new_B_prev, new_Aj) -> yProjectorABCD2 -> RG_B_{j-1}, RG_A_j
      - right boundary on final new_B_prev -> RG_B_end
    Returns:
      RG_A_full: (W, b, h, g)
      RG_B_full: (W, h, b, g)
      rg_scale:  scalar
    """

    new_A0, new_B0, rg1_0 = yProjectorABCD(A_row[0], B_row[0], C_row[0], D_row[0], chi)
    RG_A_ini = jnp.einsum("abhge, e->abhg", new_A0, bound_T)
    def step(carry, xj):
        new_B_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Bj, rg1 = yProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_B_jm1, RG_A_j, rg2 = yProjectorABCD2(new_B_prev, new_Aj, chi)
        # outputs have shapes: RG_B_jm1: (h,b,g), RG_A_j: (b,h,g)
        return (new_Bj, rg1_acc + rg1, rg2_acc + rg2), (RG_B_jm1, RG_A_j)

    # scan columns 1..W-1
    (new_B_last, rg1_sum, rg2_sum), (RG_B_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_B0, rg1_0, jnp.array(0.0, new_B0.dtype)),
        (A_row[1:-1], B_row[1:], C_row[1:-1], D_row[1:])
    )
    A_end = jnp.einsum("abcd, edfg, f->abcge", A_row[-1], C_row[-1], bound_T)
    RG_B_end, RG_A_end, rg3 = yProjectorABCD2(new_B_last, A_end, chi)

    # stitch full sequences (no tile/concat-churn)
    RG_A_full = jnp.concatenate((
        RG_A_ini[None, ...],   # (1, b,h,g)
        RG_A_seq         ,      # (W-1, b,h,g)
        RG_A_end[None, ...]
    ), axis=0)                                           # (W, b,h,g)

    RG_B_full = jnp.concatenate((
        RG_B_seq,              # (W-1, h,b,g)
        RG_B_end[None, ...]    # (1,   h,b,g)
    ), axis=0)                                           # (W, h,b,g)

    return RG_A_full, RG_B_full, jnp.sum(rg1_sum) + jnp.sum(rg2_sum)+ jnp.sum(rg3)

@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_first_ystep_streaming(A, B, C, D, chi, bound_T):
    """
    Even-y, even-x version of your HOTRG_first_ystep but streaming in 2 scans.
    Shapes:
      A,B,C,D: (Y, X, χ, χ, χ, χ)  # your 4-leg grid tensors
    Returns:
      A2,B2,C2,D2 and total rg_scale (same contract as your original)
    """
    def row_step(carry, XYrow):
        rg_acc = carry
        RG_A_full, RG_B_full, rg_row = y_row_first_stream(
            XYrow[0], XYrow[1], XYrow[2], XYrow[3], bound_T, chi
        )  # (X, b,h,g), (X, h,b,g)


        return (rg_acc + rg_row), (RG_A_full, RG_B_full)

    # scan over Y rows (no giant vmap)
    rg_total, (A_rows, B_rows) = jax.lax.scan(
        row_step,
        jnp.array([0.0]),
        (A, B, C, D)
    )
    return A_rows[::2], B_rows[::2], A_rows[1::2], B_rows[1::2], rg_total

@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_first_ystep_streaming_oddx(A, B, C, D, chi, bound_T):
    """
    Even-y, even-x version of your HOTRG_first_ystep but streaming in 2 scans.
    Shapes:
      A,B,C,D: (Y, X, χ, χ, χ, χ)  # your 4-leg grid tensors
    Returns:
      A2,B2,C2,D2 and total rg_scale (same contract as your original)
    """
    def row_step(carry, XYrow):
        rg_acc = carry
        RG_A_full, RG_B_full, rg_row = y_row_first_stream_oddx(
            XYrow[0], XYrow[1], XYrow[2], XYrow[3], bound_T, chi
        )  # (X, b,h,g), (X, h,b,g)


        return (rg_acc + rg_row), (RG_A_full, RG_B_full)

    # scan over Y rows (no giant vmap)
    rg_total, (A_rows, B_rows) = jax.lax.scan(
        row_step,
        jnp.array(0.0, A.dtype),
        (A, B, C, D)
    )
    return A_rows[::2], B_rows[::2], A_rows[1::2], B_rows[1::2], rg_total



@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_ystep_streaming(A, B, C, D, chi):
    """
    Even-y, even-x version of your HOTRG_first_ystep but streaming in 2 scans.
    Shapes:
      A,B,C,D: (Y, X, χ, χ, χ, χ)  # your 4-leg grid tensors
    Returns:
      A2,B2,C2,D2 and total rg_scale (same contract as your original)
    """
    def row_step(carry, XYrow):
        rg_acc = carry
        RG_A_full, RG_B_full, rg_row = y_row_stream(
            XYrow[0], XYrow[1], XYrow[2], XYrow[3], chi
        )  # (X, b,h,g), (X, h,b,g)

        return (rg_acc + rg_row), (RG_A_full, RG_B_full)

    # scan over Y rows (no giant vmap)
    rg_total, (A_rows, B_rows) = jax.lax.scan(
        row_step,
        jnp.array(0.0, A.dtype),
        (A, B, C, D)
    )
    return A_rows[::2], B_rows[::2], A_rows[1::2], B_rows[1::2], rg_total

@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_ystep_streaming_oddx(A, B, C, D, chi):
    def row_step(carry, XYrow):
        rg_acc = carry
        RG_A_full, RG_B_full, rg_row = y_row_stream_oddx(
            XYrow[0], XYrow[1], XYrow[2], XYrow[3], chi
        )  # (X, b,h,g), (X, h,b,g)

        return (rg_acc + rg_row), (RG_A_full, RG_B_full)

    # scan over Y rows (no giant vmap)
    rg_total, (A_rows, B_rows) = jax.lax.scan(
        row_step,
        jnp.array(0.0, A.dtype),
        (A, B, C, D)
    )
    return A_rows[::2], B_rows[::2], A_rows[1::2], B_rows[1::2], rg_total



@partial(jax.jit, static_argnums=(-1,), donate_argnums=(0, 1, 2, 3))
def x_col_first_stream(A_col, B_col, C_col, D_col, bound_T, chi):
    """
    A_col, B_col, C_col, D_col: (Y, χ, χ, χ, χ)
    Returns:
      RG_A_full: (Y, a, χ, f, h)
      RG_C_full: (Y, a, h, f, χ)
      rg_scale:  scalar
    """
    # first row
    new_A0, new_C0, rg1_0 = xProjectorABCD(A_col[0], B_col[0], C_col[0], D_col[0], chi)
    RG_A_ini = jnp.tile(jnp.einsum("abefh, b, e -> afh", new_A0, bound_T, bound_T)[:, None, :, :],(1, chi, 1, 1)) / chi  # (a,χ,f,h)

    def step(carry, xj):
        new_C_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Cj, rg1 = xProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_C_im1, RG_A_j, rg2 = xProjectorABCD2(new_C_prev, new_Aj, chi)  # (a,h,f,χ), (a,χ,f,h)
        return (new_Cj, rg1_acc + rg1, rg2_acc + rg2), (RG_C_im1, RG_A_j)

    # scan rows 1..Y-1
    (new_C_last, rg1_sum, rg2_sum), (RG_C_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_C0, rg1_0, jnp.array(0.0, new_C0.dtype)),
        (A_col[1:], B_col[1:], C_col[1:], D_col[1:])
    )

    RG_C_end = jnp.tile(jnp.einsum("ahfgd, d, g -> ahf", new_C_last, bound_T, bound_T)[..., None], (1, 1 ,1, chi)) / chi  # (a,h,f,χ)

    # stitch sequences
    RG_A_full = jnp.concatenate((RG_A_ini[None, ...], RG_A_seq), axis=0)  # (Y, a,χ,f,h)
    RG_C_full = jnp.concatenate((RG_C_seq,  RG_C_end[None, ...]), axis=0)  # (Y, a,h,f,χ)

    return RG_A_full, RG_C_full,  jnp.sum(rg1_sum) + jnp.sum(rg2_sum)

@partial(jax.jit, static_argnums=(-1,), donate_argnums=(0, 1, 2, 3) )
def x_col_first_stream_oddy(A_col, B_col, C_col, D_col, bound_T, chi):
    """
    A_col, B_col, C_col, D_col: (Y, χ, χ, χ, χ)
    Returns:
      RG_A_full: (Y, a, χ, f, h)
      RG_C_full: (Y, a, h, f, χ)
      rg_scale:  scalar
    """
    # first row
    new_A0, new_C0, rg1_0 = xProjectorABCD(A_col[0], B_col[0], C_col[0], D_col[0], chi)
    RG_A_ini = jnp.tile(jnp.einsum("abefh, b, e -> afh", new_A0, bound_T, bound_T)[:, None],(1, chi, 1, 1)) / chi  # (a,χ,f,h)

    def step(carry, xj):
        new_C_prev, rg1_acc, rg2_acc = carry
        new_Aj, new_Cj, rg1 = xProjectorABCD(xj[0], xj[1], xj[2], xj[3], chi)
        RG_C_im1, RG_A_j, rg2 = xProjectorABCD2(new_C_prev, new_Aj, chi)  # (a,h,f,χ), (a,χ,f,h)
        return (new_Cj, rg1_acc + rg1, rg2_acc + rg2), (RG_C_im1, RG_A_j)

    # scan rows 1..Y-1
    (new_C_last, rg1_sum, rg2_sum), (RG_C_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_C0, rg1_0, jnp.array(0.0, new_C0.dtype)),
        (A_col[1:-1], B_col[1:-1], C_col[1:], D_col[1:])
    )
    A_end = jnp.tile(jnp.einsum("abcd, cefg, d, g->abef", A_col[-1], B_col[-1], bound_T, bound_T)[..., None], (1, 1, 1, 1, chi))/chi

    RG_C_end, RG_A_end, rg3 = xProjectorABCD2(new_C_last, A_end, chi)
    # stitch sequences
    RG_A_full = jnp.concatenate((RG_A_ini[None], RG_A_seq, RG_A_end[None]), axis=0)  # (Y, a,χ,f,h)
    RG_C_full = jnp.concatenate((RG_C_seq,  RG_C_end[None]), axis=0)  # (Y, a,h,f,χ)

    return RG_A_full, RG_C_full, jnp.sum(rg1_sum) + jnp.sum(rg2_sum) + jnp.sum(rg3)


@partial(jax.jit, static_argnums=(-1,), donate_argnums=(0, 1, 2, 3))
def x_col_stream(A_col, B_col, C_col, D_col, chi):
    """
    A_col, B_col, C_col, D_col: (Y, χ, χ, χ, χ)
    Returns:
      RG_A_full: (Y, a, χ, f, h)
      RG_C_full: (Y, a, h, f, χ)
      rg_scale:  scalar
    """
    # first row
    new_A0, new_C0, rg1_0 = xProjectorABCD(A_col[0], B_col[0], C_col[0], D_col[0], chi)
    RG_A_ini = jnp.sum(new_A0, axis = 2)

    def step(carry, xj):
        new_C_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Cj, rg1 = xProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_C_im1, RG_A_j, rg2 = xProjectorABCD2(new_C_prev, new_Aj, chi)  # (a,h,f,χ), (a,χ,f,h)
        return (new_Cj, rg1_acc + rg1, rg2_acc + rg2), (RG_C_im1, RG_A_j)

    # scan rows 1..Y-1
    (new_C_last, rg1_sum, rg2_sum), (RG_C_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_C0, rg1_0, jnp.array(0.0, new_C0.dtype)),
        (A_col[1:], B_col[1:], C_col[1:], D_col[1:])
    )

    # bottom boundary on the last new_C:
    RG_C_end = jnp.sum(new_C_last, axis = -1)      # (a,h,f)

    # stitch sequences
    RG_A_full = jnp.concatenate((RG_A_ini[None, ...], RG_A_seq), axis=0)  # (Y, a,χ,f,h)
    RG_C_full = jnp.concatenate((RG_C_seq,  RG_C_end[None, ...]), axis=0)  # (Y, a,h,f,χ)

    return RG_A_full, RG_C_full, jnp.sum(rg1_sum) + jnp.sum(rg2_sum)

@partial(jax.jit, static_argnums=(-1,), donate_argnums=(0, 1, 2, 3))
def x_col_stream_oddy(A_col, B_col, C_col, D_col, chi):
    """
    A_col, B_col, C_col, D_col: (Y, χ, χ, χ, χ)
    Returns:
      RG_A_full: (Y, a, χ, f, h)
      RG_C_full: (Y, a, h, f, χ)
      rg_scale:  scalar
    """
    # first row
    new_A0, new_C0, rg1_0 = xProjectorABCD(A_col[0], B_col[0], C_col[0], D_col[0], chi)
    RG_A_ini = jnp.sum(new_A0, axis = 1)

    def step(carry, xj):
        new_C_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Cj, rg1 = xProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_C_im1, RG_A_j, rg2 = xProjectorABCD2(new_C_prev, new_Aj, chi)  # (a,h,f,χ), (a,χ,f,h)
        return (new_Cj, rg1_acc + rg1, rg2_acc + rg2), (RG_C_im1, RG_A_j)

    # scan rows 1..Y-1
    (new_C_last, rg1_sum, rg2_sum), (RG_C_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_C0, rg1_0, jnp.array(0.0, new_C0.dtype)),
        (A_col[1:-1], B_col[1:-1], C_col[1:], D_col[1:])
    )
    A_end = jnp.einsum("abcd, cefg->abefg", A_col[-1], B_col[-1])

    # bottom boundary on the last new_C:
    RG_C_end, RG_A_end, rg3 = xProjectorABCD2(new_C_last, A_end, chi)      # (a,h,f)

    # stitch sequences
    RG_A_full = jnp.concatenate((RG_A_ini[None, ...], RG_A_seq, RG_A_end[None]), axis=0)  # (Y, a,χ,f,h)
    RG_C_full = jnp.concatenate((RG_C_seq,  RG_C_end[None, ...]), axis=0)  # (Y, a,h,f,χ)

    return RG_A_full, RG_C_full, jnp.sum(rg1_sum) + jnp.sum(rg2_sum) + rg3

@partial(jax.jit, static_argnums=(4,), donate_argnums=(0, 1, 2, 3))
def x_last_col_stream(A_col, B_col, C_col, D_col, chi, bound_T):
    """
    A_col, B_col, C_col, D_col: (Y, χ, χ, χ, χ)
    Returns:
      RG_A_full: (Y, a, χ, f, h)
      RG_C_full: (Y, a, h, f, χ)
      rg_scale:  scalar
    """
    # first row
    print(A_col[0].shape, B_col[0].shape, C_col[0].shape, D_col[0].shape)
    new_A0, new_C0, rg1_0 = xProjectorABCD(A_col[0], B_col[0], C_col[0], D_col[0], chi)
    RG_A_ini = jnp.einsum("abefg, e->abfg", new_A0, bound_T)

    def step(carry, xj):
        new_C_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Cj, rg1 = xProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_C_im1, RG_A_j, rg2 = xProjectorABCD2(new_C_prev, new_Aj, chi)  # (a,h,f,χ), (a,χ,f,h)
        return (new_Cj, rg1_acc + rg1, rg2_acc + rg2), (RG_C_im1, RG_A_j)

    # scan rows 1..Y-1
    (new_C_last, rg1_sum, rg2_sum), (RG_C_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_C0, rg1_0, jnp.array(0.0, new_C0.dtype)),
        (A_col[1:], B_col[1:], C_col[1:], D_col[1:])
    )

    RG_C_end = jnp.einsum("ahbge, g->ahbe", new_C_last, bound_T)

    # stitch sequences
    RG_A_full = jnp.concatenate((RG_A_ini[None, ...], RG_A_seq), axis=0)  # (Y, a,χ,f,h)
    RG_C_full = jnp.concatenate((RG_C_seq,  RG_C_end[None, ...]), axis=0)  # (Y, a,h,f,χ)

    return RG_A_full, RG_C_full, jnp.sum(rg1_sum) + jnp.sum(rg2_sum)


@partial(jax.jit, static_argnums=(4,), donate_argnums=(0, 1, 2, 3))
def x_last_col_odd_stream(A_col, B_col, C_col, D_col, chi, bound_T):
    """
    A_col, B_col, C_col, D_col: (Y, χ, χ, χ, χ)
    Returns:
      RG_A_full: (Y, a, χ, f, h)
      RG_C_full: (Y, a, h, f, χ)
      rg_scale:  scalar
    """
    print(A_col.shape, B_col.shape, C_col.shape, D_col.shape)
    # first row
    new_A0, new_C0, rg1_0 = xProjectorABCD(A_col[0], B_col[0], C_col[0], D_col[0], chi)
    RG_A_ini = jnp.einsum("abefg, e->abfg", new_A0, bound_T)

    def step(carry, xj):
        new_C_prev, rg1_acc, rg2_acc = carry
        Aj, Bj, Cj, Dj = xj
        new_Aj, new_Cj, rg1 = xProjectorABCD(Aj, Bj, Cj, Dj, chi)
        RG_C_im1, RG_A_j, rg2 = xProjectorABCD2(new_C_prev, new_Aj, chi)  # (a,h,f,χ), (a,χ,f,h)
        return (new_Cj, rg1_acc + rg1, rg2_acc + rg2), (RG_C_im1, RG_A_j)

    # scan rows 1..Y-1
    (new_C_last, rg1_sum, rg2_sum), (RG_C_seq, RG_A_seq) = jax.lax.scan(
        step,
        (new_C0, rg1_0, jnp.array(0.0, new_C0.dtype)),
        (A_col[1:-1], B_col[1:-1], C_col[1:], D_col[1:])
    )
    A_end = jnp.einsum("abcd, cefg, g->abefd", A_col[-1], B_col[-1], bound_T)
    # bottom boundary on the last new_C:
    RG_C_end, RG_A_end, rg3 = xProjectorABCD2(new_C_last, A_end, chi)      # (a,h,f)

    # stitch sequences
    RG_A_full = jnp.concatenate((RG_A_ini[None, ...], RG_A_seq, RG_A_end[None]), axis=0)  # (Y, a,χ,f,h)
    RG_C_full = jnp.concatenate((RG_C_seq,  RG_C_end[None, ...]), axis=0)  # (Y, a,h,f,χ)

    return RG_A_full, RG_C_full, jnp.sum(rg1_sum) + jnp.sum(rg2_sum) + jnp.sum(rg3)


@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_first_xstep_streaming(A, B, C, D, chi, bound_T):
    """
    A,B,C,D: (Y, X, χ, χ, χ, χ)
    Returns:
      A2,B2,C2,D2: downsampled in X (columns halved), same contract as your x-step
      rg_total:    scalar
    """
    # scan over columns → feed each (Y, …) column into x_col_stream
    def col_step(carry, XYcol):
        rg_acc = carry
        A_col, B_col, C_col, D_col = XYcol  # each (Y, χ,χ,χ,χ)
        RG_A_full, RG_C_full, rg_col = x_col_first_stream(A_col, B_col, C_col, D_col, bound_T, chi)  # (Y,…), (Y,…)
        return jnp.sum(rg_acc) + jnp.sum(rg_col), (RG_A_full, RG_C_full)

    rg_total, (A_cols, C_cols) = jax.lax.scan(
        col_step,
        0.,
        (jnp.transpose(A, (1, 0, 2, 3, 4, 5)), jnp.transpose(B, (1, 0, 2, 3, 4, 5)), jnp.transpose(C, (1, 0, 2, 3, 4, 5)), jnp.transpose(D, (1, 0, 2, 3, 4, 5)))
    )
    # A_cols: (X, Y, a,χ,f,h) ; C_cols: (X, Y, a,h,f,χ)

    return jnp.transpose(A_cols, (1, 0, 2, 3, 4, 5))[:, ::2], jnp.transpose(A_cols, (1, 0, 2, 3, 4, 5))[:, 1::2], jnp.transpose(C_cols, (1, 0, 2, 3, 4, 5))[:,::2], jnp.transpose(C_cols, (1, 0, 2, 3, 4, 5))[:, 1::2], rg_total

@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_first_xstep_streaming_oddy(A, B, C, D, chi, bound_T):
    """
    A,B,C,D: (Y, X, χ, χ, χ, χ)
    Returns:
      A2,B2,C2,D2: downsampled in X (columns halved), same contract as your x-step
      rg_total:    scalar
    """
    # scan over columns → feed each (Y, …) column into x_col_stream
    def col_step(carry, XYcol):
        rg_acc = carry
        A_col, B_col, C_col, D_col = XYcol  # each (Y, χ,χ,χ,χ)
        RG_A_full, RG_C_full, rg_col = x_col_first_stream_oddy(A_col, B_col, C_col, D_col, bound_T, chi)  # (Y,…), (Y,…)
        return rg_acc + jnp.sum(rg_col), (RG_A_full, RG_C_full)

    rg_total, (A_cols, C_cols) = jax.lax.scan(
        col_step,
        0.,
        (jnp.transpose(A, (1, 0, 2, 3, 4, 5)), jnp.transpose(B, (1, 0, 2, 3, 4, 5)), jnp.transpose(C, (1, 0, 2, 3, 4, 5)), jnp.transpose(D, (1, 0, 2, 3, 4, 5)))
    )
    # A_cols: (X, Y, a,χ,f,h) ; C_cols: (X, Y, a,h,f,χ)
    return jnp.transpose(A_cols, (1, 0, 2, 3, 4, 5))[:, ::2], jnp.transpose(A_cols, (1, 0, 2, 3, 4, 5))[:, 1::2], jnp.transpose(C_cols, (1, 0, 2, 3, 4, 5))[:,::2], jnp.transpose(C_cols, (1, 0, 2, 3, 4, 5))[:, 1::2], rg_total


@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_xstep_streaming(A, B, C, D, chi):
    """
    A,B,C,D: (Y, X, χ, χ, χ, χ)
    Returns:
      A2,B2,C2,D2: downsampled in X (columns halved), same contract as your x-step
      rg_total:    scalar
    """
    # scan over columns → feed each (Y, …) column into x_col_stream
    def col_step(carry, XYcol):
        rg_acc = carry
        A_col, B_col, C_col, D_col = XYcol  # each (Y, χ,χ,χ,χ)
        RG_A_full, RG_C_full, rg_col = x_col_stream(A_col, B_col, C_col, D_col, chi)  # (Y,…), (Y,…)
        return (rg_acc + rg_col), (RG_A_full, RG_C_full)

    rg_total, (A_cols, C_cols) = jax.lax.scan(
        col_step,
        jnp.array([0.]),
        (jnp.transpose(A, (1, 0, 2, 3, 4, 5)), jnp.transpose(B, (1, 0, 2, 3, 4, 5)), jnp.transpose(C, (1, 0, 2, 3, 4, 5)), jnp.transpose(D, (1, 0, 2, 3, 4, 5)))
    )
    # A_cols: (X, Y, a,χ,f,h) ; C_cols: (X, Y, a,h,f,χ)

    return jnp.transpose(A_cols, (1, 0, 2, 3, 4, 5))[:, ::2], jnp.transpose(A_cols, (1, 0, 2, 3, 4, 5))[:, 1::2], jnp.transpose(C_cols, (1, 0, 2, 3, 4, 5))[:,::2], jnp.transpose(C_cols, (1, 0, 2, 3, 4, 5))[:, 1::2], rg_total

@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_xstep_streaming_oddy(A, B, C, D, chi):
    """
    A,B,C,D: (Y, X, χ, χ, χ, χ)
    Returns:
      A2,B2,C2,D2: downsampled in X (columns halved), same contract as your x-step
      rg_total:    scalar
    """
    # scan over columns → feed each (Y, …) column into x_col_stream
    def col_step(carry, XYcol):
        rg_acc = carry
        A_col, B_col, C_col, D_col = XYcol  # each (Y, χ,χ,χ,χ)
        RG_A_full, RG_C_full, rg_col = x_col_stream_oddy(A_col, B_col, C_col, D_col, chi)  # (Y,…), (Y,…)
        return (rg_acc + rg_col), (RG_A_full, RG_C_full)

    rg_total, (A_cols, C_cols) = jax.lax.scan(
        col_step,
        jnp.array([0.]),
        (jnp.transpose(A, (1, 0, 2, 3, 4, 5)), jnp.transpose(B, (1, 0, 2, 3, 4, 5)), jnp.transpose(C, (1, 0, 2, 3, 4, 5)), jnp.transpose(D, (1, 0, 2, 3, 4, 5)))
    )
    # A_cols: (X, Y, a,χ,f,h) ; C_cols: (X, Y, a,h,f,χ)

    return jnp.transpose(A_cols, (1, 0, 2, 3, 4, 5))[:, ::2], jnp.transpose(A_cols, (1, 0, 2, 3, 4, 5))[:, 1::2], jnp.transpose(C_cols, (1, 0, 2, 3, 4, 5))[:,::2], jnp.transpose(C_cols, (1, 0, 2, 3, 4, 5))[:, 1::2], rg_total


@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_first_ystep(A, B, C, D, chi, bound_T):
    y = A.shape[0] + C.shape[0]
    x = A.shape[1] + D.shape[1]
    rg_scale3 = 0 ; rg_scale4 = 0
    if y % 2 == 0 and x % 2 == 0:
        #print("first y, y % 2 == 0 and x % 2 == 0")
        A, B, C, D, rg_scale1 = HOTRG_first_ystep_streaming(A, B, C, D, chi, bound_T)
        rg_scale2 = 0; rg_scale3 = 0; rg_scale4 = 0

    elif y % 2 == 0 and x % 2 == 1:
        #print("first y, y % 2 == 0 and x % 2 == 1")

        A, B, C, D, rg_scale1 = HOTRG_first_ystep_streaming_oddx(A, B, C, D, chi, bound_T)
        rg_scale2 = 0; rg_scale3 = 0; rg_scale4 = 0

    elif y % 2 == 1 and x % 2 == 0:

        #print("first y, y % 2 == 1 and x % 2 == 0:")

        A_last_row = A[-1] ; B_last_row = B[-1]
        A, B, C, D, rg_scale1 = HOTRG_first_ystep_streaming(A[:-1], B[:-1], C, D, chi, bound_T)
        if A.shape[0] == C.shape[0]:
            C_last_row, D_last_row, rg_scale2 = y_last_row_stream(C[-1], D[-1], A_last_row, B_last_row, chi, bound_T)
            C = C.at[-1].set(C_last_row)
            D = D.at[-1].set(D_last_row)
        else:
            C_last_row, D_last_row, rg_scale2 = y_last_row_stream(A[-1], B[-1], A_last_row, B_last_row, chi, bound_T)
            A = A.at[-1].set(C_last_row)
            B = B.at[-1].set(D_last_row)

    else:
        #print("first y, y % 2 == 1 and x % 2 == 1 ")

        A_last_row = A[-1]; B_last_row = B[-1]
        A, B, C, D, rg_scale1 = HOTRG_first_ystep_streaming_oddx(A[:-1], B[:-1], C, D, chi, bound_T)
        if A.shape[0] == C.shape[0]:
            C_last_row, D_last_row, rg_scale2 = y_last_row_odd_stream(C[-1], D[-1], A_last_row, B_last_row, chi, bound_T)
            C = C.at[-1].set(C_last_row)
            D = D.at[-1].set(D_last_row)
        else:
            C_last_row, D_last_row, rg_scale2 = y_last_row_odd_stream(A[-1], B[-1], A_last_row, B_last_row, chi, bound_T)
            A = A.at[-1].set(C_last_row)
            B = B.at[-1].set(D_last_row)

    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD

    return A, B, C, D, jnp.sum(rg_scale1)+jnp.sum(rg_scale2) + jnp.sum(rg_scale3) + jnp.sum(rg_scale4) + log_norm

@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_first_xstep(A, B ,C, D, chi, bound_T):
    y = A.shape[0] + C.shape[0]
    x = A.shape[1] + B.shape[1]
    rg_scale3 = 0; rg_scale4 = 0
    #jax.debug.print("y:{}, x:{}",y, x)
    if y % 2 == 0 and x % 2 == 0:

        A, B, C, D, rg_scale1 = HOTRG_first_xstep_streaming(A, B, C, D, chi, bound_T)
        rg_scale2 = 0; rg_scale3 = 0; rg_scale4 = 0

    elif y % 2 == 0 and x % 2 == 1:
        #print("first x, y % 2 == 0 and x % 2 == 1")

        A_last_col = A[:, -1]; C_last_col = C[:, -1]
        A, B, C, D, rg_scale1 = HOTRG_first_xstep_streaming(A[:, :-1], B, C[:, :-1], D, chi, bound_T)
        if A.shape[1] == B.shape[1]:
            B_last_row, D_last_row, rg_scale2 = x_last_col_stream(B[:, -1], A_last_col, D[:, -1], C_last_col, chi, bound_T)
            B = B.at[:, -1].set(B_last_row)
            D = D.at[:, -1].set(D_last_row)
        else:
            B_last_row, D_last_row, rg_scale2 = x_last_col_stream(A[:, -1], A_last_col, C[:, -1], C_last_col, chi, bound_T)
            A = A.at[:, -1].set(B_last_row)
            C = C.at[:, -1].set(D_last_row)

    elif y % 2 == 1 and x % 2 == 0:

        #print("first x, y % 2 == 1 and x % 2 == 0 :")

        A, B, C, D, rg_scale1 = HOTRG_first_xstep_streaming_oddy(A, B, C, D, chi, bound_T)
        rg_scale2 = 0; rg_scale3 = 0; rg_scale4 = 0

    elif y % 2 == 1 and x % 2 == 1:

        #print("first x, y % 2 == 1 and x % 2 == 1 :")

        A_last_col = A[:, -1]; C_last_col = C[:, -1]
        A, B, C, D, rg_scale1 = HOTRG_first_xstep_streaming_oddy(A[:, :-1], B, C[:, :-1], D, chi, bound_T)
        if A.shape[1] == B.shape[1]:
            #print("equal")
            B_last_col, D_last_col, rg_scale2 = x_last_col_odd_stream(B[:, -1], A_last_col, D[:, -1], C_last_col, chi, bound_T)
            B = B.at[:, -1].set(B_last_col)
            D = D.at[:, -1].set(D_last_col)
        else:
            #print("not equal")
            B_last_col, D_last_col, rg_scale2 = x_last_col_odd_stream(A[:, -1], A_last_col, C[:, -1], C_last_col, chi, bound_T)
            A = A.at[:, -1].set(B_last_col)
            C = C.at[:, -1].set(D_last_col)

    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD
    return A, B, C, D, jnp.sum(rg_scale1)+jnp.sum(rg_scale2)+jnp.sum(rg_scale3) +jnp.sum(rg_scale4) + log_norm



@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_ystep(A, B, C, D, chi, gilt = False, n_gilt = 1, gilt_eps = 1e-3):
    y = A.shape[0] + C.shape[0]
    x = A.shape[1] + D.shape[1]
    '''
    if gilt:
        A, B, C, D = batch_ygilt_top(A, B, C, D, chi, n_gilt, gilt_eps)
        A, B, C, D = batch_ygilt_bot(A, B, C, D, chi, n_gilt, gilt_eps)
    #print("batch:", A.shape, B.shape, C.shape, D.shape)
    '''
    if y % 2 == 0 and x % 2 == 0:
        #print( " ystep, y % 2 == 0 and x % 2 == 0 ")
        A, B, C, D, rg_scale1 = HOTRG_ystep_streaming(A, B, C, D, chi)
        rg_scale2 = 0

    elif y % 2 == 0 and x % 2 == 1:
        #print( " ystep, y % 2 == 0 and x % 2 != 1 ")

        A, B, C, D, rg_scale1 = HOTRG_ystep_streaming_oddx(A, B, C, D, chi)
        rg_scale2 = 0

    elif y %2 == 1 and x % 2 == 0:
        #print( " ystep, y %2 == 1 and x % 2 == 0 ")
        A_last_row = A[-1] ; B_last_row = B[-1]
        A, B, C, D, rg_scale1 = HOTRG_ystep_streaming(A[:-1], B[:-1], C, D, chi)
        if A.shape[0] == C.shape[0]:
            C_last_row, D_last_row, rg_scale2 = y_row_stream(C[-1], D[-1], A_last_row, B_last_row, chi)
            C = C.at[-1].set(C_last_row)
            D = D.at[-1].set(D_last_row)
        else:
            C_last_row, D_last_row, rg_scale2 = y_row_stream(A[-1], B[-1], A_last_row, B_last_row, chi)
            A = A.at[-1].set(C_last_row)
            B = B.at[-1].set(D_last_row)
    else:
        #print( " ystep, y %2 == 1 and x % 2 == 1 ")
        A_last_row = A[-1] ; B_last_row = B[-1]
        A, B, C, D, rg_scale1 = HOTRG_ystep_streaming_oddx(A[:-1], B[:-1], C, D, chi)
        if A.shape[0] == C.shape[0]:
            C_last_row, D_last_row, rg_scale2 = y_row_stream_oddx(C[-1], D[-1], A_last_row, B_last_row, chi)
            C = C.at[-1].set(C_last_row)
            D = D.at[-1].set(D_last_row)
        else:
            C_last_row, D_last_row, rg_scale2 = y_row_stream_oddx(A[-1], B[-1], A_last_row, B_last_row, chi)
            A = A.at[-1].set(C_last_row)
            B = B.at[-1].set(D_last_row)

    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD

    return A, B, C, D, jnp.sum(rg_scale1) + jnp.sum(rg_scale2) + log_norm


@partial(jax.jit, static_argnums=(4,), donate_argnums=(0,1,2,3))
def HOTRG_xstep(A, B, C, D, chi, gilt = False, n_gilt = 1, gilt_eps = 1e-3):

    y = A.shape[0] + C.shape[0]
    x = A.shape[1] + B.shape[1]
    '''
    if gilt:
        A, B, C, D = batch_xgilt_left(A, B, C, D, chi, n_gilt, gilt_eps)
        A, B, C, D = batch_xgilt_right(A, B, C, D, chi, n_gilt, gilt_eps)
    '''
    if y % 2 == 0 and x % 2 == 0 :
        #print("xstep, y % 2 == 0 and x % 2 == 0 ")
        A, B, C, D, rg_scale1 = HOTRG_xstep_streaming(A, B, C, D, chi)
        rg_scale2 = 0

    elif y % 2 == 0 and x % 2 == 1:
        #print("xstep, y % 2 == 0 and x % 2 == 1 ")


        A_last_col = A[:, -1]; C_last_col = C[:, -1]
        A, B, C, D, rg_scale1 = HOTRG_xstep_streaming(A[:, :-1], B, C[:, :-1], D, chi)
        if A.shape[1] == B.shape[1]:
            B_last_row, D_last_row, rg_scale2 = x_col_stream(B[:, -1], A_last_col, D[:, -1], C_last_col, chi)
            B = B.at[:, -1].set(B_last_row)
            D = D.at[:, -1].set(D_last_row)
        else:
            B_last_row, D_last_row, rg_scale2 = x_col_stream(A[:, -1], A_last_col, C[:, -1], C_last_col, chi)
            A = A.at[:, -1].set(B_last_row)
            C = C.at[:, -1].set(D_last_row)

    elif y % 2 == 1 and x % 2 == 0:
        #print("xstep, y % 2 == 1 and x % 2 == 0 ")

        A, B, C, D, rg_scale1 = HOTRG_xstep_streaming_oddy(A, B, C, D, chi)
        rg_scale2 = 0

    elif y % 2 == 1 and x % 2 == 1:
        #print("xstep, y % 2 == 1 and x % 2 == 1 ")

        A_last_col = A[:, -1] ; C_last_col = C[:, -1]
        A, B, C, D, rg_scale1 = HOTRG_xstep_streaming_oddy(A[:, :-1], B, C[:, :-1], D, chi)

        if A.shape[1] == B.shape[1]:
            B_last_row, D_last_row, rg_scale2 = x_col_stream_oddy(B[:, -1], A_last_col, D[:, -1], C_last_col, chi)
            B = B.at[:, -1].set(B_last_row)
            D = D.at[:, -1].set(D_last_row)
        else:
            B_last_row, D_last_row, rg_scale2 = x_col_stream_oddy(A[:, -1], A_last_col, C[:, -1], C_last_col, chi)
            A = A.at[:, -1].set(B_last_row)
            C = C.at[:, -1].set(D_last_row)

    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD
    return A, B, C, D, jnp.sum(rg_scale1) + jnp.sum(rg_scale2) + log_norm


batch_first_HOTRGx = vmap(HOTRG_first_xstep, (0, 0, 0, 0, None, None))
batch_first_HOTRGy = vmap(HOTRG_first_ystep, (0, 0, 0, 0, None, None))
batch_HOTRGx = vmap(HOTRG_xstep, (0, 0, 0, 0, None))
batch_HOTRGy = vmap(HOTRG_ystep, (0, 0, 0, 0, None))


