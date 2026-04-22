
from util import *
from functools import partial
# ---------------------------------------------------------------------------
# Build the optimal **left/right** projector for a y‑plaquette
# (only einsum, no ncon)
# ---------------------------------------------------------------------------

svd_eps = 1e-30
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
    dAC, UAC = jnp.linalg.eigh(AC_double.reshape(lenA1*lenC1, -1))
    dBD, UBD = jnp.linalg.eigh(BD_double.reshape(lenB1*lenD1, -1))

    RAC = jnp.diag(jnp.sqrt(jnp.clip(dAC, 0))) @ UAC.T
    RBD = UBD @ jnp.diag(jnp.sqrt(jnp.clip(dBD, 0)))
    R = RAC @ RBD
    # R is of shape (b ** 2, chi)
    U, S, Vh = jnp.linalg.svd(R)
    #jax.debug.print("S2:{}", S)

    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))
    sqrtS_inv = jnp.diag(1/jnp.sqrt(S+svd_eps))
    P1 = (RBD @ (Vh.T @ sqrtS_inv)).reshape(lenA1, lenC1, chi) # shape (b, b, chi)
    P2 = ((sqrtS_inv @ U.T ) @ RAC).reshape(chi, lenB1, lenD1) # shape (chi, b, b)

    new_A = jnp.einsum("abcd,edfg,cfh->abhge", A, C, P1)
    new_B = jnp.einsum("hae,abcd,edfg->hbcfg", P2, B, D)
    #jax.debug.print("S0:{}", S[0])
    return new_A/S[0], new_B/S[0], jnp.log(S[0])*2

def yProjectorABCD2(new_B, new_A, chi):
    lenB1 = new_B.shape[2] ; lenB2 = new_B.shape[3]
    lenA1 = new_A.shape[0] ; lenA2 = new_A.shape[-1]
    new_B_double = jnp.einsum("hbcfg,hbCFg->cfCF", new_B, new_B)
    new_A_double = jnp.einsum("abhge,AbhgE->aeAE", new_A, new_A)
    dB, RB = jnp.linalg.eigh(new_B_double.reshape(lenB1*lenB2, -1))
    dA, RA = jnp.linalg.eigh(new_A_double.reshape(lenA1*lenA2, -1))
    RB = jnp.diag(jnp.sqrt(jnp.clip(dB, 0))) @ RB.T
    RA = RA @ jnp.diag(jnp.sqrt(jnp.clip(dA, 0)))
    R = RB @ RA
    U, S, Vh = jnp.linalg.svd(R)

    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))
    sqrtS_inv = jnp.diag(1/jnp.sqrt(S+svd_eps))
    P1 = (RA @ (Vh.T @ sqrtS_inv)).reshape(lenA1, lenA2, chi) # shape (b, b, chi)
    P2 = ((sqrtS_inv @ U.T ) @ RB).reshape(chi, lenB1, lenB2) # shape (chi, b, b)
    RG_B = jnp.einsum("hbcfg,cfi->hbig", new_B, P1)
    RG_A = jnp.einsum("iae,abhge->ibhg", P2, new_A)
    #jax.debug.print("S0:{}, B_max:{}, A_max:{}, B_min:{}, A_min:{}", S[0],  RG_B.max(), RG_A.max(), RG_B.min(), RG_A.min())
    return RG_B/S[0], RG_A/S[0], jnp.log(S[0])*2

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
    print(AB_double.shape, CD_double.shape)
    # dAC, RAC =  randomized_eig(AC_double.reshape(lenA1*lenC1, -1), chi)
    # dBD, RBD =  randomized_eig(BD_double.reshape(lenB1*lenD1, -1), chi)
    dAB, RAB = jnp.linalg.eigh(AB_double.reshape(lenA1 * lenB1, -1))
    dCD, RCD = jnp.linalg.eigh(CD_double.reshape(lenC1 * lenD1, -1))
    RAB = jnp.diag(jnp.sqrt(jnp.clip(dAB, 0))) @ RAB.T
    RCD = RCD @ jnp.diag(jnp.sqrt(jnp.clip(dCD, 0)))
    R = RAB @ RCD
    # R is of shape (b ** 2, chi)
    U, S, Vh = jnp.linalg.svd(R)

    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))
    sqrtS_inv = jnp.diag(1/ jnp.sqrt(S+svd_eps))
    P1 = (RCD @ (Vh.T @ sqrtS_inv)).reshape(lenA1, lenB1, chi) # shape (b, b, chi)
    P2 = ((sqrtS_inv @ U.T ) @ RAB).reshape(chi, lenC1, lenD1) # shape (chi, b, b)

    new_A = jnp.einsum("abcd,cefg,dgh->abefh", A, B, P1)
    new_C = jnp.einsum("hbe,abcd,cefg->ahfgd", P2, C, D)
    #ABCD = jnp.einsum("abcd, cefg, hdij, igkl->abefkljh", A, B, C, D)
    #jax.debug.print("diff:{}", jnp.linalg.norm(jnp.einsum("abefh,AhFGD->abefFGDA", new_A, new_C) - ABCD))
    #jax.debug.print("S0:{}", S[0])
    return new_A/S[0], new_C/S[0], jnp.log(S[0])*2

def xProjectorABCD2(new_C, new_A, chi):
    lenC1 = new_C.shape[3] ; lenC2 = new_C.shape[4]
    lenA1 = new_A.shape[1] ; lenA2 = new_A.shape[2]

    new_C_double = jnp.einsum("ahfgd,ahfGD->dgDG", new_C, new_C)
    new_A_double = jnp.einsum("abefh,aBEfh->beBE", new_A, new_A)
    dC, RC = jnp.linalg.eigh(new_C_double.reshape(lenC1 * lenC2, -1))
    dA, RA = jnp.linalg.eigh(new_A_double.reshape(lenA1 * lenA2, -1))
    RC = jnp.diag(jnp.sqrt(jnp.clip(dC, 0))) @ RC.T
    RA = RA @ jnp.diag(jnp.sqrt(jnp.clip(dA, 0)))

    R = RC @ RA                                      # overlap matrix
    U, S, Vh = jnp.linalg.svd(R)

    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U, S, Vh = U[:, :chi], S[:chi], Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))
    sqrtS_inv = jnp.diag(1.0 / jnp.sqrt(S+svd_eps))

    # P₁ : (g, d) → χ         (labelled g d i)
    P1 = (RA @ (Vh.T @ sqrtS_inv)).reshape(lenC2, lenC1, chi)
    # P₂ : χ → (b, e)         (labelled i b e)
    P2 = ((sqrtS_inv @ U.T) @ RC).reshape(chi, lenA1, lenA2)

    RG_C = jnp.einsum("ahfgd,dgi->ahfi",  new_C, P1)
    RG_A = jnp.einsum("ibe,abefh->aifh",  P2,   new_A)
    #RG_CA = jnp.einsum("ahfi,AiFH->ahfFHA", RG_C, RG_A)
    #new_CA = jnp.einsum("ahfgd,AdgFH->ahfFHA", new_C, new_A)
    #jax.debug.print("diff:{}", jnp.linalg.norm(new_CA - RG_CA))
    #jax.debug.print("S0:{}, C_max:{}, A_max:{}, C_min:{}, A_min:{}", S[0],  RG_C.max(), RG_A.max(), RG_C.min(), RG_A.min())
    return RG_C/S[0], RG_A/S[0], jnp.log(S[0])*2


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

@partial(jax.jit, static_argnums=(4,))
def HOTRG_first_ystep(A, B, C, D, chi, bound_T):
    y = A.shape[0] + C.shape[0]
    x = A.shape[1] + D.shape[1]
    rg_scale3 = 0 ; rg_scale4 = 0
    if y % 2 == 0 and x % 2 == 0:
        new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A, B, C, D, chi)
        RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr[:, :-1], new_A_arr[:, 1:], chi)
        RG_B_end_ = jnp.einsum("Zhbcfg, c, f -> Zhbg", new_B_arr[:, -1], bound_T, bound_T)
        RG_A_ini_ = jnp.einsum("Zabhge, e, a -> Zbhg", new_A_arr[:, 0], bound_T, bound_T)
        RG_A_ini = jnp.tile(RG_A_ini_[:, None, :, :, :],  (1, chi, 1, 1, 1))/chi          # desired (Z, A, b, h, g)
        RG_B_end = jnp.tile(RG_B_end_[:, :, :, None, :], (1, 1, 1, chi, 1))/chi
        RG_A = jnp.concatenate((RG_A_ini[:, None], RG_A), axis = 1)
        RG_B = jnp.concatenate((RG_B, RG_B_end[:, None]), axis = 1)
    elif y % 2 == 0 and x % 2 == 1:
        new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A[:, :-1], B, C[:, :-1], D, chi)
        A_end =  jnp.einsum("Zabcd, c -> Zabd", A[:, -1], bound_T)
        C_end = jnp.tile(jnp.einsum("Zabcd, c -> Zabd", C[:, -1], bound_T)[:, :, :, None], (1, 1, 1, chi, 1))/chi
        RG_A_end = jnp.einsum('iabc, idcef->iabefd', A_end, C_end)
        RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr, jnp.concatenate((new_A_arr[:, 1:], RG_A_end[:, None]), axis = 1), chi)
        RG_A_ini_ = jnp.einsum("Zabhge, e, a -> Zbhg", new_A_arr[:, 0], bound_T, bound_T)
        RG_A_ini = jnp.tile(RG_A_ini_[:, None, :, :, :], (1, chi, 1, 1, 1)) / chi
        RG_A = jnp.concatenate((RG_A_ini[:, None], RG_A), axis=1)

    elif y % 2 == 1 and x % 2 == 0:
        #print(A.shape, B.shape, C.shape, D.shape)
        new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A[:-1], B[:-1], C, D, chi)
        RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr[:, :-1], new_A_arr[:, 1:], chi)
        RG_B_end_ = jnp.einsum("Zhbcfg, c, f -> Zhbg", new_B_arr[:, -1], bound_T, bound_T)
        RG_A_ini_ = jnp.einsum("Zabhge, e, a -> Zbhg", new_A_arr[:, 0], bound_T, bound_T)
        RG_A_ini = jnp.tile(RG_A_ini_[:, None, :, :, :], (1, chi, 1, 1, 1)) / chi  # desired (Z, A, b, h, g)
        RG_B_end = jnp.tile(RG_B_end_[:, :, :, None, :], (1, 1, 1, chi, 1)) / chi
        last_row_A = jnp.concatenate((RG_A_ini[-1, None], RG_A[-1]), axis = 0)
        last_row_B = jnp.concatenate((RG_B[-1], RG_B_end[-1, None]), axis = 0)

        last_A_arr, last_B_arr, rg_scale3 = partial_batch_yprojector(last_row_A, last_row_B, A[-1], B[-1], chi)
        last_RG_B, last_RG_A, rg_scale4 = partial_batch_yprojector2(last_B_arr[:-1], last_A_arr[1:], chi)
        last_B_end = jnp.einsum("hbcfg, f->hbcg", last_B_arr[-1], bound_T)
        last_A_ini = jnp.einsum("abhge, e->abhg", last_A_arr[0], bound_T)

        RG_A_ini = jnp.concatenate((RG_A_ini[:-1], last_A_ini[None]), axis = 0)
        RG_B_end = jnp.concatenate((RG_B_end[:-1], last_B_end[None]), axis = 0)

        RG_A = jnp.concatenate((RG_A[:-1], last_RG_A[None]), axis = 0)
        RG_B = jnp.concatenate((RG_B[:-1], last_RG_B[None]), axis = 0)

        RG_A = jnp.concatenate((RG_A_ini[:, None], RG_A), axis=1)
        RG_B = jnp.concatenate((RG_B, RG_B_end[:, None]), axis=1)

    else:
        new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A[:-1, :-1], B[:-1], C[:, :-1], D, chi)
        A_end =  jnp.einsum("Zabcd, c -> Zabd", A[:-1, -1], bound_T)
        C_end = jnp.tile(jnp.einsum("Zabcd, c -> Zabd", C[:, -1], bound_T)[:, :, :, None], (1, 1, 1, chi, 1))/chi
        RG_A_end = jnp.einsum('iabc, idcef->iabefd', A_end, C_end)
        RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr, jnp.concatenate((new_A_arr[:, 1:], RG_A_end[:, None]), axis = 1), chi)
        RG_A_ini_ = jnp.einsum("Zabhge, e, a -> Zbhg", new_A_arr[:, 0], bound_T, bound_T)
        RG_A_ini = jnp.tile(RG_A_ini_[:, None, :, :, :], (1, chi, 1, 1, 1)) / chi

        end_A_arr, end_B_arr, rg_scale3 = partial_batch_yprojector(jnp.concatenate((RG_A_ini[-1, None], RG_A[-1, :-1]), axis=0), RG_B[-1], A[-1, :-1], B[-1], chi)
        A_last_row_start = jnp.einsum("abcde, e->abcd", end_A_arr[0], bound_T)
        A_last_row_end = jnp.einsum("abcd, edfg, f->abcge", RG_A[-1, -1], A[-1, -1], bound_T)

        RG_last_row_B, RG_last_row_A, rg_scale4 = partial_batch_yprojector2(end_B_arr,
        jnp.concatenate((end_A_arr[1:], A_last_row_end[None]), axis = 0), chi)
        RG_A_ini = jnp.concatenate((RG_A_ini[:-1], A_last_row_start[None]), axis = 0)
        RG_A = jnp.concatenate((RG_A[:-1], RG_last_row_A[None]), axis = 0)
        RG_A = jnp.concatenate((RG_A_ini[:, None], RG_A), axis = 1)
        RG_B = jnp.concatenate((RG_B[:-1, :], RG_last_row_B[None]), axis=0)

    A = RG_A[::2] ; B = RG_B[::2] ; C = RG_A[1::2] ; D = RG_B[1::2]
    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD
    return A, B, C, D, jnp.sum(rg_scale1)+jnp.sum(rg_scale2) + jnp.sum(rg_scale3) + jnp.sum(rg_scale4) + log_norm

@partial(jax.jit, static_argnums=(4,))
def HOTRG_first_xstep(A, B ,C, D, chi, bound_T):
    y = A.shape[0] + C.shape[0]
    x = A.shape[1] + B.shape[1]
    rg_scale3 = 0; rg_scale4 = 0
    #jax.debug.print("y:{}, x:{}",y, x)
    if y % 2 == 0 and x % 2 == 0:
        new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A, B, C, D, chi)
        RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr[:-1], new_A_arr[1:], chi)
        RG_C_end_ = jnp.einsum("Aahfgd,d,g-> Aahf", new_C_arr[-1], bound_T, bound_T)
        RG_A_ini_ = jnp.einsum("Aabefh,b,e-> Aafh", new_A_arr[0], bound_T, bound_T)
        RG_A_ini = jnp.tile(RG_A_ini_[:, :, None, :, :], (1, 1, chi, 1, 1))/chi
        RG_C_end = jnp.tile(RG_C_end_[..., None], (1, 1, 1, 1, chi))/chi
        RG_A = jnp.concatenate((RG_A_ini[None], RG_A), axis = 0)
        RG_C = jnp.concatenate((RG_C, RG_C_end[None]), axis = 0)

    elif y % 2 == 0 and x % 2 == 1:
        new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A[:, :-1], B, C[:, :-1], D, chi)
        RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr[:-1], new_A_arr[1:], chi)

        # vertical boundaries for the body
        RG_C_end_ = jnp.einsum("Aahfgd, d, g -> Aahf", new_C_arr[-1], bound_T, bound_T)
        RG_A_ini_ = jnp.einsum("Aabefh, b, e -> Aafh", new_A_arr[0],  bound_T, bound_T)
        RG_A_ini = jnp.tile(RG_A_ini_[:, :, None, :, :], (1, 1, chi, 1, 1)) / chi
        RG_C_end = jnp.tile(RG_C_end_[..., None],        (1, 1, 1, 1, chi)) / chi

        last_A_col = jnp.concatenate((RG_A_ini[-1, None], RG_A[:, -1]), axis = 0)
        last_C_col = jnp.concatenate((RG_C[:, -1], RG_C_end[-1, None]), axis = 0)

        last_A_arr, last_C_arr, rg_scale3 = partial_batch_xprojector(last_A_col, A[:, -1], last_C_col, C[:, -1], chi)
        last_RG_C, last_RG_A, rg_scale4 = partial_batch_xprojector2(last_C_arr[:-1], last_A_arr[1:], chi)
        last_C_end = jnp.einsum("ahfgd, g -> ahfd", last_C_arr[-1], bound_T)
        last_A_ini = jnp.einsum("abefh, e -> abfh", last_A_arr[0], bound_T)

        RG_A_ini = jnp.concatenate((RG_A_ini[:-1], last_A_ini[None]), axis=0)
        RG_C_end = jnp.concatenate((RG_C_end[:-1], last_C_end[None]), axis=0)

        RG_A = jnp.concatenate((RG_A[:, :-1], last_RG_A[:, None]), axis=1)
        RG_C = jnp.concatenate((RG_C[:-1], last_RG_C[:, None]), axis=1)

        RG_A = jnp.concatenate((RG_A_ini[None], RG_A), axis=0)
        RG_C = jnp.concatenate((RG_C, RG_C_end[None]), axis=0)


    elif y % 2 == 1 and x % 2 == 0:
        new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A[:-1], B[:-1], C, D, chi)

        # synthesize the missing last-row "pair" for A-side and feed to projector2
        # (same construction you used in the non-first xstep)
        A_end = jnp.einsum("Zabcd, d->Zabc", A[-1], bound_T)
        B_end = jnp.tile(jnp.einsum("Zabcd, d->Zabc", B[-1], bound_T)[..., None], (1, 1, 1, 1, chi))/chi
        RG_A_end = jnp.einsum("iabc, icdef -> iabdef", A_end, B_end)  # (x, χ, χ, χ, χ)
        RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr, jnp.concatenate((new_A_arr[1:], RG_A_end[None]), axis=0), chi)

        # top boundary for A (project with bound_T), as in even-even
        RG_A_ini_ = jnp.einsum("Aabefh, b, e -> Aafh", new_A_arr[0], bound_T, bound_T)
        RG_A_ini = jnp.tile(RG_A_ini_[:, :, None, :, :], (1, 1, chi, 1, 1)) / chi
        RG_A = jnp.concatenate((RG_A_ini[None], RG_A), axis=0)
    else:

        new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A[:-1, :-1], B[:-1], C[:, :-1], D, chi)
        A_end = jnp.einsum("Zabcd, d->Zabc", A[-1, :-1], bound_T)
        B_end = jnp.tile(jnp.einsum("Zabcd, d->Zabc", B[-1], bound_T)[..., None], (1, 1, 1, 1, chi)) / chi
        RG_A_end = jnp.einsum("Zabc, Zcdef -> Zabdef", A_end, B_end)  # (x, χ, χ, χ, χ)        RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr, jnp.concatenate((new_A_arr[1:], RG_A_end[None]), axis = 0), chi)
        RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr, jnp.concatenate((new_A_arr[1:], RG_A_end[None]), axis=0), chi)

        RG_A_ini_ = jnp.einsum("Aabefh, b, e -> Aafh", new_A_arr[0], bound_T, bound_T)
        RG_A_ini = jnp.tile(RG_A_ini_[:, :, None, :, :], (1, 1, chi, 1, 1)) / chi

        end_A_arr, end_C_arr, rg_scale3 = partial_batch_xprojector(jnp.concatenate((RG_A_ini[-1, None], RG_A[:-1, -1]), axis = 0), A[:-1, -1], RG_C[:, -1], C[:, -1], chi)
        A_last_col_start = jnp.einsum("abcde, c->abde", end_A_arr[0], bound_T)
        A_last_col_end = jnp.einsum("abcd, cefg, g->abefd", RG_A[-1, -1], A[-1, -1], bound_T)

        RG_last_col_C, RG_last_col_A, rg_scale4 = partial_batch_xprojector2(end_C_arr,
        jnp.concatenate((end_A_arr[1:], A_last_col_end[None]), axis = 0), chi)
        RG_last_col_A = jnp.concatenate((A_last_col_start[None], RG_last_col_A), axis=0)

        RG_A_ini = jnp.concatenate((RG_A_ini[:-1], A_last_col_start[None]), axis=0)
        RG_A = jnp.concatenate((jnp.concatenate((RG_A_ini[None, :-1], RG_A[:, :-1]), axis = 0), RG_last_col_A[:, None]), axis = 1)
        RG_C = jnp.concatenate((RG_C[:, :-1], RG_last_col_C[:, None]), axis = 1)


    A = RG_A[:, ::2] ; B = RG_A[:, 1::2] ; C = RG_C[:, ::2] ; D = RG_C[:, 1::2]
    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD
    return A, B, C, D, jnp.sum(rg_scale1)+jnp.sum(rg_scale2)+jnp.sum(rg_scale3) +jnp.sum(rg_scale4) + log_norm



@partial(jax.jit, static_argnums=(4,))
def HOTRG_ystep(A, B, C, D, chi, gilt = False, n_gilt = 1, gilt_eps = 1e-3):
    y = A.shape[0] + C.shape[0]
    x = A.shape[1] + D.shape[1]
    if gilt:
        A, B, C, D = batch_ygilt_top(A, B, C, D, chi, n_gilt, gilt_eps)
        A, B, C, D = batch_ygilt_bot(A, B, C, D, chi, n_gilt, gilt_eps)
    #print("batch:", A.shape, B.shape, C.shape, D.shape)
    if y % 2 == 0 and x % 2 == 0:
        new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A, B, C, D, chi)
        RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr[:, :-1], new_A_arr[:, 1:], chi)
        RG_B_end = jnp.sum(new_B_arr[:, -1], axis=-2)
        RG_A_ini = jnp.sum(new_A_arr[:, 0], axis=-1)
        RG_A = jnp.concatenate((RG_A_ini[:, None], RG_A), axis=1)
        RG_B = jnp.concatenate((RG_B, RG_B_end[:, None]), axis=1)

    elif y % 2 == 0 and x % 2 == 1:
        new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A[:, :-1], B, C[:, :-1], D, chi)
        A_end = jnp.sum(A[:, -1], axis = -2); C_end = C[:, -1]
        RG_A_end = jnp.einsum('iabc, idcef->iabefd', A_end, C_end)
        RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr, jnp.concatenate((new_A_arr[:, 1:], RG_A_end[:, None]), axis = 1), chi)
        RG_A_ini = jnp.sum(new_A_arr[:, 0], axis=-1)
        RG_A = jnp.concatenate((RG_A_ini[:, None], RG_A), axis=1)

    elif y %2 == 1 and x % 2 == 0:
        new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A[:-1], B[:-1], C, D, chi)
        RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr[:, :-1], new_A_arr[:, 1:], chi)
        RG_B_end = jnp.sum(new_B_arr[:, -1], axis=-2)
        RG_A_ini = jnp.sum(new_A_arr[:, 0], axis=-1)
        RG_A = jnp.concatenate((jnp.concatenate((RG_A_ini[:, None], RG_A), axis=1), A[None, -1]), axis = 0)
        RG_B = jnp.concatenate((jnp.concatenate((RG_B, RG_B_end[:, None]), axis=1), B[None, -1]), axis = 0)

    else:
        new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A[:-1, :-1], B[:-1], C[:, :-1], D, chi)
        A_end = jnp.sum(A[:-1, -1], axis = -2); C_end = C[:, -1]
        RG_A_end = jnp.einsum('iabc, idcef->iabefd', A_end, C_end)
        RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr, jnp.concatenate((new_A_arr[:, 1:], RG_A_end[:, None]), axis = 1), chi)
        RG_A_ini = jnp.sum(new_A_arr[:, 0], axis=-1)
        RG_A = jnp.concatenate((jnp.concatenate((RG_A_ini[:, None], RG_A), axis=1), A[None, -1]), axis=0)
        RG_B = jnp.concatenate((RG_B, B[None, -1]), axis=0)

    A = RG_A[::2];
    B = RG_B[::2];
    C = RG_A[1::2];
    D = RG_B[1::2]
    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD

    return A, B, C, D, jnp.sum(rg_scale1) + jnp.sum(rg_scale2) + log_norm


@partial(jax.jit, static_argnums=(4,))
def HOTRG_xstep(A, B, C, D, chi, gilt = False, n_gilt = 1, gilt_eps = 1e-3):

    y = A.shape[0] + C.shape[0]
    x = A.shape[1] + B.shape[1]
    if gilt:
        A, B, C, D = batch_xgilt_left(A, B, C, D, chi, n_gilt, gilt_eps)
        A, B, C, D = batch_xgilt_right(A, B, C, D, chi, n_gilt, gilt_eps)
    if y % 2 == 0 and x % 2 == 0 :
        new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A, B, C, D, chi)
        RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr[:-1], new_A_arr[1:], chi)
        RG_C_end = jnp.sum(new_C_arr[-1], axis=-2)
        RG_A_ini = jnp.sum(new_A_arr[0], axis=3)
        RG_A = jnp.concatenate((RG_A_ini[None], RG_A), axis=0)
        RG_C = jnp.concatenate((RG_C, RG_C_end[None]), axis=0)

    elif y % 2 == 0 and x % 2 == 1:
        new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A[:, :-1], B, C[:, :-1], D, chi)
        RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr[:-1], new_A_arr[1:], chi)
        RG_C_end = jnp.sum(new_C_arr[-1], axis = -2)
        RG_A_ini = jnp.sum(new_A_arr[0], axis = 3)
        RG_A = jnp.concatenate((jnp.concatenate((RG_A_ini[None], RG_A), axis=0), A[:, -1, None]), axis = 1)
        RG_C = jnp.concatenate((jnp.concatenate((RG_C, RG_C_end[None]), axis=0), C[:, -1, None]), axis = 1)

    elif y % 2 == 1 and x % 2 == 0:
        new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A[:-1], B[:-1], C, D, chi)
        A_end = jnp.sum(A[-1], axis = -1); B_end = B[-1]
        RG_A_end = jnp.einsum('iabc, icdef->iabdef', A_end, B_end)
        RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr, jnp.concatenate((new_A_arr[1:], RG_A_end[None]), axis = 0), chi)
        RG_A_ini = jnp.sum(new_A_arr[0], axis = 2)
        RG_A = jnp.concatenate((RG_A_ini[None], RG_A), axis = 0)

    elif y % 2 == 1 and x % 2 == 1:
        new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A[:-1, :-1], B[:-1], C[:, :-1], D, chi)
        A_end = jnp.sum(A[-1, :-1], axis=-1); B_end = B[-1]
        RG_A_end = jnp.einsum('iabc, icdef->iabdef', A_end, B_end)
        RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr, jnp.concatenate((new_A_arr[1:], RG_A_end[None]), axis = 0), chi)
        RG_A_ini = jnp.sum(new_A_arr[0], axis = 2)
        RG_A = jnp.concatenate((jnp.concatenate((RG_A_ini[None], RG_A), axis = 0), A[:, -1, None]), axis = 1)
        RG_C = jnp.concatenate((RG_C, C[:, -1, None]), axis = 1)

    A = RG_A[:,::2];
    B = RG_A[:,1::2];
    C = RG_C[:,::2];
    D = RG_C[:,1::2]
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

'''
Old functions, only works for r = 2^N

@partial(jax.jit, static_argnums=(4,))
def HOTRG_first_ystep(A, B, C, D, chi, bound_T, inv_bound_T):
    y = A.shape[0] + C.shape[0]
    x = A.shape[1] + D.shape[1]
    new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A, B, C, D, chi)

    RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr[:, :-1], new_A_arr[:, 1:], chi)
    RG_B_end_ = jnp.einsum("Zhbcfg, c, f -> Zhbg", new_B_arr[:, -1], bound_T, bound_T)
    RG_A_ini_ = jnp.einsum("Zabhge, eE, aA -> ZAbhgE", new_A_arr[:, 0], inv_bound_T, inv_bound_T)[:, 0, :, :, :, 0]
    RG_A_ini = jnp.tile(RG_A_ini_[:, None, :, :, :],  (1, chi, 1, 1, 1))/chi          # desired (Z, A, b, h, g)
    RG_B_end = jnp.tile(RG_B_end_[:, :, :, None, :], (1, 1, 1, chi, 1))/chi
    RG_A = jnp.concatenate((RG_A_ini[:, None], RG_A), axis = 1)
    RG_B = jnp.concatenate((RG_B, RG_B_end[:, None]), axis = 1)
    A = RG_A[::2] ; B = RG_B[::2] ; C = RG_A[1::2] ; D = RG_B[1::2]
    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD
    return A, B, C, D, jnp.sum(rg_scale1)+jnp.sum(rg_scale2) + log_norm

@partial(jax.jit, static_argnums=(4,))
def HOTRG_first_xstep(A, B ,C, D, chi, bound_T):

    new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A, B, C, D, chi)
    RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr[:-1], new_A_arr[1:], chi)
    RG_C_end_ = jnp.einsum("Aahfgd,d,g-> Aahf", new_C_arr[-1], bound_T, bound_T)
    RG_A_ini_ = jnp.einsum("Aabefh,b,e-> Aafh", new_A_arr[0], bound_T, bound_T)
    RG_A_ini = jnp.tile(RG_A_ini_[:, :, None, :, :], (1, 1, chi, 1, 1))/chi
    RG_C_end = jnp.tile(RG_C_end_[..., None], (1, 1, 1, 1, chi))/chi
    RG_A = jnp.concatenate((RG_A_ini[None], RG_A), axis = 0)
    RG_C = jnp.concatenate((RG_C, RG_C_end[None]), axis = 0)
    A = RG_A[:, ::2] ; B = RG_A[:, 1::2] ; C = RG_C[:, ::2] ; D = RG_C[:, 1::2]
    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD
    return A, B, C, D, jnp.sum(rg_scale1)+jnp.sum(rg_scale2) + log_norm


@partial(jax.jit, static_argnums=(4,))
def HOTRG_ystep(A, B, C, D, chi):

    new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A, B, C, D, chi)
    RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr[:, :-1], new_A_arr[:, 1:], chi)
    RG_B_end = jnp.sum(new_B_arr[:, -1], axis = -2)
    RG_A_ini = jnp.sum(new_A_arr[:, 0], axis = -1)
    RG_A = jnp.concatenate((RG_A_ini[:, None], RG_A), axis = 1)
    RG_B = jnp.concatenate((RG_B, RG_B_end[:, None]), axis = 1)
    A = RG_A[::2] ; B = RG_B[::2] ; C = RG_A[1::2] ; D = RG_B[1::2]
    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD

    return A, B, C, D, jnp.sum(rg_scale1)+jnp.sum(rg_scale2) + log_norm

@partial(jax.jit, static_argnums=(4,))
def HOTRG_xstep(A, B ,C, D, chi):

    new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A, B, C, D, chi)
    RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr[:-1], new_A_arr[1:], chi)

    RG_C_end = jnp.sum(new_C_arr[-1], axis = -2)
    RG_A_ini = jnp.sum(new_A_arr[0], axis = 3)
    RG_A = jnp.concatenate((RG_A_ini[None], RG_A), axis = 0)
    RG_C = jnp.concatenate((RG_C, RG_C_end[None]), axis = 0)
    A = RG_A[:, ::2] ; B = RG_A[:, 1::2] ; C = RG_C[:, ::2] ; D = RG_C[:, 1::2]
    A, logA = _normalize_grid(A)
    B, logB = _normalize_grid(B)
    C, logC = _normalize_grid(C)
    D, logD = _normalize_grid(D)
    log_norm = logA + logB + logC + logD
    return A, B, C, D, jnp.sum(rg_scale1)+jnp.sum(rg_scale2) + log_norm
'''


