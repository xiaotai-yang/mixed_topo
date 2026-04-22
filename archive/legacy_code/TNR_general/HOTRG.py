
from util import *
from functools import partial
# ---------------------------------------------------------------------------
# Build the optimal **left/right** projector for a y‑plaquette
# (only einsum, no ncon)
# ---------------------------------------------------------------------------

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

'''
def ygilt(A, B, C, D, chi, n_gilt = 2, eps = 1e-6):
    AA = jnp.einsum('abcd, abCD-> cCdD', A, A)
    BB = jnp.einsum('abcd, AbcD-> aAdD', B, B)
    CC = jnp.einsum('abcd, aBCd-> bBcC', C, C)
    DD = jnp.einsum('abcd, ABcd-> aAbB', D, D)

    top = jnp.einsum('aAbB, cCdD, bBeE, eEdD -> aAcC', AA, BB, CC, DD)
    bottom = jnp.einsum('aAbB, aAcC, bBdD, eEcC->dDeE', AA, BB, CC, DD)

    d_top, U_top = jnp.linalg.eigh(top.reshape(chi**2, chi**2)) ; d_top_ = d_top/ jnp.linalg.norm(d_top)
    d_bot, U_bot = jnp.linalg.eigh(bottom.reshape(chi**2, chi**2)) ; d_bot_ = d_bot/ jnp.linalg.norm(d_bot)
    U_top = U_top.reshape(chi, chi, chi**2) ; U_bot = U_bot.reshape(chi, chi, chi**2)
    t_top = jnp.einsum('aab -> b', U_top) ; t_bot = jnp.einsum('aab -> c', U_bot)
    t_top_prime = t_top / (1 + (eps/d_top_) ** 2) ; t_bot_prime = t_bot / (1 + (eps/d_bot_) ** 2)
    R_top_prime = jnp.einsum("abc, c->ab", U_top, t_top_prime)
    R_bot_prime = jnp.einsum("ab, ab->ab", U_bot, t_bot_prime)
    Ru_top_prime, Rs_top, Rv_top_prime = jnp.linalg.svd(R_top_prime)
    Ru_bot_prime, Rs_bot_prime, Rv_bot_prime = jnp.linalg.svd(R_bot_prime)

    for i in range(n_gilt - 1):

    A = jnp.einsum()
    B = jnp.einsum()
    C = jnp.einsum()
    D = jnp.einsum()
    return Ru_top_prime[:, :chi] *

def ygilt(A, B, C, D, chi, n_gilt = 2, eps = 1e-6):
'''
def yProjectorABCD(A, B, C, D, chi, do_print, gilt = True, n_gilt = 2):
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
    #jax.debug.print("min_dAC:{}, min_dBD:{}", jnp.min(dAC), jnp.min(dBD))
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
    sqrtS_inv = jnp.diag(1/jnp.sqrt(S+1e-100))
    P1 = (RBD @ (Vh.T @ sqrtS_inv)).reshape(lenA1, lenC1, chi) # shape (b, b, chi)
    P2 = ((sqrtS_inv @ U.T ) @ RAC).reshape(chi, lenB1, lenD1) # shape (chi, b, b)

    new_A = jnp.einsum("abcd,edfg,cfh->abhge", A, C, P1)
    new_B = jnp.einsum("hae,abcd,edfg->hbcfg", P2, B, D)
    #jax.debug.print("S0:{}", S[0])
    return new_A/S[0], new_B/S[0], jnp.log(S[0])*2

def yProjectorABCD2(new_B, new_A, chi, do_print):
    lenB1 = new_B.shape[2] ; lenB2 = new_B.shape[3]
    lenA1 = new_A.shape[0] ; lenA2 = new_A.shape[-1]
    new_B_double = jnp.einsum("hbcfg,hbCFg->cfCF", new_B, new_B)
    new_A_double = jnp.einsum("abhge,AbhgE->aeAE", new_A, new_A)
    dB, RB = jnp.linalg.eigh(new_B_double.reshape(lenB1*lenB2, -1))
    dA, RA = jnp.linalg.eigh(new_A_double.reshape(lenA1*lenA2, -1))
    #jax.debug.print("min_dB:{}, min_dA:{}", jnp.min(dB), jnp.min(dA))
    RB = jnp.diag(jnp.sqrt(jnp.clip(dB, 0))) @ RB.T
    RA = RA @ jnp.diag(jnp.sqrt(jnp.clip(dA, 0)))
    R = RB @ RA
    U, S, Vh = jnp.linalg.svd(R)

    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))
    sqrtS_inv = jnp.diag(1/jnp.sqrt(S+1e-100))
    P1 = (RA @ (Vh.T @ sqrtS_inv)).reshape(lenA1, lenA2, chi) # shape (b, b, chi)
    P2 = ((sqrtS_inv @ U.T ) @ RB).reshape(chi, lenB1, lenB2) # shape (chi, b, b)
    RG_B = jnp.einsum("hbcfg,cfi->hbig", new_B, P1)
    RG_A = jnp.einsum("iae,abhge->ibhg", P2, new_A)
    #jax.debug.print("S0:{}, B_max:{}, A_max:{}, B_min:{}, A_min:{}", S[0],  RG_B.max(), RG_A.max(), RG_B.min(), RG_A.min())
    return RG_B/S[0], RG_A/S[0], jnp.log(S[0])*2

def xProjectorABCD(A, B, C, D, chi, do_print):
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
    lenA1, lenB1, lenC1, lenD1 = A.shape[2], B.shape[0], C.shape[2], D.shape[0]
    AB_double = jnp.einsum("abcd,cefg,abCD,CefG->dgDG", A, B, A, B)
    CD_double = jnp.einsum("abcd,cefg,aBCd,CEfg->beBE", C, D, C, D)
    # dAC, RAC =  randomized_eig(AC_double.reshape(lenA1*lenC1, -1), chi)
    # dBD, RBD =  randomized_eig(BD_double.reshape(lenB1*lenD1, -1), chi)
    dAB, RAB = jnp.linalg.eigh(AB_double.reshape(lenA1*lenC1, -1))
    dCD, RCD = jnp.linalg.eigh(CD_double.reshape(lenA1*lenC1, -1))
    #jax.debug.print("min_dAB:{}, min_dCD:{}", jnp.min(dAB), jnp.min(dCD))
    RAB = jnp.diag(jnp.sqrt(jnp.clip(dAB, 0))) @ RAB.T
    RCD = RCD @ jnp.diag(jnp.sqrt(jnp.clip(dCD, 0)))
    R = RAB @ RCD
    # R is of shape (b ** 2, chi)
    U, S, Vh = jnp.linalg.svd(R)


    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))
    sqrtS_inv = jnp.diag(1/ jnp.sqrt(S+1e-100))
    P1 = (RCD @ (Vh.T @ sqrtS_inv)).reshape(lenA1, lenC1, chi) # shape (b, b, chi)
    P2 = ((sqrtS_inv @ U.T ) @ RAB).reshape(chi, lenB1, lenD1) # shape (chi, b, b)

    new_A = jnp.einsum("abcd,cefg,dgh->abefh", A, B, P1)
    new_C = jnp.einsum("hbe,abcd,cefg->ahfgd", P2, C, D)
    #ABCD = jnp.einsum("abcd, cefg, hdij, igkl->abefkljh", A, B, C, D)
    #jax.debug.print("diff:{}", jnp.linalg.norm(jnp.einsum("abefh,AhFGD->abefFGDA", new_A, new_C) - ABCD))
    #jax.debug.print("S0:{}", S[0])
    return new_A/S[0], new_C/S[0], jnp.log(S[0])*2

def xProjectorABCD2(new_C, new_A, chi, do_print):
    lenC1 = new_C.shape[3] ; lenC2 = new_C.shape[4]
    lenA1 = new_A.shape[1] ; lenA2 = new_A.shape[2]

    new_C_double = jnp.einsum("ahfgd,ahfGD->dgDG", new_C, new_C)
    new_A_double = jnp.einsum("abefh,aBEfh->beBE", new_A, new_A)
    dC, RC = jnp.linalg.eigh(new_C_double.reshape(lenC1 * lenC2, -1))
    dA, RA = jnp.linalg.eigh(new_A_double.reshape(lenA1 * lenA2, -1))
    #jax.debug.print("min_dC:{}, min_dA:{}", jnp.min(dC), jnp.min(dA))
    RC = jnp.diag(jnp.sqrt(jnp.clip(dC, 0))) @ RC.T
    RA = RA @ jnp.diag(jnp.sqrt(jnp.clip(dA, 0)))

    R = RC @ RA                                      # overlap matrix
    U, S, Vh = jnp.linalg.svd(R)

    #rel_err = jnp.sum(S[chi:]) / jnp.sum(S)
    #jax.debug.print("rel_err:{}", rel_err)

    U, S, Vh = U[:, :chi], S[:chi], Vh[:chi]
    #jax.debug.print("S_max:{}, S_min:{}", jnp.max(S), jnp.min(S))
    sqrtS_inv = jnp.diag(1.0 / jnp.sqrt(S+1e-100))

    # P₁ : (g, d) → χ         (labelled g d i)
    P1 = (RA @ (Vh.T @ sqrtS_inv)).reshape(lenC1, lenC2, chi)
    # P₂ : χ → (b, e)         (labelled i b e)
    P2 = ((sqrtS_inv @ U.T) @ RC).reshape(chi, lenA1, lenA2)

    RG_C = jnp.einsum("ahfgd,dgi->ahfi",  new_C, P1)
    RG_A = jnp.einsum("ibe,abefh->aifh",  P2,   new_A)
    #RG_CA = jnp.einsum("ahfi,AiFH->ahfFHA", RG_C, RG_A)
    #new_CA = jnp.einsum("ahfgd,AdgFH->ahfFHA", new_C, new_A)
    #jax.debug.print("diff:{}", jnp.linalg.norm(new_CA - RG_CA))
    #jax.debug.print("S0:{}, C_max:{}, A_max:{}, C_min:{}, A_min:{}", S[0],  RG_C.max(), RG_A.max(), RG_C.min(), RG_A.min())
    return RG_C/S[0], RG_A/S[0], jnp.log(S[0])*2


batch_yprojector = vmap(vmap(yProjectorABCD, (0, 0, 0, 0, None, None)), (0, 0, 0, 0, None, None))
batch_xprojector = vmap(vmap(xProjectorABCD, (0, 0, 0, 0, None, None)), (0, 0, 0, 0, None, None))
batch_yprojector2 = vmap(vmap(yProjectorABCD2, (0, 0, None, None)), (0, 0, None, None))
batch_xprojector2 = vmap(vmap(xProjectorABCD2, (0, 0, None, None)), (0, 0, None, None))

edge_yprojector = vmap(yProjectorABCD, (0, 0, 0, 0, None, None))
edge_xprojector = vmap(xProjectorABCD, (0, 0, 0, 0, None, None))
edge_yprojector2 = vmap(yProjectorABCD2, (0, 0, None, None))
edge_xprojector2 = vmap(xProjectorABCD2, (0, 0, None, None))

@partial(jax.jit, static_argnums=(4,))
def HOTRG_first_ystep(A, B, C, D, chi, bound_T, inv_bound_T):

    new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A, B, C, D, chi, False)

    RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr[:, :-1], new_A_arr[:, 1:], chi, False)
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

    new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A, B, C, D, chi, False)
    RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr[:-1], new_A_arr[1:], chi, False)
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

@partial(jax.jit, static_argnums=(4, 5))
def HOTRG_ystep(A, B, C, D, chi, do_print):
    new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A, B, C, D, chi, do_print)
    RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr[:, :-1], new_A_arr[:, 1:], chi, do_print)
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

@partial(jax.jit, static_argnums=(4, 5))
def HOTRG_xstep(A, B ,C, D, chi, do_print):

    new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A, B, C, D, chi, do_print)
    RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr[:-1], new_A_arr[1:], chi, do_print)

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

batch_first_HOTRGx = vmap(HOTRG_first_xstep, (0, 0, 0, 0, None, None))
batch_first_HOTRGy = vmap(HOTRG_first_ystep, (0, 0, 0, 0, None, None, None))
batch_HOTRGx = vmap(HOTRG_xstep, (0, 0, 0, 0, None, None))
batch_HOTRGy = vmap(HOTRG_ystep, (0, 0, 0, 0, None, None))



