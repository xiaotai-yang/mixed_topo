from fontTools.ttLib.tables.E_B_D_T_ import ebdt_bitmap_classes
from numba.cuda.cudadecl import Cuda_cbrt

from util import *
from functools import partial
from jax.experimental.sparse.linalg import lobpcg_standard
# ---------------------------------------------------------------------------
# Build the optimal **left/right** projector for a y‑plaquette
# (only einsum, no ncon)
# ---------------------------------------------------------------------------
def _do_print(val):
    jax.debug.print("rel_err_x1: {}", val)
    return None

def truncated_svd_lobpcg(A, k, maxiter=20, tol=1e-6):
    """
    Returns (U, S, Vh) of shape
       U: (n, k),  S: (k,),  Vh: (k, n)
    using LOBPCG on the symmetric A^T A.
    """
    n, _ = A.shape
    # build symmetric matvec for M = A^T A
    # initial block of size k
    X0 = jax.random.normal(PRNGKey(1), (n, k), dtype=jnp.float64)

    # run LOBPCG
    # NOTE: lobpcg_standard needs float64 if you want reliable behavior
    S, V, iters = lobpcg_standard(
        A.T @ A,           # action of symmetric matrix
        X0,                 # initial block
        m=maxiter,          # max Krylov dimension
        tol=tol
    )
    # θ: (k,) eigenvalues, V: (n,k) eigenvectors of M
    # form singular values and left singular vectors
    S = jnp.sqrt(S)
    U = A @ V / S        # (n,k)
    return U, S, V.T

def yProjectorABCD(A: jnp.ndarray, B: jnp.ndarray, C:jnp.ndarray, D:jnp.ndarray, chi: int):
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

    RAC = jnp.diag(jnp.sqrt(jnp.clip(dAC, 0.0))) @ UAC.T
    RBD = UBD @ jnp.diag(jnp.sqrt(jnp.clip(dBD, 0.0)))
    R = RAC @ RBD
    # R is of shape (b ** 2, chi)
    U, S, Vh = jnp.linalg.svd(R)
    #jax.debug.print("S2:{}", S)
    rel_err = jnp.sum(S[chi:]) / jnp.sum(S)  # <-- scalar in JAX‑traced code
    #jax.lax.cond(rel_err > 1e-3, _do_print, lambda _: None, rel_err)
    #jax.debug.print("truncated_S_y1:{}", S[:chi])
    #jax.debug.print("rel_err_x1: {}", rel_err)
    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    sqrtS_inv = jnp.diag(1/jnp.sqrt(S+1e-200))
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
    RB = jnp.diag(jnp.sqrt(jnp.clip(dB, 0.0))) @ RB.T
    RA = RA @ jnp.diag(jnp.sqrt(jnp.clip(dA, 0.0)))
    R = RB @ RA
    U, S, Vh = truncated_svd_lobpcg(R)
    #jax.debug.print("S2:{}", S)
    rel_err = jnp.sum(S[chi:]) / jnp.sum(S)  # <-- scalar in JAX‑traced code
    #jax.lax.cond(rel_err > 1e-3, _do_print, lambda _: None, rel_err)
    #jax.debug.print("truncated_S_y2:{}", S[:chi])
    #jax.debug.print("rel_err_x1: {}", rel_err)
    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    sqrtS_inv = jnp.diag(1/jnp.sqrt(S+1e-200))
    P1 = (RA @ (Vh.T @ sqrtS_inv)).reshape(lenA1, lenA2, chi) # shape (b, b, chi)
    P2 = ((sqrtS_inv @ U.T ) @ RB).reshape(chi, lenB1, lenB2) # shape (chi, b, b)
    RG_B = jnp.einsum("hbcfg,cfi->hbig", new_B, P1)
    RG_A = jnp.einsum("iae,abhge->ibhg", P2, new_A)
    #jax.debug.print("S0:{}, B_max:{}, A_max:{}, B_min:{}, A_min:{}", S[0],  RG_B.max(), RG_A.max(), RG_B.min(), RG_A.min())
    return RG_B/S[0], RG_A/S[0], jnp.log(S[0])*2

def xProjectorABCD(A: jnp.ndarray, B: jnp.ndarray, C:jnp.ndarray, D:jnp.ndarray, chi: int):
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
    RAB = jnp.diag(jnp.sqrt(jnp.clip(dAB, 0.0))) @ RAB.T
    RCD = RCD @ jnp.diag(jnp.sqrt(jnp.clip(dCD, 0.0)))
    R = RAB @ RCD
    # R is of shape (b ** 2, chi)
    U, S, Vh = jnp.linalg.svd(R)
    #jax.debug.print("S:{}", S)
    rel_err = jnp.sum(S[chi:]) / jnp.sum(S)  # <-- scalar in JAX‑traced code
    #jax.lax.cond(rel_err > 1e-3, _do_print, lambda _: None, rel_err)    #jax.debug.print("truncated_S_x1:{}", S[:chi])
    #jax.debug.print("rel_err_x1: {}", rel_err)
    U = U[:, :chi] ; S = S[:chi] ; Vh = Vh[:chi]
    sqrtS_inv = jnp.diag(1/ jnp.sqrt(S+1e-200))
    P1 = (RCD @ (Vh.T @ sqrtS_inv)).reshape(lenA1, lenC1, chi) # shape (b, b, chi)
    P2 = ((sqrtS_inv @ U.T ) @ RAB).reshape(chi, lenB1, lenD1) # shape (chi, b, b)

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
    RC = jnp.diag(jnp.sqrt(jnp.clip(dC, 0.0))) @ RC.T
    RA = RA @ jnp.diag(jnp.sqrt(jnp.clip(dA, 0.0)))

    R = RC @ RA                                      # overlap matrix
    U, S, Vh = jnp.linalg.svd(R)
    #jax.debug.print("S2:{}", S)
    rel_err = jnp.sum(S[chi:]) / jnp.sum(S)  # <-- scalar in JAX‑traced code
    #jax.debug.print("rel_err_x1: {}", rel_err)
    #jax.lax.cond(rel_err > 1e-3, _do_print, lambda _: None, rel_err)
    #jax.debug.print("truncated_S_x2:{}", S[:chi])
    U, S, Vh = U[:, :chi], S[:chi], Vh[:chi]
    sqrtS_inv = jnp.diag(1.0 / jnp.sqrt(S+1e-200))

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


batch_yprojector = vmap(vmap(yProjectorABCD, (0, 0, 0, 0, None)), (0, 0, 0, 0, None))
batch_xprojector = vmap(vmap(xProjectorABCD, (0, 0, 0, 0, None)), (0, 0, 0, 0, None))
batch_yprojector2 = vmap(vmap(yProjectorABCD2, (0, 0, None)), (0, 0, None))
batch_xprojector2 = vmap(vmap(xProjectorABCD2, (0, 0, None)), (0, 0, None))

edge_yprojector = vmap(yProjectorABCD, (0, 0, 0, 0, None))
edge_xprojector = vmap(xProjectorABCD, (0, 0, 0, 0, None))
edge_yprojector2 = vmap(yProjectorABCD2, (0, 0, None))
edge_xprojector2 = vmap(xProjectorABCD2, (0, 0, None))

@partial(jax.jit, static_argnums=(4,))
def HOTRG_first_ystep(A, B, C, D, chi, bound_T, inv_bound_T):

    new_A_arr, new_B_arr, rg_scale1 = batch_yprojector(A, B, C, D, chi)
    print(new_A_arr.shape, new_B_arr.shape)
    print(bound_T.shape)
    RG_B, RG_A, rg_scale2 = batch_yprojector2(new_B_arr[:, :-1], new_A_arr[:, 1:], chi)
    RG_B_end_ = jnp.einsum("Zhbcfg, c, f -> Zhbg", new_B_arr[:, -1], bound_T, bound_T)/chi
    RG_A_ini_ = jnp.einsum("Zabhge, eE, aA -> ZAbhgE", new_A_arr[:, 0], inv_bound_T, inv_bound_T)[:, 0, :, :, :, 0]/chi
    RG_A_ini = jnp.tile(RG_A_ini_[:, None, :, :, :],  (1, chi, 1, 1, 1))           # desired (Z, A, b, h, g)
    RG_B_end = jnp.tile(RG_B_end_[:, :, :, None, :], (1, 1, 1, chi, 1))
    RG_A = jnp.concatenate((RG_A_ini[:, None], RG_A), axis = 1)
    RG_B = jnp.concatenate((RG_B, RG_B_end[:, None]), axis = 1)
    A = RG_A[::2] ; B = RG_B[::2] ; C = RG_A[1::2] ; D = RG_B[1::2]

    return A, B, C, D, jnp.sum(rg_scale1)+jnp.sum(rg_scale2)

@partial(jax.jit, static_argnums=(4,))
def HOTRG_first_xstep(A, B ,C, D, tl, tr, bl, br, l, t, r, b, chi, bound_T):

    new_A_arr, new_C_arr, rg_scale1 = batch_xprojector(A, B, C, D, chi)
    RG_C, RG_A, rg_scale2 = batch_xprojector2(new_C_arr[:-1], new_A_arr[1:], chi)
    RG_C_end_ = jnp.einsum("Aahfgd,d,g-> Aahf", new_C_arr[-1], bound_T, bound_T)
    RG_A_ini_ = jnp.einsum("Aabefh,b,e -> Aafh", new_A_arr[0], bound_T, bound_T)
    RG_A_ini = jnp.tile(RG_A_ini_[:, :, None, :, :], (1, 1, chi, 1, 1))/chi
    RG_C_end = jnp.tile(RG_C_end_[..., None], (1, 1, 1, 1, chi))/chi
    RG_A = jnp.concatenate((RG_A_ini[None], RG_A), axis = 0)
    RG_C = jnp.concatenate((RG_C, RG_C_end[None]), axis = 0)
    A = RG_A[:, ::2] ; B = RG_A[:, 1::2] ; C = RG_C[:, ::2] ; D = RG_C[:, 1::2]

    return A, B, C, D, jnp.sum(rg_scale1)+jnp.sum(rg_scale2)



@partial(jax.jit, static_argnums=(-2, -1))
def HOTRG_xstep(bulk_ABC, bulk_BC, inner_B, inner_B_M1, chi, n):

    A, B ,C, D, tl, tr, bl, br, l, t, r, b = bulk_ABC
    tl_BC, tr_BC, bl_BC, br_BC, l_BC, r_BC, b_BC = bulk_BC
    tl_B, tr_B, bl_B, br_B, l_B, r_B, b_B = inner_B
    tl_B_M1, tr_B_M1, bl_B_M1, br_B_M1, l_B_M1, r_B_M1, b_B_M1 = inner_B_M1
    
    # Batch RG first step
    A_arr, C_arr, rg_scale1 = batch_xprojector(A, B, C, D, chi)
    
    # Corner first step for ABC
    A_tl, C_tl, rg_scale_tl = xProjectorABCD(tl[0, 0], tl[0, 1], tl[1, 0], tl[1, 1], chi)
    A_tr, C_tr, rg_scale_tr = xProjectorABCD(tr[0, 0], tr[0, 1], tr[1, 0], tr[1, 1], chi)
    A_bl, C_bl, rg_scale_bl = xProjectorABCD(bl[0, 0], bl[0, 1], bl[1, 0], bl[1, 1], chi)
    A_br, C_br, rg_scale_br = xProjectorABCD(br[0, 0], br[0, 1], br[1, 0], br[1, 1], chi)
    
    # Corner first step for BC
    A_tl_BC, C_tl_BC, rg_scale_tl_BC = xProjectorABCD(tl_BC[0, 0], tl_BC[0, 1], tl_BC[1, 0], tl_BC[1, 1], chi)
    A_tr_BC, C_tr_BC, rg_scale_tr_BC = xProjectorABCD(tr_BC[0, 0], tr_BC[0, 1], tr_BC[1, 0], tr_BC[1, 1], chi)
    A_bl_BC, C_bl_BC, rg_scale_bl_BC = xProjectorABCD(bl_BC[0, 0], bl_BC[0, 1], bl_BC[1, 0], bl_BC[1, 1], chi)
    A_br_BC, C_br_BC, rg_scale_br_BC = xProjectorABCD(br_BC[0, 0], br_BC[0, 1], br_BC[1, 0], br_BC[1, 1], chi)
    
    #Corner first step for B
    A_tl_B, C_tl_B, rg_scale_tl_B = xProjectorABCD(tl_B[0, 0], tl_B[0, 1], tl_B[1, 0], tl_B[1, 1], chi)
    A_tr_B, C_tr_B, rg_scale_tr_B = xProjectorABCD(tr_B[0, 0], tr_B[0, 1], tr_B[1, 0], tr_B[1, 1], chi)
    A_bl_B, C_bl_B, rg_scale_bl_B = xProjectorABCD(bl_B[0, 0], bl_B[0, 1], bl_B[1, 0], bl_B[1, 1], chi)
    A_br_B, C_br_B, rg_scale_br_B = xProjectorABCD(br_B[0, 0], br_B[0, 1], br_B[1, 0], br_B[1, 1], chi)

    # Corner first step for B_M1
    A_tl_B_M1, C_tl_B_M1, rg_scale_tl_B_M1 = xProjectorABCD(tl_B_M1[0, 0], tl_B_M1[0, 1], tl_B_M1[1, 0], tl_B_M1[1, 1], chi)
    A_tr_B_M1, C_tr_B_M1, rg_scale_tr_B_M1 = xProjectorABCD(tr_B_M1[0, 0], tr_B_M1[0, 1], tr_B_M1[1, 0], tr_B_M1[1, 1], chi)
    A_bl_B_M1, C_bl_B_M1, rg_scale_bl_B_M1 = xProjectorABCD(bl_B_M1[0, 0], bl_B_M1[0, 1], bl_B_M1[1, 0], bl_B_M1[1, 1], chi)
    A_br_B_M1, C_br_B_M1, rg_scale_br_B_M1 = xProjectorABCD(br_B_M1[0, 0], br_B_M1[0, 1], br_B_M1[1, 0], br_B_M1[1, 1], chi)

    # Edge first step for ABC
    A_l, C_l ,rg_scale_l = edge_xprojector(l[0::2, 0], l[0::2, 1], l[1::2, 0], l[1::2, 1], chi)
    A_t, C_t, rg_scale_t = edge_xprojector(t[0, 0::2], t[0, 1::2], t[1, 0::2], t[1, 1::2], chi)
    A_r, C_r, rg_scale_r = edge_xprojector(r[0::2, 0], r[0::2, 1], r[1::2, 0], r[1::2, 1], chi)
    A_b, C_b, rg_scale_b = edge_xprojector(b[0, 0::2], b[0, 1::2], b[1, 0::2], b[1, 1::2], chi)

    # Edge first step for BC
    A_l_BC, C_l_BC, rg_scale_l_BC = edge_xprojector(l_BC[0::2, 0], l_BC[0::2, 1], l_BC[1::2, 0], l_BC[1::2, 1], chi)
    A_r_BC, C_r_BC, rg_scale_r_BC = edge_xprojector(r_BC[0::2, 0], r_BC[0::2, 1], r_BC[1::2, 0], r_BC[1::2, 1], chi)
    A_b_BC, C_b_BC, rg_scale_b_BC = edge_xprojector(b_BC[0, 0::2], b_BC[0, 1::2], b_BC[1, 0::2], b_BC[1, 1::2], chi)

    # Edge first step for B
    A_l_B, C_l_B, rg_scale_l_B = edge_xprojector(l_B[0::2, 0], l_B[0::2, 1], l_B[1::2, 0], l_B[1::2, 1], chi)
    A_r_B, C_r_B, rg_scale_r_B = edge_xprojector(r_B[0::2, 0], r_B[0::2, 1], r_B[1::2, 0], r_B[1::2, 1], chi)
    A_b_B, C_b_B, rg_scale_b_B = edge_xprojector(b_B[0, 0::2], b_B[0, 1::2], b_B[1, 0::2], b_B[1, 1::2], chi)

    # Edge first step for B_M1
    A_l_B_M1, C_l_B_M1, rg_scale_l_B_M1 = edge_xprojector(l_B_M1[0::2, 0], l_B_M1[0::2, 1], l_B_M1[1::2, 0], l_B_M1[1::2, 1], chi)
    A_r_B_M1, C_r_B_M1, rg_scale_r_B_M1 = edge_xprojector(r_B_M1[0::2, 0], r_B_M1[0::2, 1], r_B_M1[1::2, 0], r_B_M1[1::2, 1], chi)
    A_b_B_M1, C_b_B_M1, rg_scale_b_B_M1 = edge_xprojector(b_B_M1[0, 0::2], b_B_M1[0, 1::2], b_B_M1[1, 0::2], b_B_M1[1, 1::2], chi)

    # RG corner
    RG_corner_tl = jnp.sum(A_tl, axis = 1) ; RG_corner_tr = jnp.sum(A_tr, axis = 1)
    RG_corner_bl = jnp.sum(C_bl, axis = 3) ; RG_corner_br = jnp.sum(A_br, axis = 3)
    RG_corner_tl_BC = jnp.sum(A_tl_BC, axis = 1) ; RG_corner_tr_BC = jnp.sum(A_tr_BC, axis = 1)
    RG_corner_bl_BC = jnp.sum(C_bl_BC, axis = 3) ; RG_corner_br_BC = jnp.sum(A_br_BC, axis = 3)
    RG_corner_tl_B = jnp.sum(A_tl_B, axis = 1) ; RG_corner_tr_B = jnp.sum(A_tr_B, axis = 1)
    RG_corner_bl_B = jnp.sum(C_bl_B, axis = 3) ; RG_corner_br_B = jnp.sum(A_br_B, axis = 3)
    RG_corner_tl_B_M1 = jnp.sum(A_tl_B_M1, axis = 1) ; RG_corner_tr_B_M1 = jnp.sum(A_tr_B_M1, axis = 1)
    RG_corner_bl_B_M1 = jnp.sum(C_bl_B_M1, axis = 3) ; RG_corner_br_B_M1 = jnp.sum(A_br_B_M1, axis = 3)

    # RG edge for ABC
    C_l = jnp.concatenate((C_tl[None], C_l), axis = 0)
    C_r = jnp.concatenate((C_tr[None], C_r), axis = 0)
    A_l = jnp.concatenate((A_l, A_bl[None]), axis = 0)
    A_r = jnp.concatenate((A_r, A_br[None]), axis = 0)

    RG_C_l, RG_A_l, rg_scale_le = edge_xprojector2(C_l, A_l, chi)
    RG_C_r, RG_A_r, rg_scale_re = edge_xprojector2(C_r, A_r, chi)
    RG_A_t = jnp.sum(A_t, axis = 1) ; RG_C_b = jnp.sum(C_b, axis = 3)

    # RG edge for BC
    C_l_BC = jnp.concatenate((C_tl_BC[None], C_l_BC), axis = 0)
    C_r_BC = jnp.concatenate((C_tr_BC[None], C_r_BC), axis = 0)
    A_l_BC = jnp.concatenate((A_l_BC, A_bl_BC[None]), axis = 0)
    A_r_BC = jnp.concatenate((A_r_BC, A_br_BC[None]), axis = 0)

    RG_C_l_BC, RG_A_l_BC, rg_scale_le_BC = edge_xprojector2(C_l_BC, A_l_BC, chi)
    RG_C_r_BC, RG_A_r_BC, rg_scale_re_BC = edge_xprojector2(C_r_BC, A_r_BC, chi)
    RG_C_b_BC = jnp.sum(C_b_BC, axis = 3)

    # RG edge for B
    C_l_B = jnp.concatenate((C_tl_B[None], C_l_B), axis = 0)
    C_r_B = jnp.concatenate((C_tr_B[None], C_r_B), axis = 0)
    A_l_B = jnp.concatenate((A_l_B, A_bl_B[None]), axis = 0)
    A_r_B = jnp.concatenate((A_r_B, A_br_B[None]), axis = 0)

    RG_C_l_B, RG_A_l_B, rg_scale_le_B = edge_xprojector2(C_l_B, A_l_B, chi)
    RG_C_r_B, RG_A_r_B, rg_scale_re_B = edge_xprojector2(C_r_B, A_r_B, chi)
    RG_A_b_B = jnp.sum(A_b_B, axis = 2) # The difference for inner boundary !!!

    # RG edge for B_M1
    C_l_B_M1 = jnp.concatenate((C_tl_B_M1[None], C_l_B_M1), axis = 0)
    C_r_B_M1 = jnp.concatenate((C_tr_B_M1[None], C_r_B_M1), axis = 0)
    A_l_B_M1 = jnp.concatenate((A_l_B_M1, A_bl_B_M1[None]), axis = 0)
    A_r_B_M1 = jnp.concatenate((A_r_B_M1, A_br_B_M1[None]), axis = 0)
    
    RG_C_l_B_M1, RG_A_l_B_M1, rg_scale_le_B_M1 = edge_xprojector2(C_l_B_M1, A_l_B_M1, chi)
    RG_C_r_B_M1, RG_A_r_B_M1, rg_scale_re_B_M1 = edge_xprojector2(C_r_B_M1, A_r_B_M1, chi)
    RG_A_b_B_M1 = jnp.sum(A_b_B_M1, axis = 2) # The difference for inner boundary !!!




    C_arr = jnp.concatenate((C_t[None], C_arr), axis = 0)
    A_arr = jnp.concatenate((A_arr, A_b[None]), axis = 0)


    # Batch RG second step
    RG_C, RG_A, rg_scale2 = batch_xprojector2(C_arr, A_arr, chi)

    tl = jnp.array([[RG_corner_tl, RG_A_t[0]],[RG_C_l[0], RG_C[0, 0]]])
    tr = jnp.array([[RG_A_t[-1], RG_corner_tr],[RG_C[0, -1], RG_C_r[0]]])
    bl = jnp.array([[RG_A_l[-1], RG_A[-1, 0]],[RG_corner_bl, RG_C_b[0]]])
    br = jnp.array([[RG_A[-1, -1], RG_A_r[-1]],[RG_C_b[-1], RG_corner_br]])

    ll = jnp.stack([RG_A_l[:-1], RG_C_l[1:]], axis = 1).reshape(-1, *RG_A_l[:-1].shape[1:])
    lr = jnp.stack([RG_A[:-1, 0], RG_C[1:, 0]], axis = 1).reshape(-1, *RG_C[1:, 0].shape[1:])
    l = jnp.concatenate((ll[:, None], lr[:, None]), axis = 1)

    t = jnp.concatenate((RG_A_t[1:-1][None], RG_C[0, 1:-1][None]), axis = 0)

    rl = jnp.stack([RG_A[:-1, -1], RG_C[1:, -1]], axis = 1).reshape(-1, *RG_C[1:, -1].shape[1:])
    rr = jnp.stack([RG_A_r[:-1], RG_C_r[1:]], axis = 1).reshape(-1, *RG_C_r[1:].shape[1:])
    r = jnp.concatenate((rl[:, None], rr[:, None]), axis = 1)

    b = jnp.concatenate((RG_A[-1, 1:-1][None] ,RG_C_b[1:-1][None]), axis = 0)

    A = RG_A[:-1, ::2]
    B = RG_A[:-1, 1::2]
    C = RG_C[1:, ::2]
    D = RG_C[1:, 1::2]
    rg_scale = (rg_scale1 + rg_scale_tl + rg_scale_tr + rg_scale_bl + rg_scale_br + rg_scale_l + rg_scale_t
    + rg_scale_r + rg_scale_b + rg_scale_le + rg_scale_re + rg_scale2)

    # For x-step in B and B_M1, we need to do an additional RG step for the inner bottom boundary

    edge_xprojector2()


    # Get the correct indices for the BC
    A_BC = RG_A[:2*n, :2*n]
    B_BC = RG_A[:2*n, :2*n]
    C_BC = RG_C[:2*n, :2*n]
    D_BC = RG_C[:2*n, :2*n]



    # To do: reshape of l and maintain the same shape of the corners by broadcast and mean
    return A, B, C, D, tl, tr, bl, br, l, t, r, b, rg_scale, A_BC, B_BC, C_BC, D_BC

@partial(jax.jit, static_argnums=(-2, -1))
def HOTRG_BC_xstep(A, B ,C, D, tl, tr, bl, br, l, t, r, b, chi, n, BC):


    tl_BC =
    tr_BC =
    bl_BC =
    br_BC =

    l_BC =
    t_BC =
    r_BC =
    b_BC =


@partial(jax.jit, static_argnums=(-1, -2))
def HOTRG_ystep(A, B ,C, D, tl, tr, bl, br, l, t, r, b, chi, n):

    A_arr, B_arr, rg_scale1 = batch_yprojector(A, B, C, D, chi)
    A_tl, B_tl, rg_scale_tl = yProjectorABCD(tl[0, 0], tl[0, 1], tl[1, 0], tl[1, 1], chi)
    A_tr, B_tr, rg_scale_tr = yProjectorABCD(tr[0, 0], tr[0, 1], tr[1, 0], tr[1, 1], chi)
    A_bl, B_bl, rg_scale_bl = yProjectorABCD(bl[0, 0], bl[0, 1], bl[1, 0], bl[1, 1], chi)
    A_br, B_br, rg_scale_br = yProjectorABCD(br[0, 0], br[0, 1], br[1, 0], br[1, 1], chi)

    A_l, B_l ,rg_scale_l = edge_yprojector(l[0::2, 0], l[0::2, 1], l[1::2, 0], l[1::2, 1], chi)
    A_t, B_t, rg_scale_t = edge_yprojector(t[0, 0::2], t[0, 1::2], t[1, 0::2], t[1, 1::2], chi)
    A_r, B_r, rg_scale_r = edge_yprojector(r[0::2, 0], r[0::2, 1], r[1::2, 0], r[1::2, 1], chi)
    A_b, B_b, rg_scale_b = edge_yprojector(b[0, 0::2], b[0, 1::2], b[1, 0::2], b[1, 1::2], chi)

    RG_corner_tl = jnp.sum(A_tl, axis = -1) ; RG_corner_tr = jnp.sum(B_tr, axis = 2)
    RG_corner_bl = jnp.sum(A_bl, axis = -1) ; RG_corner_br = jnp.sum(B_br, axis = 2)

    B_t = jnp.concatenate((B_tl[None], B_t), axis = 0)
    B_b = jnp.concatenate((B_bl[None], B_t), axis = 0)
    A_t = jnp.concatenate((A_t, A_tr[None]), axis = 0)
    A_b = jnp.concatenate((A_b, A_br[None]), axis = 0)

    RG_B_t, RG_A_t, rg_scale_t_e = edge_yprojector2(B_t, A_t, chi)
    RG_B_b, RG_A_b, rg_scale_b_e = edge_yprojector2(B_b, A_b, chi)
    RG_A_l = jnp.sum(A_l, axis = -1) ; RG_B_r = jnp.sum(B_r, axis = 2)

    B_arr = jnp.concatenate((B_l[None], B_arr), axis = 0)
    A_arr = jnp.concatenate((A_arr, A_r[None]), axis = 0)

    RG_B, RG_A, rg_scale2 = batch_yprojector2(B_arr, A_arr, chi)

    tl = jnp.array([[RG_corner_tl, RG_B_t[0]],[RG_A_l[0], RG_B[0, 0]]])
    tr = jnp.array([[RG_A_t[-1], RG_corner_tr],[RG_B[0, -1], RG_B_r[0]]])
    bl = jnp.array([[RG_A_l[-1], RG_B[-1, 0]],[RG_corner_bl, RG_B_b[0]]])
    br = jnp.array([[RG_A[-1, -1], RG_B_r[-1]],[RG_A_b[-1], RG_corner_br]])

    l = jnp.concatenate((RG_A_l[1:-1][:, None], RG_B[1:-1, 0][:, None]), axis = 1)

    tt = jnp.stack([RG_A_t[:-1], RG_B_t[1:]], axis = 1).reshape(-1, *RG_A_t[:-1].shape[1:])
    tb = jnp.stack([RG_A[0, :-1] , RG_B[0, 1:]], axis = 1).reshape(-1, *RG_A[0, :-1].shape[1:])
    t = jnp.concatenate((tt[None], tb[None]), axis = 0)

    r = jnp.concatenate((RG_A[1:-1, -1][None], RG_B_r[1:-1][None]), axis = 0)

    bt = jnp.stack([RG_A[-1, :-1], RG_B[-1, 1:]], axis=1).reshape(-1, *RG_A[-1, :-1].shape[1:])
    bb = jnp.stack([RG_A_b[:-1], RG_B_b[1:]], axis=1).reshape(-1, *RG_A_b[:-1].shape[1:])
    b = jnp.concatenate((bt[None], bb[None]), axis = 0)

    A = RG_A[ ::2, :-1]
    B = RG_A[1::2, :-1]
    C = RG_B[ ::2, 1:]
    D = RG_B[1::2, 1:]
    rg_scale = (rg_scale1 + rg_scale_tl + rg_scale_tr + rg_scale_bl + rg_scale_br + rg_scale_l + rg_scale_t
    + rg_scale_r + rg_scale_b + rg_scale_t_e + rg_scale_b_e + rg_scale2)

    return A, B, C, D, tl, tr, bl, br, l, t, r, b, rg_scale

batch_first_HOTRGx = vmap(HOTRG_first_xstep, (0, 0, 0, 0, None, None))
batch_first_HOTRGy = vmap(HOTRG_first_ystep, (0, 0, 0, 0, None, None, None))
batch_HOTRGx = vmap(HOTRG_xstep, (0, 0, 0, 0, None))
batch_HOTRGy = vmap(HOTRG_ystep, (0, 0, 0, 0, None))



