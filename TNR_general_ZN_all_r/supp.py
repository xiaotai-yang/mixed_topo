
@partial(jax.jit, static_argnums=(-1,))
def HOTRG_xstep_(tensor, chi):
    A, B, C, D, tl, tr, bl, br, l, t, r, b = tensor
    # Batch RG first step
    A_arr, C_arr, rg_scale1 = batch_xprojector(A, B, C, D, chi)

    # Corner first step for ABC
    A_tl, C_tl, rg_scale_tl = xProjectorABCD(tl[0, 0], tl[0, 1], tl[1, 0], tl[1, 1], chi)
    A_tr, C_tr, rg_scale_tr = xProjectorABCD(tr[0, 0], tr[0, 1], tr[1, 0], tr[1, 1], chi)
    A_bl, C_bl, rg_scale_bl = xProjectorABCD(bl[0, 0], bl[0, 1], bl[1, 0], bl[1, 1], chi)
    A_br, C_br, rg_scale_br = xProjectorABCD(br[0, 0], br[0, 1], br[1, 0], br[1, 1], chi)

    print(l.shape, t.shape, r.shape, b.shape)
    # Edge first step for ABC
    A_l, C_l, rg_scale_l = edge_xprojector(l[0::2, 0], l[0::2, 1], l[1::2, 0], l[1::2, 1], chi)
    A_t, C_t, rg_scale_t = edge_xprojector(t[0, 0::2], t[0, 1::2], t[1, 0::2], t[1, 1::2], chi)
    A_r, C_r, rg_scale_r = edge_xprojector(r[0::2, 0], r[0::2, 1], r[1::2, 0], r[1::2, 1], chi)
    A_b, C_b, rg_scale_b = edge_xprojector(b[0, 0::2], b[0, 1::2], b[1, 0::2], b[1, 1::2], chi)
    print(A_t.shape, C_t.shape)
    # RG corner
    RG_corner_tl = jnp.sum(A_tl, axis=1)
    RG_corner_tr = jnp.sum(A_tr, axis=1)
    RG_corner_bl = jnp.sum(C_bl, axis=3)
    RG_corner_br = jnp.sum(A_br, axis=3)

    # RG edge for ABC
    C_l = jnp.concatenate((C_tl[None], C_l), axis=0)
    C_r = jnp.concatenate((C_tr[None], C_r), axis=0)
    A_l = jnp.concatenate((A_l, A_bl[None]), axis=0)
    A_r = jnp.concatenate((A_r, A_br[None]), axis=0)

    RG_C_l, RG_A_l, rg_scale_le = edge_xprojector2(C_l, A_l, chi)
    RG_C_r, RG_A_r, rg_scale_re = edge_xprojector2(C_r, A_r, chi)
    RG_A_t = jnp.sum(A_t, axis=1);
    RG_C_b = jnp.sum(C_b, axis=3)

    C_arr = jnp.concatenate((C_t[None], C_arr), axis=0)
    A_arr = jnp.concatenate((A_arr, A_b[None]), axis=0)

    # Batch RG second step
    RG_C, RG_A, rg_scale2 = batch_xprojector2(C_arr, A_arr, chi)

    tl = jnp.array([[RG_corner_tl, RG_A_t[0]], [RG_C_l[0], RG_C[0, 0]]])
    tr = jnp.array([[RG_A_t[-1], RG_corner_tr], [RG_C[0, -1], RG_C_r[0]]])
    bl = jnp.array([[RG_A_l[-1], RG_A[-1, 0]], [RG_corner_bl, RG_C_b[0]]])
    br = jnp.array([[RG_A[-1, -1], RG_A_r[-1]], [RG_C_b[-1], RG_corner_br]])

    ll = jnp.stack([RG_A_l[:-1], RG_C_l[1:]], axis=1).reshape(-1, *RG_A_l[:-1].shape[1:])
    lr = jnp.stack([RG_A[:-1, 0], RG_C[1:, 0]], axis=1).reshape(-1, *RG_C[1:, 0].shape[1:])
    l = jnp.concatenate((ll[:, None], lr[:, None]), axis=1)

    t = jnp.concatenate((RG_A_t[1:-1][None], RG_C[0, 1:-1][None]), axis=0)

    rl = jnp.stack([RG_A[:-1, -1], RG_C[1:, -1]], axis=1).reshape(-1, *RG_C[1:, -1].shape[1:])
    rr = jnp.stack([RG_A_r[:-1], RG_C_r[1:]], axis=1).reshape(-1, *RG_C_r[1:].shape[1:])
    r = jnp.concatenate((rl[:, None], rr[:, None]), axis=1)

    b = jnp.concatenate((RG_A[-1, 1:-1][None], RG_C_b[1:-1][None]), axis=0)

    A = RG_A[:-1, ::2]
    B = RG_A[:-1, 1::2]
    C = RG_C[1:, ::2]
    D = RG_C[1:, 1::2]
    rg_scale = (jnp.sum(rg_scale1) + jnp.sum(rg_scale_tl) + jnp.sum(rg_scale_tr) + jnp.sum(rg_scale_bl) + jnp.sum(rg_scale_br) + jnp.sum(rg_scale_l) + jnp.sum(rg_scale_t)
                + jnp.sum(rg_scale_r) + jnp.sum(rg_scale_b) + jnp.sum(rg_scale_le) + jnp.sum(rg_scale_re) + jnp.sum(rg_scale2))

    # To do: reshape of l and maintain the same shape of the corners by broadcast and mean
    return (A, B, C, D, tl, tr, bl, br, l, t, r, b), rg_scale


@partial(jax.jit, static_argnums=(-1,))
def HOTRG_ystep_(tensor, chi):
    A, B, C, D, tl, tr, bl, br, l, t, r, b = tensor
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


def get_tensor(A, B, C, D):
    tl = jnp.array([[A[0, 0], B[0, 0]], [C[0, 0], D[0, 0]]])
    tr = jnp.array([[A[0, -1], B[0, -1]], [C[0, -1], D[0, -1]]])
    bl = jnp.array([[A[-1, 0], B[-1, 0]], [C[-1, 0], D[-1, 0]]])
    br = jnp.array([[A[-1, 1], B[-1, 1]], [C[-1, 1], D[-1, 1]]])

    l = jnp.concatenate((jnp.stack([A[1:-1, 0], B[1:-1, 0]], axis = 1), jnp.stack([C[1:-1, 0], D[1:-1, 0]], axis = 1)), axis = 0)

    t = jnp.concatenate((jnp.stack([A[0, 1:-1], B[0, 1:-1]], axis = 1).reshape(-1, *A[0, 1].shape)[None],
                         jnp.stack([C[0, 1:-1], D[0, 1:-1]], axis = 1).reshape(-1, *A[0, 1].shape)[None]), axis = 0)

    r = jnp.concatenate((jnp.stack([A[1:-1, -1], B[1:-1, -1]], axis = 1), jnp.stack([C[1:-1, -1], D[1:-1, -1]], axis = 1)), axis = 0)
    b = jnp.concatenate((jnp.stack([A[-1, 1:-1], B[-1, 1:-1]], axis = 1).reshape(-1, *C[0, 1].shape)[None],
                         jnp.stack([C[-1, 1:-1], D[-1, 1:-1]], axis = 1).reshape(-1, *C[0, 1].shape)[None]), axis = 0)

    return A[1:-1, 1:-1], B[1:-1, 1:-1], C[1:-1, 1:-1], D[1:-1, 1:-1], tl, tr, bl, br, l, t, r, b

batch_get_tensor = vmap(get_tensor, (0, 0, 0, 0))
batch_HOTRGx_ = vmap(HOTRG_xstep_, (0, None))