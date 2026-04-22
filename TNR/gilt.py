import jax
import jax.numpy as jnp
from jax.random import PRNGKey, split, normal, uniform
import numpy as np
from ncon import ncon
import itertools as itt
from abeliantensors import Tensor, TensorZ2
jax.config.update("jax_enable_x64", True)
## Some useful functions

def cdl(key_cdl, sqrtchi = 2, corechi = 1):
    """
    generate a random corner double line tensor

    Parameters
    ----------
    sqrtchi : integer, optional
        dimension of the matrix, equal to square root of the bound
        dimension chi. The default is 2.

    Returns
    -------
    cdlT : four-leg tensor cdlT[i,j,k,l]
        with bound dimension chi = sqrtchi^2.

    """
    key_core, key_cdl = split(key_cdl)
    A, B, C, D = uniform(key_cdl, (4, sqrtchi, sqrtchi))
    coreT = uniform(key_core, (corechi, corechi, corechi, corechi))
    coreT = coreT / jnp.linalg.norm(coreT)
    cdlT = A[:,None,None,None,None,None,:,None] \
        * B[None,:,:,None,None,None,None,None]  \
        * C[None,None,None,:,None, :,None,None] \
        * D[None,None,None,None,:,None,None,:]

    cdlT = cdlT.reshape([sqrtchi**2]*4)
    totT = jnp.kron(coreT, cdlT)

    #numb = ncon([A,B,C,D],[[1,2],[3,2],[4,3],[1,4]])
    return totT

def rotateLattice(Alist, Leg = "I"):
    """
    rotate the lattice so that the leg goes to where the
    leg "I" used to stay

    Parameters
    ----------
    Alist : list
        containing four tensors in a plaquette.
    Leg : tr, choose among ("I","II","III","IV")
        the leg whose environment info is calculated. The default is "I".

    Returns
    -------
    Arotlist : list
        representing the rotated list.

    """
    # We just need to write the code for leg I. Leg II, III and IV are obtained
    # by rotating the diagram by 90, 180 and 270 degrees. Notice this will
    # change both the order of tensors and the order of their legs
    legdic = {"I":0, "II":1, "III":2, "IV":3}
    if Leg not in legdic.keys():
        raise ValueError("Leg should be choisen among (I,II,III,IV)!")
    perm = jnp.array([i for i in range(4)])
    curperm = list(jnp.mod(perm + legdic[Leg],4))
    Arotlist = []
    for k in range(4):
        Arotlist.append(Alist[curperm[k]].transpose(curperm))
    return Arotlist, curperm

def envLeg(Alist,Leg = "I", return_envMat = False):
    """
    Return the enviroment spectrum s and tensor u of one leg in a sqaure
    plaquette made up of four leg tensor A[ijkl]:
       j|
     i--A--k.
       l|
     A1,A2,A3,A4 = Alist, the plaquette looks like
        | (I) |
     ---A1----A2---
    (IV)|     |(II)
        |     |
     ---A4----A3---
        |(III)|
    Contraction
        |               |
        b               f
        |               |
    -a--A1--c,n- -e, p--A2--g-
        |               |
        d,o             h,q
        |               |
        |               |
        d,o             h,q
        |               |
    -i--A3--j,r-  -j,r--A4--l-
        |               |
        k               m

    See my notes in iPad for the detailed implementation process

    Parameters
    ----------
    Alist : list
        list containing four tensors in a plaquette.
    Leg : str, choose among ("I","II","III","IV")
        the leg whose environment info is calculated. The default is "I".

    Returns
    -------
    U : three leg tensor U[ijk]
        Orthogonal matrix containing eigvenvectors of the environment matrix.
           |k
        i--U--j
    s : vector s[i]
        sqaure root of eigenvalues of the environment matrix.

    """
    # We just need to write the code for leg I. Leg II, III and IV are obtained
    # by rotating the diagram by 90, 180 and 270 degrees. Notice this will
    # change both the order of tensors and the order of their legs
    [Arot1, Arot2, Arot3, Arot4], _ = rotateLattice(Alist, Leg)
    # calculate the environment matrix and eigenvalue decompose it.
    legenv = jnp.einsum("abcd,efgh,idjk,jhlm,abno,pfgq,iork,rqlm->cenp",
                        Arot1, Arot2, Arot3, Arot4, Arot1, Arot2, Arot3, Arot4)
    d, U = jnp.linalg.eigh(legenv.reshape(legenv.shape[0]*legenv.shape[1], legenv.shape[2]*legenv.shape[3]))
    d = d[::-1]
    U = U[:, ::-1]
    s = jnp.sqrt(jnp.abs(d))
    if return_envMat:
        return U, s, legenv
    return U.reshape(legenv.shape[0], legenv.shape[1], legenv.shape[2]*legenv.shape[3]), s


###############################
# functions for Gilt starts...

def svdtruc(u, s, v, eps):

    mask = s > eps
    u = u[:, mask]
    s = s[mask]
    v = v[mask, :]
    return u, s, v


def Ropt(U, s, chi, epsilon = 1e-7, convergence_eps = 1e-2, counter = 1,
         verbose = False, suggestChi = [False, 1]):
    """
    Given the environment spectrum s and the singular vectors U, choose
    t' and build the matrix R' (called tp and Rp in the code).
    Return also the truncation error caused in inserting this Rp into
    the environment. We use run this truncation recursively to get rid of
    CDL tensors

    Parameters
    ----------
    U : three leg tensor U[ijk]
           |k
        i--U--j
        singular vectors (eigenvectors of an environment matrix).
    s : vector s[i]
        singular spectrum of an eivironment matrix.
    epsilon : float, optional
        a small number below which we think the singular value is zero.
        The default is 1e-7.
    convergence_eps : float, optional
        difference from identity matrix smaller than which
        we think we get a good approximation. The default is 1e-2.
    counter : int, optional
        to counter the depth of the recursion. The default is 1.

    Returns
    -------
    Rprime : matrix Rprime[i,j]
        i--Rprime--j
        a low rank matrix to truncate a leg.
    counter : int
        to counter the depth of the recursion.
    """
    # perform one step of the truncation
    t = jnp.einsum("aab->b", U)
    s_ = s/jnp.linalg.norm(s)
    tprime = t / (1 + (epsilon/s_)**2)
    Rprime = jnp.einsum("abc,c->ab", U, tprime)
    # examine the singular value spectrum of Rprime and enter the recursion
    svdeps = epsilon * 1e-3 # small number for trucated svd
    Ruprime, Rs, Rvprime = jnp.linalg.svd(Rprime, full_matrices = False)
    Ruprime, Rs, Rvprime = svdtruc(Ruprime, Rs, Rvprime, svdeps)

    jax.debug.print("Rs:{}", Rs)
    if not(jnp.abs(Rs/Rs.max() - 1).max() < convergence_eps or Rs.shape[0] == 1):
        sqrtRs = jnp.sqrt(Rs)
        us = jnp.matmul(Ruprime, jnp.diag(sqrtRs))
        vs = jnp.matmul(jnp.diag(sqrtRs), Rvprime)
        Uuvs = jnp.einsum("abc,ad,eb->dec",U, us, vs)
        UuvsS = jnp.einsum("abc,dc->abd", Uuvs, jnp.diag(s))
        Uinner, Sinner = jnp.linalg.svd(UuvsS.reshape(chi**2, chi**2))[:2]
        Sinner /= jnp.sum(Sinner)
        Uinner = Uinner.reshape(chi, chi, chi**2)
        Rpinner, counter = Ropt(Uinner, Sinner, chi)
        Rprime = jnp.einsum('ab,ca,bd->cd', Rpinner, us, vs)
        counter += 1
    return Rprime, counter

def gilt_err(U,s, Ru, Rv):
    """
    Calculate the error for truncation of one leg using Gilts.
    The error is defined in eq. (B1) in Markus's paper

    Parameters
    ----------
    U : three leg tensor U[ijk]
           |k
        i--U--j
        singular vectors (eigenvectors of an environment matrix).
    s : vector s[i]
        singular spectrum of an eivironment matrix.
    Ru : matrix
        left piece of Rprime.
    Rv : matrix
        right piece of Rprime.

    Returns
    -------
    err : float
        error of Gilts truncation.

    """
    t = jnp.einsum("aab->b", U)
    tp = jnp.einsum("abc, ad, db->c", U, Ru, Rv)
    diff = t - tp
    diff = diff * s
    err = jnp.linalg.norm(diff) / jnp.linalg.norm(t * s)
    return err

def cutLeg(A,B,C,D,Leg,epsilon = 1e-7,convergence_eps = 1e-2, verbose = True, suggestChi = [False, 1]):
    """
    Given a plaquette [A, B, A, B] that looks like
        | (I) |
     ---A-----B---
    (IV)|     |(II)
        |     |
     ---C-----D---
        |(III)|
    and also the leg to be cut. Return left and right R matrix

    Parameters
    ----------
    A : Four leg tensor A[i,j,k,l]
         j|
       i--A--k.
         l|.
    B : Four leg tensor B[i,j,k,l]
        same as A.
    Leg : str, choose among ("I","II","III","IV")
        the leg to be truncated.
    epsilon : float, optional
        a small number below which we think the singular value is zero.
        The default is 1e-7.
    convergence_eps : float, optional
        difference from identity matrix smaller than which
        we think we get a good approximation. The default is 1e-2.

    Returns
    -------
    Ruprime : matrix
        left piece of R'.
    Rvprime : matrix
        right piece of R'.
    done : boolean
        whether the spectrum of R is flat.
    err : float
        truncation error of gilts.
    counter : int
        the depth of the recursion.

    """
    Alist = [A,B,C,D]
    U0, s0 = envLeg(Alist, Leg)

    if verbose:
        s0normed = s0 / s0.max()
        s0normed = s0normed.to_ndarray()
        # print("The environment singular value spectrum of leg {:s} is:".format(Leg))
        # print(s0normed[:16])
        cutpercent = np.sum(s0normed < epsilon) / len(s0normed)
        print("We are throwing away {:.0%} of the smallest singular values of leg environment.".format(cutpercent))
    Rprime, counter = Ropt(U0, s0, epsilon, convergence_eps, verbose = False, suggestChi = suggestChi)

    spliteps = epsilon * 1e-3 # small number for trucated svd
    # Remember we should make sure Rprime is close to identity,
    # which means its singular value spectrum should all be close to 1
    Ruprime, Rs, Rvprime = jnp.linalg.svd(Rprime)
    Ruprime, Rs, Rvprime = svdtruc(Ruprime, Rs, Rvprime, spliteps)
    sqrtRs = jnp.sqrt(Rs)
    Ruprime = jnp.matmul(Ruprime, sqrtRs)
    Rvprime = jnp.matmul(sqrtRs, Rvprime)
    done = jnp.abs(Rs/Rs.max() - 1).max() < convergence_eps

    # calculate gilts truncation error
    err = gilt_err(U0, s0, Ruprime, Rvprime)
    if verbose:
        print("Singular value spectrum of final $R^n$ is")
        print(Rs.to_ndarray())
    return Ruprime, Rvprime, done, err, counter

# end of for Gilt.
###############################

###############################
# Different applications of Gilts (or FET) on a square latiice

def applyRp(A,B, Rup, Rvp, Leg = "I", RABs = [1]*6):
    """
    Given a plaquette [A, B, A, B] that looks like
        | (I) |
     ---A-----A---
    (IV)|     |(II)
        |     |
     ---B-----B---
        |(III)|
    and also the leg to be cut. Apply Rup and Rvp on A and B so that
    the leg inside this loop is properly truncated. See Fig.4 of
    Markus's paper for more details.
    For example, if Leg = "I",
    Amod[i,j,k,l] = sum_n A[i,j,n,l] * Rup[n,k]
    Bmod[i,j,k,l] = sum_n B[n,j,k,l] * Rvp[n,i]
    Parameters
    ----------
    A : Four leg tensor A[i,j,k,l]
         j|
       i--A--k.
         l|
    B : Four leg tensor B[i,j,k,l]
        same as A.
    Rup : matrix
        left piece of R'.
    Rvp : matrix
        right piece of R'.
    Leg : str, choose among ("I","II","III","IV")
        the leg to be truncated.

    Returns
    -------
    Amod : Four leg tensor
        with one leg properly truncated.
    Bmod : Four leg tensor
        with one leg properly truncated.

    """

    # Alist = [A, A, B, B]
    # [Arot1, Arot2, _, _], _ = rotateLattice(Alist, Leg)
    # Arot1mod = ncon([Arot1, Rup],[[-1,-2,1,-4],[1,-3]])
    # Arot2mod = ncon([Arot2, Rvp],[[1,-2,-3,-4],[-1,1]])
    # Amodlist = [Arot1mod, Arot2mod, Arot2mod, Arot1mod]
    # revLeg = {"II":"IV", "IV":"II"}
    # Amod = rotateLattice(Amodlist, revLeg[Leg])[0][0]
    # Bmod = rotateLattice(Amodlist, revLeg[Leg])[0][2]
    RA, RB,  RAl, RAr, RBl, RBr = RABs
    if Leg == "II":
        # A[i,j,k,l] × Rup[l,m] → Amod[i,j,k,m]
        Amod = jnp.einsum("ijkl, lm -> ijkm", A, Rup)

        # B[i,j,k,l] × Rvp[m,j] → Bmod[i,m,k,l]
        Bmod = jnp.einsum("ijkl, mj -> imkl", B, Rvp)

        # RA[a,b] × Rup[b,c] → RA[a,c]
        RA = jnp.einsum("ab, bc -> ac", RA, Rup)

        # RB[a,b] × Rvp[m,b] → RB[a,m]
        RB = jnp.einsum("ab, mb -> am", RB, Rvp)

    elif Leg == "IV":
        # A[i,j,k,l] × Rvp[m,l] → Amod[i,j,k,m]
        Amod = jnp.einsum("ijkl, ml -> ijkm", A, Rvp)

        # B[i,j,k,l] × Rup[j,m] → Bmod[i,m,k,l]
        Bmod = jnp.einsum("ijkl, jm -> imkl", B, Rup)

        # RA[a,b] × Rvp[m,b] → RA[a,m]
        RA = jnp.einsum("ab, mb -> am", RA, Rvp)

        # RB[a,b] × Rup[b,m] → RB[a,m]
        RB = jnp.einsum("ab, bm -> am", RB, Rup)

    elif Leg == "I":
        # A[i,j,k,l] × Rup[k,e] × Rvp[f,i] → Amod[j,l,e,f]
        Amod = jnp.einsum("ijkl, ke, fi -> fjel", A, Rup, Rvp)

        Bmod = B * 1.0
        # RAl[a,b] × Rvp[m,b] → RAl[a,m]
        RAl = jnp.einsum("ab, mb -> am", RAl, Rvp)
        # RAr[a,b] × Rup[b,m] → RAr[a,m]
        RAr = jnp.einsum("ab, bm -> am", RAr, Rup)

    elif Leg == "III":
        Amod = A * 1.0
        # B[i,j,k,l] × Rup[i,e] × Rvp[f,k] → Bmod[j,l,e,f]
        Bmod = jnp.einsum("ijkl, ie, fk -> ejfl", B, Rup, Rvp)
        # RBl[a,b] × Rup[b,c] → RBl[a,c]
        RBl = jnp.einsum("ab, bc -> ac", RBl, Rup)
        # RBr[a,b] × Rvp[c,b] → RBr[a,c]
        RBr = jnp.einsum("ab, cb -> ac", RBr, Rvp)
    else:
        raise ValueError("Leg can only be chosen from [II, IV, I, III]" +
                         "in this gilt-hotrg-imp version")
    RABs = [RA, RB, RAl, RAr, RBl, RBr]
    return Amod, Bmod, RABs

def gilt_hotrgplaq(A,B,epsilon = 1e-7, convergence_eps = 5e-3,
                   verbose = True, direction = "v", legcut = 2,
                   RoptVerbose = False, suggestChiAB = [False, 1, 1]):
    """
    Apply gilts on two of four leg. The plaquette looks like
        | (I) |
     ---A-----A---
    (IV)|     |(II)
        |     |
     ---B-----B---
        |(III)|
    and we truncate the leg according to order II -> IV
    Parameters
    ----------
    A : Four leg tensor A[i,j,k,l]
         j|
       i--A--k.
         l|
    B : Four leg tensor
        same as A.
   epsilon : float, optional
        a small number below which we think the singular value is zero.
        The default is 1e-7.
   convergence_eps : float, optional
        difference from identity matrix smaller than which
        we think we get a good approximation. The default is 1e-2.
    verbose : boolean, optional
        print information. The default is True.

    Returns
    -------
    A : Four leg tensor A[i,j,k,l]
         j|
       i--A--k.
         l|
    B : Four leg tensor
        same as A.

    """

    # To consider horizontal direction, simply rotate the whole picture by
    # -90 degress
    if direction == "h":
        A = A.transpose([3,0,1,2])
        B = B.transpose([3,0,1,2])
    # store the original shape before gilts
    org_shape = str(type(A).flatten_shape(A.shape))
    # order of leg name for cutting
    if legcut == 2:
        # ord_leg = ['II','IV']
        ord_leg = ['I','III']
    elif legcut == 4:
        ord_leg = ['II','IV','I','III']
    # dictionary to keep track whether all legs are done.
    done_legs = {i: False for i in ord_leg}
    # total gilt error, which is simply the sum of all truncation errors
    loop_red_err = 0
    # store matrices used for leg truncations
    RABs = [1] * 6

    for leg in itt.cycle(ord_leg):
        Ruprime, Rvprime, done, err, nRecur = cutLeg(A, B, leg, epsilon, convergence_eps, verbose = verbose)
        A,B, RABs = applyRp(A,B,Ruprime, Rvprime, leg, RABs = RABs)
        # ignore whether it is done or not
        done_legs[leg] = True
        loop_red_err += err
        if verbose:
            cur_shapeA = str(type(A).flatten_shape(A.shape))
            cur_shapeB = str(type(B).flatten_shape(B.shape))
            print("Applying Gilt on leg {:s},".format(leg),
                  "Error accumulated = {:.3e}.\n".format(loop_red_err),
                  "shape of A = {}({})\n".format(cur_shapeA, org_shape),
                  "shape of B = {}({})\n".format(cur_shapeB, org_shape),
                  "number of recursions = {:d}.".format(nRecur),
                  "Truncation done? {}".format(done))
        if all(done_legs.values()):
            break

    # rotation indices back for horizontal direction
    if direction == "h":
        A = A.transpose([1,2,3,0])
        B = B.transpose([1,2,3,0])

    return A, B, RABs



if __name__ == "__main__":
    ## Test clients for various functions here
    # from datetime import datetime
    import argparse

    parser = argparse.ArgumentParser("Test gilts functions")
    parser.add_argument("func", type = str, nargs="?",
                        help = "the function to be tested",
                        choices = ["envLeg", "Ropt", "gilt_halfplaq",
                                   "gilt_fullplaq","gilt_trg",
                                   "gilt_iso_fullplaq",
                                   "gilt_hotrgplaq"], default = "gilt_hotrgplaq")
    parser.add_argument("--chi", dest = "chi", type = int,
                    help = "bound dimension (default: 10)",
                    default = 10)
    parser.add_argument("--relT", dest = "relT", type = float,
                    help = "relative temperature to Tc",
                    default = 1.0)
    parser.add_argument("--legcut", dest = "legcut", type = int,
                    help = "number of leg to cut in gilt_hotrgplaq",
                    choices = [2, 4],
                    default = 2)
    parser.add_argument("--gilteps", dest = "gilteps", type = float,
                    help = "Gilt eps",
                    default = 1e-5)
    parser.add_argument("--corechi", dest = "corechi", type = int,
                    help = "bound dimension of core tensor mixed with CDL (default: 1)",
                    default = 1)
    parser.add_argument("--sqrtchi", dest = "sqrtchi", type = int,
                    help = "bound dimension of matrix making up of CDL (default: 2)",
                    default = 2)
    parser.add_argument("--loopred", dest = "loopred", type = str,
                    help = "which loop reduction scheme to use",
                    choices = ["Gilt", "FET"], default = "Gilt")
    args = parser.parse_args()
    print(args.func)
    func = args.func
    chi = args.chi
    relT = args.relT
    legcut = args.legcut
    gilteps = args.gilteps
    corechi = args.corechi
    sqrtchi = args.sqrtchi
    loopred = args.loopred

    # np.random.seed(1)
    cdlT = cdl(PRNGKey(0), sqrtchi, corechi)
    if func == "envLeg":
        import matplotlib.pyplot as plt
        Trand = uniform(PRNGKey(1), (4, 4, 4, 4))
        _, scdl = envLeg([cdlT]*4)
        _, srand = envLeg([Trand]*4)
        plt.figure()
        plt.plot(srand/jnp.linalg.norm(srand),'bx--', label= "random tensor")
        plt.plot(scdl/jnp.linalg.norm(scdl),'kp--',label="CDL tensor")
        plt.yscale("log")
        plt.title("$chi = 4$")
        plt.legend()
        plt.savefig("../envs_new.png",dpi = 300, bbox_inches = 'tight')
        plt.show()
    elif func == "Ropt":
        chi = 4
        U,s = envLeg([cdlT]*4)
        epsilon = 1e-7
        svdeps = 1e-3
        Rprime, counter = Ropt(U,s, chi, epsilon, verbose = True)
        print("# of recursion is {:d}.".format(counter))
        Ruprime, Rs, Rvprime = jnp.linalg.svd(Rprime)
        Ruprime, Rs, Rvprime = svdtruc(Ruprime, Rs, Rvprime, svdeps)
        us = jnp.dot(Ruprime, jnp.sqrt(jnp.diag(Rs)))
        vs = jnp.dot(jnp.sqrt(jnp.diag(Rs)), Rvprime)
        print("singular value spectrum of final $R^n$ is")
        print(Rs)
        print("normalize to 1")
        print(Rs/ Rs[0])
        print("Difference from 1 is ")
        print(Rs/ Rs[0] - 1)
        err = gilt_err(U, s, us, vs)
        print("Gilts truncation error is {:.2e}".format(err))

    elif func == "gilt_hotrgplaq":
        print("Test client of function gilt_iso_fullplaq")
        print("1. Test vertical direction...")
        A, B, RABs = gilt_hotrgplaq(cdlT, cdlT, legcut = legcut)
        print("CDL tensor shape after truncation is")
        print("Shape of A = ")
        print(A.to_ndarray().shape)
        print("Shape of B = ")
        print(B.to_ndarray().shape)
        print("Check whether we successfully keep track of RABs matrices...")
        print("Calculating truncated A and B using RABs matrices...")
        RA, RB, RAl, RAr, RBl, RBr = RABs

        if legcut == 4:
            Acheck = jnp.einsum("abcd,de,af,cg->fbge", cdlT, RA, RAl, RAr)
            Bcheck = jnp.einsum("abcd,be,af,cg->fegd", cdlT, RB, RBl, RBr)
        elif legcut == 2:
            Acheck = jnp.einsum("abcd,af,cg->fbgd", cdlT, RAl, RAr)
            Bcheck = jnp.einsum("abcd,af,cg->fbgd", cdlT, RBl, RBr)

        print("Are the result consistent? ")
        print("Check A tensor...")
        print(A.allclose(Acheck))
        print("Check B tensor...")
        print(B.allclose(Bcheck))
        print("Vertical direction test finished! ")

        print("2. Test horizontal direction...")
        A, B, RABs = gilt_hotrgplaq(cdlT, cdlT, direction = "h", legcut = legcut, loop_red_scheme = loopred)
        print("CDL tensor shape after truncation is")
        print("Shape of A = ")
        print(A.to_ndarray().shape)
        print("Shape of B = ")
        print(B.to_ndarray().shape)
        print("Check whether we successfully keep track of RABs matrices...")
        print("Calculating truncated A and B using RABs matrices...")
        RA, RB, RAl, RAr, RBl, RBr = RABs

        if legcut == 4:
            Acheck = ncon([cdlT, RA, RAl, RAr],[[-1, 3, 1, 2],[1,-3], [2, -4], [3, -2]])
            Bcheck = ncon([cdlT, RB, RBl, RBr],[[1, 3, -3, 2],[1,-1], [2, -4], [3, -2]])
        elif legcut == 2:
            # Acheck = ncon([cdlT, RA],[[-1, -2, 1, -4],[1,-3]])
            # Bcheck = ncon([cdlT, RB],[[1, -2, -3, -4],[1,-1]])
            Acheck = ncon([cdlT, RAl, RAr],[[-1, 3, -3, 2], [2, -4], [3, -2]])
            Bcheck = ncon([cdlT, RBl, RBr],[[-1, 3, -3, 2], [2, -4], [3, -2]])

        print("Are the result consistent? ")
        print("Check A tensor...")
        print(A.allclose(Acheck))
        print("Check B tensor...")
        print(B.allclose(Bcheck))
        print("Horizontal direction test finished! ")
    else:
        raise ValueError("{:s} is not supported".format(func) +
                         " in this simplified gilt file")