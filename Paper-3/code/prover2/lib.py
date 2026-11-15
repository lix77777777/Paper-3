import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import p3_als as P


def phi(X, Y, Z):
    return np.einsum('ia,ja,ka->ijk', X, Y, Z)


def unit(r):
    T = np.zeros((r, r, r))
    for i in range(r):
        T[i, i, i] = 1.0
    return T


def Jblocks(X, Y, Z):
    n, k = X.shape
    I = np.eye(n)
    J1 = np.einsum('ip,ja,ka->ijkpa', I, Y, Z).reshape(n**3, n*k)
    J2 = np.einsum('ia,jp,ka->ijkpa', X, I, Z).reshape(n**3, n*k)
    J3 = np.einsum('ia,ja,kp->ijkpa', X, Y, I).reshape(n**3, n*k)
    return J1, J2, J3


def Jfull(X, Y, Z):
    return np.concatenate(Jblocks(X, Y, Z), 1)


def vec(F):
    return np.concatenate([M.ravel() for M in F])


def unvec(v, n, k):
    return [m.reshape(n, k) for m in np.split(v, 3)]


def numrank(A, tol=1e-9):
    s = np.linalg.svd(A, compute_uv=False)
    return int(np.sum(s > tol*s[0])), s


def gaprank(s, tol=1e-10):
    """rank = #(s/s0 > tol); also return the gap ratio s[rank-1]/s[rank] (inf if full rank)."""
    s = np.asarray(s)/s[0]
    rk = int(np.sum(s > tol))
    gap = float(s[rk-1]/max(s[rk], 1e-300)) if rk < len(s) else float('inf')
    return rk, gap


def D2(X, Y, Z, h, g):
    n, k = X.shape
    hx, hy, hz = unvec(h, n, k)
    gx, gy, gz = unvec(g, n, k)
    e = lambda a, b, c: np.einsum('ia,ja,ka->ijk', a, b, c)
    return (e(hx, gy, Z)+e(gx, hy, Z)+e(hx, Y, gz)+e(gx, Y, hz)+e(X, hy, gz)+e(X, gy, hz))


# ---------- ALS limits (same protocol as n125.py) ----------
def setup(n, r, seed):
    rng = np.random.default_rng([4242, 1, 3, n, r, seed])
    Ft = [rng.standard_normal((n, r))/np.sqrt(n) for _ in range(3)]
    return Ft, np.einsum('iz,jz,kz->ijk', *Ft)


def raw_converge(T, n, r, k, seed, w=0.5, maxit=20000, tol=1e-13):
    irng = np.random.default_rng([77, 3, n, r, k, seed])
    F = [irng.standard_normal((n, k)) for _ in range(3)]
    nT = np.linalg.norm(T)
    for t in range(maxit):
        G = [P.solve(T, F, m)[0] for m in range(3)]
        F = [(1-w)*a+w*b for a, b in zip(F, G)]
        if t % 10 == 0 and np.linalg.norm(phi(*F)-T) < tol*nT:
            return F
    return None


def to_unit_basis(F, Ft):
    """Project limit onto the true ranges and change basis so that T becomes the unit tensor."""
    out = []
    for M, A in zip(F, Ft):
        Q, _ = np.linalg.qr(A)
        Ac = Q.T @ A           # r x r invertible
        out.append(np.linalg.solve(Ac, Q.T @ M))
    return out


def polish(U, Tc, it=20):
    """Newton (min-norm) polish onto Phi=Tc using full J pseudo-inverse with gap rank."""
    r, k = U[0].shape
    v = vec(U)
    for _ in range(it):
        Fs = unvec(v, r, k)
        R = (phi(*Fs)-Tc).ravel()
        if np.linalg.norm(R) < 1e-15:
            break
        Jm = Jfull(*Fs)
        v = v - np.linalg.lstsq(Jm, R, rcond=1e-10)[0]
    return unvec(v, r, k), float(np.linalg.norm(phi(*unvec(v, r, k))-Tc))


def kr_ranks(X, Y, Z):
    from numpy.linalg import matrix_rank
    kr = lambda A, B: np.einsum('ia,ja->ija', A, B).reshape(-1, A.shape[1])
    Ks = [kr(Y, Z), kr(X, Z), kr(X, Y)]
    out = []
    for K in Ks:
        s = np.linalg.svd(K, compute_uv=False)
        out.append(float(s[-1]/s[0]))
    return out


def blocks(U, tol=1e-8):
    """Finest coordinate partition making the decomposition a direct sum (unit basis)."""
    X, Y, Z = U
    r, k = X.shape
    parent = list(range(r))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    supp = []
    for j in range(k):
        s = set()
        for M in (X, Y, Z):
            c = M[:, j]
            s |= set(np.where(np.abs(c) > tol*np.linalg.norm(c))[0].tolist())
        supp.append(sorted(s))
        for a in s:
            parent[find(a)] = find(min(s))
    comp = {}
    for i in range(r):
        comp.setdefault(find(i), []).append(i)
    blist = list(comp.values())
    terms = {tuple(b): [j for j in range(k) if supp[j] and set(supp[j]) <= set(b)] for b in blist}
    return [(len(b), len(terms[tuple(b)])) for b in blist], blist, terms


# ---------- all-order cleanness test ----------
def clean_test(U, Tc, ts=(1e-1, 3e-2, 1e-2, 3e-3), nh=4, seed=0, rank=None):
    """Sample the manifold Zc = {q: Pi_{Ran J_p}(Phi(q)-Tc)=0} along random kernel directions h,
    return the full residual |Phi(q)-Tc| (which is the component in (Ran J_p)^perp)."""
    r, k = U[0].shape
    p = vec(U)
    Jm = Jfull(*U)
    u, s, vt = np.linalg.svd(Jm)
    rho, gap = gaprank(s)
    if rank is not None:
        rho = rank
    Ur = u[:, :rho]
    K = vt[rho:].T
    rng = np.random.default_rng(seed)
    scale = np.linalg.norm(p)
    res = []
    for _ in range(nh):
        c = rng.standard_normal(K.shape[1])
        h = K @ c
        h /= np.linalg.norm(h)
        row = []
        for t in ts:
            q = p + t*scale*h
            ok = False
            for it in range(60):
                Fs = unvec(q, r, k)
                R = (phi(*Fs)-Tc).ravel()
                g = Ur.T @ R
                if np.linalg.norm(g) < 1e-14*max(1.0, np.linalg.norm(Tc)):
                    ok = True
                    break
                A = Ur.T @ Jfull(*Fs)
                q = q - np.linalg.lstsq(A, g, rcond=None)[0]
            Fs = unvec(q, r, k)
            full = float(np.linalg.norm(phi(*Fs)-Tc))
            row.append((t, full, float(np.linalg.norm(q-p)/scale), ok))
        res.append(row)
    return rho, Jm.shape[1]-rho, res, gap, float(s[rho-1]/s[0])
