import os
"""Target B checks: (1) D hf_w(q*) via finite differences vs spectrum of (I - w M*M)|_Q;
(2) lambda_max(M*M|_Q) = 3 for k>r, <3 for k=r; (3) nonlinear behaviour of hf_w from 1e-6 perturbations;
(4) monotonicity of the Lyapunov function Ghat(q) = 0.5*||T - Pi_{P(q)} T||^2 along hf_w (w<2/3)."""
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from multiprocessing import Pool


def N(F):
    return [M/np.linalg.norm(M, axis=0) for M in F]


def g(T, F):
    return [P.solve(T, F, m)[0] for m in range(3)]


def hf(T, q, w):
    return N([(1-w)*a+w*b for a, b in zip(q, N(g(T, q)))])


def orth(A, tol=1e-10):
    u, s, _ = np.linalg.svd(A, full_matrices=False)
    return u[:, s > tol*s[0]]


def MstarM_Q(F):
    X, Y, Z = F
    n, k = X.shape
    Js = Jblocks(X, Y, Z)
    taus = np.stack([np.einsum('i,j,k->ijk', X[:, j], Y[:, j], Z[:, j]).ravel() for j in range(k)], 1)
    Pb = orth(taus)
    Us = []
    for Jm in Js:
        S = orth(Jm)
        S = S - Pb @ (Pb.T @ S)
        Us.append(orth(S))
    W = np.concatenate(Us, 1)
    return np.linalg.eigvalsh(W.T @ W), [u.shape[1] for u in Us]


def tangent_basis(q):
    """orthonormal basis of T_q Sigma (columnwise orthogonal complements)."""
    n, k = q[0].shape
    B = []
    for m in range(3):
        for j in range(k):
            v = q[m][:, j]
            Pp = np.eye(n)-np.outer(v, v)
            u = orth(Pp)
            for c in range(u.shape[1]):
                E = [np.zeros((n, k)) for _ in range(3)]
                E[m][:, j] = u[:, c]
                B.append(vec(E))
    return np.array(B).T


def Ghat(T, q):
    X, Y, Z = q
    k = X.shape[1]
    taus = np.stack([np.einsum('i,j,k->ijk', X[:, j], Y[:, j], Z[:, j]).ravel() for j in range(k)], 1)
    lam = np.linalg.lstsq(taus, T.ravel(), rcond=None)[0]
    return 0.5*float(np.sum((T.ravel()-taus@lam)**2))


def job(a):
    n, r, k, seed = a
    Ft, T = setup(n, r, seed)
    F = raw_converge(T, n, r, k, seed, tol=1e-14)
    if F is None:
        return dict(r=r, k=k, seed=seed, conv=False)
    lam, Qdims = MstarM_Q(F)
    q = N(F)
    out = dict(n=n, r=r, k=k, seed=seed, conv=True, lmax=float(lam[-1]), lmin=float(lam[0]),
               lpos_min=float(lam[lam > 1e-9][0]), nzero=int(np.sum(lam < 1e-9)), Qdim=int(len(lam)))
    # finite-difference Jacobian of hf_w on T_q Sigma
    w = 0.5
    Bm = tangent_basis(q)
    h = 1e-6
    cols = []
    for c in range(Bm.shape[1]):
        d = unvec(Bm[:, c], n, k)
        qp = N([a+h*b for a, b in zip(q, d)]); qm = N([a-h*b for a, b in zip(q, d)])
        cols.append((vec(hf(T, qp, w))-vec(hf(T, qm, w)))/(2*h))
    Dh = Bm.T @ np.array(cols).T
    ev = np.sort(np.linalg.eigvals(Dh).real)
    pred = np.sort(1-w*lam)
    out['fd_vs_pred_maxdiff'] = float(np.max(np.abs(ev-pred)))
    out['fd_imag_max'] = float(np.max(np.abs(np.linalg.eigvals(Dh).imag)))
    # nonlinear runs from perturbation
    rng = np.random.default_rng(seed)
    for w in (0.5, 0.6, 0.65, 0.7):
        qq = N([M+1e-6*rng.standard_normal(M.shape) for M in q])
        G0 = Ghat(T, qq); hist = [G0]; mono = True
        for t in range(3000):
            qn = hf(T, qq, w)
            Gn = Ghat(T, qn)
            if w < 2/3 and Gn > hist[-1]*(1+1e-9)+1e-30:
                mono = False
            hist.append(Gn); qq = qn
            if Gn < 1e-30 or not np.isfinite(Gn) or Gn > 1e-2:
                break
        h_ = np.array(hist)
        idx = np.where((h_ < 1e-14) & (h_ > 1e-26))[0]
        emp = float(np.exp(np.polyfit(idx, np.log(h_[idx]), 1)[0]/2)) if len(idx) > 5 else None
        lpos = lam[lam > 1e-9]
        pred_rate = float(np.max(np.abs(1-w*lpos)))
        out['w%.2f' % w] = dict(final=float(h_[-1]), steps=len(h_)-1, monotone=mono, emp_rate=emp, pred_rate=pred_rate)
    return out


if __name__ == "__main__":
    combos = [(4, 4), (4, 5), (4, 6), (4, 8), (5, 5), (5, 6), (5, 7)]
    jobs = [(8, r, k, s) for (r, k) in combos for s in range(3)]
    with Pool(8) as p, open(sys.argv[1], 'w') as f:
        for x in p.imap_unordered(job, jobs):
            f.write(json.dumps(x)+"\n"); f.flush()
            print(json.dumps(x), flush=True)
