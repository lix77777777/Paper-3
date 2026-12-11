import os
"""Finite-difference check of Theorem 3.3 for the normalized parallel map f (= hf_w with w=1):
eigenvalues of the FD Jacobian of f on T_q Sigma vs 1 - spec(M*M|_Q); multiplicity of -2 vs both lower bounds."""
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from targetB import *
def job(a):
    n, r, k, seed = a
    Ft, T = setup(n, r, seed)
    F = raw_converge(T, n, r, k, seed, tol=1e-14)
    if F is None: return dict(n=n, r=r, k=k, seed=seed, conv=False)
    lam, _ = MstarM_Q(F); q = N(F)
    Bm = tangent_basis(q); h = 1e-6; cols = []
    for c in range(Bm.shape[1]):
        d = unvec(Bm[:, c], n, k)
        qp = N([a+h*b for a, b in zip(q, d)]); qm = N([a-h*b for a, b in zip(q, d)])
        cols.append((vec(hf(T, qp, 1.0))-vec(hf(T, qm, 1.0)))/(2*h))
    Dh = Bm.T @ np.array(cols).T
    evc = np.linalg.eigvals(Dh); ev = np.sort(evc.real); pred = np.sort(1-lam)
    taus = np.stack([np.einsum('i,j,k->ijk', *[M[:, j] for M in F]).ravel() for j in range(k)], 1)
    tt = np.stack([np.einsum('i,j,k->ijk', *[M[:, i] for M in Ft]).ravel() for i in range(r)], 1)
    sv = np.linalg.svd(np.concatenate([taus/np.linalg.norm(taus, axis=0), tt/np.linalg.norm(tt, axis=0)], 1), compute_uv=False)
    dimPD = k+r-int(np.sum(sv > 1e-8*sv[0]))
    return dict(n=n, r=r, k=k, seed=seed, conv=True, maxdiff=float(np.max(np.abs(ev-pred))), imag=float(np.max(np.abs(evc.imag))),
                m_fd=int(np.sum(np.abs(ev+2) < 1e-4)), m_theory=int(np.sum(np.abs(lam-3) < 1e-8)),
                b1=r-dimPD, b2=(3*r-1)*k-2*r**3, rho_fd=float(np.max(np.abs(evc))))
if __name__ == "__main__":
    combos = [(3, 3), (3, 4), (3, 5), (3, 6), (4, 4), (4, 5), (4, 6), (4, 8), (5, 6), (5, 7)]
    jobs = [(8, r, k, s) for (r, k) in combos for s in range(3)]
    with Pool(6) as p, open(sys.argv[1], 'w') as f:
        for x in p.imap_unordered(job, jobs): f.write(json.dumps(x)+"\n"); f.flush()
