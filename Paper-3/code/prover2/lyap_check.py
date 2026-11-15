import os
"""Where does Ghat increase along hf_w? Record (Ghat level, relative increase) for every increase."""
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from targetB import *


def Ghat_precise(T, q):
    # residual via QR (more accurate than normal equations)
    X, Y, Z = q
    k = X.shape[1]
    taus = np.stack([np.einsum('i,j,k->ijk', X[:, j], Y[:, j], Z[:, j]).ravel() for j in range(k)], 1)
    Qm, _ = np.linalg.qr(taus)
    res = T.ravel()-Qm @ (Qm.T @ T.ravel())
    return 0.5*float(res @ res)


def job(a):
    n, r, k, seed = a
    Ft, T = setup(n, r, seed)
    F = raw_converge(T, n, r, k, seed, tol=1e-14)
    if F is None:
        return None
    q0 = N(F)
    rng = np.random.default_rng(seed)
    out = dict(r=r, k=k, seed=seed)
    for w in (0.5, 0.6, 0.65):
        for eps in (1e-6, 1e-3, 3e-2):
            qq = N([M+eps*rng.standard_normal(M.shape) for M in q0])
            G = Ghat_precise(T, qq); worst = 0.0; level = None; conv = False
            for t in range(4000):
                qn = hf(T, qq, w); Gn = Ghat_precise(T, qn)
                if Gn > G and G > 1e-24:
                    rel = (Gn-G)/G
                    if rel > worst:
                        worst, level = rel, G
                qq, G = qn, Gn
                if G < 1e-28:
                    conv = True; break
                if not np.isfinite(G) or G > 1:
                    break
            out['w%.2f_eps%.0e' % (w, eps)] = dict(conv=conv, final=G, worst_rel_incr=worst, at_level=level)
    return out


if __name__ == "__main__":
    jobs = [(8, r, k, s) for (r, k) in [(4, 4), (4, 5), (4, 6), (5, 7), (4, 8)] for s in range(3)]
    with Pool(8) as p:
        for x in p.imap_unordered(job, jobs):
            print(json.dumps(x), flush=True)
