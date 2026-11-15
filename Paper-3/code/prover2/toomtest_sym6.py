import os
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *


def ratio_cv(A, B, rows):
    """Toom test: for Toom structure (A,B evaluation modes) (B_bj/B_aj)/(A_bj/A_aj) is constant in j."""
    worst = 0.0
    for ia in range(len(rows)):
        for ib in range(ia+1, len(rows)):
            a, b = rows[ia], rows[ib]
            rho = (B[b]/B[a])/(A[b]/A[a])
            worst = max(worst, float(np.std(rho)/np.abs(np.mean(rho))))
    return worst


print('--- Toom test on ALS limits (unit basis, per irreducible block) ---')
for (r, k, seeds) in [(3, 5, range(6)), (4, 6, range(6)), (5, 7, range(4)), (4, 7, range(6))]:
    for seed in seeds:
        n = 12; Ft, T = setup(n, r, seed); F = raw_converge(T, n, r, k, seed)
        if F is None:
            continue
        U = to_unit_basis(F, Ft); U, _ = polish(U, unit(r))
        bl, blist, terms = blocks(U)
        for b in blist:
            tj = terms[tuple(b)]
            if len(b) >= 3 and len(tj) == 2*len(b)-1:
                Xb, Yb, Zb = [M[np.ix_(b, tj)] for M in U]
                print((r, k, seed), 'block', (len(b), len(tj)),
                      'cv(Y,Z)=%.1e cv(X,Z)=%.1e cv(X,Y)=%.1e' % (ratio_cv(Yb, Zb, list(range(len(b)))),
                                                                ratio_cv(Xb, Zb, list(range(len(b)))),
                                                                ratio_cv(Xb, Yb, list(range(len(b))))))

print('--- symmetric6 (prover counterexample): nearby exact points ---')
V = np.array([[2, 2, -1, 2, 3, 5], [1, 2, -1, 3, 4, 7], [0, 1, 1, 1, 2, 3]], float)
d = np.array([1, -1, 1, 6, 3, -1], float)
U0 = [V*d[None, :], V.copy(), V.copy()]
Tc = 3*unit(3)
print('residual at p*:', np.linalg.norm(phi(*U0)-Tc), ' rank J at p*:', gaprank(np.linalg.svd(Jfull(*U0), compute_uv=False))[0])
rng = np.random.default_rng(5)
for eps in (1e-2, 1e-3, 1e-4):
    out = []
    for trial in range(5):
        v0 = vec(U0); v = v0 + eps*np.linalg.norm(v0)*rng.standard_normal(v0.size)/np.sqrt(v0.size)
        for it in range(100):
            Fs = unvec(v, 3, 6); R = (phi(*Fs)-Tc).ravel()
            if np.linalg.norm(R) < 1e-14:
                break
            v = v-np.linalg.lstsq(Jfull(*Fs), R, rcond=1e-12)[0]
        Fs = unvec(v, 3, 6)
        s = np.linalg.svd(Jfull(*Fs), compute_uv=False)
        out.append((gaprank(s)[0], '%.1e' % np.linalg.norm(phi(*Fs)-Tc), '%.1e' % (np.linalg.norm(v-v0)/np.linalg.norm(v0)), '%.1e' % (s[-1]/s[0]), '%.2f' % min(kr_ranks(*Fs))))
    print('eps', eps, '(rankJ, residual, rel.dist, sigma_min/sigma_max, min KR cond):', out)
