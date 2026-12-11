# Diagnostic rerun of the 40 square-width runs of Fig. 1 (budget.py, k=r^2, r in {3,4}, seeds 0-19,
# n=24, 3000 updates, identical seeds and solver). In addition to H and W it records, over updates
# 2001-3000, how far the refitted reconstruction moves in one and in two updates:
#   d1(t) = ||Phat_{t+1}-Phat_t||/||T||,  d2(t) = ||Phat_{t+2}-Phat_t||/||T||,
# where Phat_t is the least-squares projection of T onto the span of the k current unit terms
# (so ||T-Phat_t||/||T|| = W(t)). A period-two orbit would give d2 << d1.
# med_W_even/med_W_odd: median W over even/odd update counts t in 2001-3000.
# Usage: python3 fig1_period2.py CODE_DIR OUT.jsonl NPROC   (CODE_DIR = code/ of Online Resource 2)
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.abspath(sys.argv[1]))
import numpy as np, json, time
from multiprocessing import Pool
from validate import P, Nrm, half_explicit

def fit(T, F):
    q = Nrm(F); A = np.einsum('ia,ja,ka->ijka', *q).reshape(-1, q[0].shape[1])
    lam = np.linalg.lstsq(A, T.ravel(), rcond=1e-12)[0]; return A @ lam

def run(a):
    r, seed, maxit = a; n = 24; k = r * r
    rng = np.random.default_rng([4242, 1, 3, n, r, seed]); T = P.truth("G", 3, n, r, rng); nT = np.linalg.norm(T)
    irng = np.random.default_rng([77, 3, n, r, k, seed]); F = [irng.standard_normal((n, k)) for _ in range(3)]
    hist = []; fits = []; d1 = []; d2 = []; Ws = []; t0 = time.time()
    for t in range(1, maxit + 1):
        ph = fit(T, F); eW = np.linalg.norm(ph - T.ravel()) / nT
        if t <= 5 or t % 100 == 0:
            hist.append((t, float(half_explicit(T, F, nT)), float(eW)))
        if t > 2000:
            Ws.append(float(eW)); fits.append(ph)
            if len(fits) >= 2: d1.append(float(np.linalg.norm(fits[-1] - fits[-2]) / nT))
            if len(fits) >= 3: d2.append(float(np.linalg.norm(fits[-1] - fits[-3]) / nT)); fits.pop(0)
        outs = [P.solve(T, F, m) for m in range(3)]
        F = Nrm([o[0] for o in outs])
        if not all(np.all(np.isfinite(x)) for x in F): break
    d1 = np.array(d1); d2 = np.array(d2)
    return dict(r=r, k=k, seed=seed, T=t, hist=hist,
                med_d1=float(np.median(d1)), med_d2=float(np.median(d2)),
                med_ratio=float(np.median(d2 / np.maximum(d1[:len(d2)], 1e-300))),
                med_d2_first=float(np.median(d2[:len(d2) // 2])), med_d2_second=float(np.median(d2[len(d2) // 2:])),
                med_W_even=float(np.median(Ws[1::2])), med_W_odd=float(np.median(Ws[0::2])),
                W_min=float(min(Ws)), W_max=float(max(Ws)), sec=round(time.time() - t0, 1))

if __name__ == "__main__":
    jobs = [(r, s, 3000) for r in (3, 4) for s in range(20)]
    with Pool(int(sys.argv[3])) as p, open(sys.argv[2], 'w') as f:
        for x in p.imap_unordered(run, jobs, chunksize=1): f.write(json.dumps(x) + "\n"); f.flush()
