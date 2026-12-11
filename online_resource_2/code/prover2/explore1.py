import os
import sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from multiprocessing import Pool


def job(a):
    n, r, k, seed = a
    t0 = time.time()
    Ft, T = setup(n, r, seed)
    F = raw_converge(T, n, r, k, seed)
    if F is None:
        return dict(r=r, k=k, seed=seed, conv=False)
    U = to_unit_basis(F, Ft)
    Tc = unit(r)
    U, pres = polish(U, Tc)
    bl, blist, terms = blocks(U)
    rho, kd, res, gap, smin = clean_test(U, Tc)
    worst = {t: max(row[i][1] for row in res) for i, t in enumerate([x[0] for x in res[0]])}
    return dict(r=r, k=k, seed=seed, conv=True, polish_res=pres, kr=kr_ranks(*U), blocks=sorted(bl),
                rankJ=rho, kerdim=kd, gap=gap, smin=smin, clean_worst={str(t): v for t, v in worst.items()},
                allok=all(x[3] for row in res for x in row), sec=round(time.time()-t0, 1))


if __name__ == "__main__":
    combos = [(3, 4), (3, 5), (3, 6), (3, 7), (3, 9), (4, 5), (4, 6), (4, 7), (4, 8), (4, 12), (5, 6), (5, 7), (5, 10)]
    jobs = [(int(sys.argv[2]), r, k, s) for (r, k) in combos for s in range(int(sys.argv[3]))]
    with Pool(8) as p, open(sys.argv[1], 'w') as f:
        for x in p.imap_unordered(job, jobs):
            f.write(json.dumps(x)+"\n")
            f.flush()
            print(x['r'], x['k'], x['seed'], x.get('blocks'), x.get('rankJ'), x.get('kerdim'), 'gap %.1e smin %.1e' % (x.get('gap', 0), x.get('smin', 0)),
                  {a: '%.1e' % b for a, b in x.get('clean_worst', {}).items()}, x.get('allok'), x.get('sec'), flush=True)
