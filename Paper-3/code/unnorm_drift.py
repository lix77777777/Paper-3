# Exploratory: unnormalized parallel ALS (Gram solves) from the initialization of the main runs, n=24, k=r+1, seeds 0-19.
# Records the first round at which some column norm leaves [1e-8,1e8], and the best explicit half-update residual before it.
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, p3_als as P, explicit_check as E
res=[]
for r in (4,6,8):
    for seed in range(20):
        n=24;k=r+1
        rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth('G',3,n,r,rng); nT=np.linalg.norm(T)
        irng=np.random.default_rng([77,3,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
        first=None; emin=np.inf
        for t in range(1,51):
            outs=[P.solve(T,F,m) for m in range(3)]
            emin=min(emin,E.expl(T,F,outs,nT)); F=[o[0] for o in outs]
            nr=np.concatenate([np.linalg.norm(x,axis=0) for x in F])
            if nr.max()>1e8 or nr.min()<1e-8: first=t; break
        res.append(dict(r=r,seed=seed,first=first,emin=float(emin)))
json.dump(res,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','unnorm_drift.json'),'w'))
fs=[x['first'] for x in res]; print('runs',len(res),'first round out of [1e-8,1e8]: min',min(f for f in fs if f),'max',max(f for f in fs if f),'never within 50:',sum(f is None for f in fs),'min H before: %.2e'%min(x['emin'] for x in res))
