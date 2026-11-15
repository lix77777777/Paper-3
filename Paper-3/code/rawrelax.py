import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, time
from multiprocessing import Pool
import p3_als as P, jac
def krmin(F):
    X,Y,Z=F; s=[np.linalg.svd(K,compute_uv=False) for K in (jac.kr(Y,Z),jac.kr(X,Z),jac.kr(X,Y))]
    return float(min(v[-1]/v[0] for v in s))
def run(a):
    n,r,k,seed,w,maxit=a
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT2=float(np.sum(T*T))
    irng=np.random.default_rng([77,3,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    ith=itf=None; t0=time.time(); ef=eh=1.0
    for t in range(1,maxit+1):
        outs=[P.solve(T,F,m) for m in range(3)]
        eh=min(P.resid(S,M,G,nT2) for S,M,G in outs)
        S0,M0,G0=outs[0]; ef=P.resid(F[0],M0,G0,nT2)   # full iterate residual
        if ith is None and eh<=1e-6: ith=t
        if ef<=1e-6: itf=t; break
        F=[(1-w)*Fm+w*S for Fm,(S,_,_) in zip(F,outs)]
        if not all(np.all(np.isfinite(x)) for x in F): break
    return dict(n=n,r=r,k=k,seed=seed,w=w,succ_half=ith is not None,it_half=ith,succ_full=itf is not None,it_full=itf,
                ef=float(ef),krmin=krmin(F) if all(np.all(np.isfinite(x)) for x in F) else None,
                maxnorm=float(max(np.abs(x).max() for x in F)),T=t,sec=round(time.time()-t0,1))
if __name__=="__main__":
    jobs=[]
    for r in (4,6,8):
        for k in sorted({r,r+1,r+2,r+4,2*r}):
            for s in range(40): jobs.append((24,r,k,s,0.5,5000))
    for w in (0.6,0.75,0.9):
        for r in (4,6):
            for k in (r+2,2*r):
                for s in range(40): jobs.append((24,r,k,s,w,5000))
    rng=np.random.default_rng(1); jobs=[jobs[i] for i in rng.permutation(len(jobs))]
    with Pool(6) as p, open(sys.argv[1],"w") as f:
        for x in p.imap_unordered(run,jobs): f.write(json.dumps(x)+"\n"); f.flush()
