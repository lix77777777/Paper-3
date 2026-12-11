# Exploratory (post hoc): explicit-residual confirmation of raw relaxed full-iterate successes (rawrelax.py, w=1/2, 40 seeds).
import os; os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from multiprocessing import Pool
import p3_als as P
def run(a):
    n,r,k,seed,w,maxit=a
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT2=float(np.sum(T*T)); nT=np.sqrt(nT2)
    irng=np.random.default_rng([77,3,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    itf=None; ex=None
    for t in range(1,maxit+1):
        outs=[P.solve(T,F,m) for m in range(3)]
        S0,M0,G0=outs[0]; ef=P.resid(F[0],M0,G0,nT2)
        if ef<=1e-6: itf=t; ex=float(np.linalg.norm(P.truth_recon(F)-T)/nT); break
        F=[(1-w)*Fm+w*S for Fm,(S,_,_) in zip(F,outs)]
        if not all(np.all(np.isfinite(x)) for x in F): break
    return dict(r=r,k=k,seed=seed,w=w,succ=itf is not None,it=itf,explicit=ex)
if __name__=="__main__":
    jobs=[(24,r,k,s,0.5,5000) for r in (4,6,8) for k in sorted({r,r+1,r+2,r+4,2*r}) for s in range(40)]
    with Pool(4) as p, open(sys.argv[1],'w') as f:
        for x in p.imap_unordered(run,jobs,chunksize=1): f.write(json.dumps(x)+"\n"); f.flush()
