import os; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, json, sys, time
from multiprocessing import Pool
import p3_als as P
def bal(F):
    nr=[np.maximum(np.linalg.norm(M,axis=0),1e-300) for M in F]; g=np.prod(nr,axis=0)**(1/len(F))
    return [M/m*g for M,m in zip(F,nr)]
def run(a):
    n,r,k,seed,w,maxit=a
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT2=float(np.sum(T*T))
    irng=np.random.default_rng([77,3,n,r,k,seed]); F=bal([irng.standard_normal((n,k)) for _ in range(3)])
    it=None; best=1
    for t in range(1,maxit+1):
        outs=[P.solve(T,F,m) for m in range(3)]
        e=min(P.resid(S,M,G,nT2) for S,M,G in outs); best=min(best,e)
        if e<=1e-6: it=t; break
        G=bal([S for S,_,_ in outs])
        # align gauge sign/scale of candidate with current before mixing: balanced both
        F=bal([(1-w)*Fm+w*Gm for Fm,Gm in zip(F,G)])
        if not np.all(np.isfinite(F[0])): break
    return dict(n=n,r=r,k=k,seed=seed,w=w,succ=it is not None,it=it,best=float(best))
if __name__=="__main__":
    jobs=[]
    for r in (4,6,8):
        for k in (r+1,r+2,r+4,2*r):
            for s in range(20): jobs.append((24,r,k,s,0.5,3000))
        for k in (r+2,2*r):
            for s in range(20): jobs.append((24,r,k,s,0.8,3000))
    with Pool(5) as p, open(sys.argv[1],"w") as f:
        for x in p.imap_unordered(run,jobs): f.write(json.dumps(x)+"\n"); f.flush()
