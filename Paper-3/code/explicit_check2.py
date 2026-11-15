# Exploratory (post hoc): explicit-residual confirmation of the remaining normal-equation counts:
#  part D: random-initialization runs of the normalized relaxed map (n125.py task N5, w=1/2, 40 seeds);
#  part E: robustness runs of p3_als.py (order four, noise, ill-conditioned weights).
# Same tensors, initializations and stopping rules; at the flagged round, the explicit residual of the same half-update.
import os; os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, time
from multiprocessing import Pool
import p3_als as P
def Nn(F): return [M/np.maximum(np.linalg.norm(M,axis=0),1e-300) for M in F]
def expl_half(T,F,outs,m):
    Fx=list(F); Fx[m]=outs[m][0]; return float(np.linalg.norm(P.truth_recon(Fx)-T)/np.linalg.norm(T))
def runD(a):
    r,k,seed,w=a; n=24
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT2=float(np.sum(T*T))
    irng=np.random.default_rng([77,3,n,r,k,seed]); q=Nn([irng.standard_normal((n,k)) for _ in range(3)]); it=None; ex=None
    for t in range(1,5001):
        outs=[P.solve(T,q,m) for m in range(3)]
        es=[P.resid(S,M,G,nT2) for S,M,G in outs]; e=min(es)
        if e<=1e-6: it=t; ex=expl_half(T,q,outs,int(np.argmin(es))); break
        q=Nn([(1-w)*a_+w*b_ for a_,b_ in zip(q,Nn([o[0] for o in outs]))])
    return dict(part='D',r=r,k=k,seed=seed,succ=it is not None,it=it,explicit=ex)
def runE(a):
    fam,d,n,r,k,seed,alg,maxit,sigma,tol=a
    rng=np.random.default_rng([4242,{"G":1,"W100":2}[fam],d,n,r,seed]); T=P.truth(fam,d,n,r,rng)
    if sigma>0:
        N=rng.standard_normal(T.shape); T=T+sigma*np.linalg.norm(T)*N/np.linalg.norm(N)
    nT2=float(np.sum(T*T))
    irng=np.random.default_rng([77,d,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(d)]
    best=np.inf; lastimp=0; it=None; ex=None
    for t in range(1,maxit+1):
        outs=[P.solve(T,F,m) for m in range(d)]
        es=[P.resid(S,M,G,nT2) for (S,M,G) in outs]; e=min(es)
        if e<=tol: ex=expl_half(T,F,outs,int(np.argmin(es)))
        F=[S/np.maximum(np.linalg.norm(S,axis=0),1e-300) for (S,_,_) in outs]
        if not np.isfinite(e): break
        if e<best*(1-1e-3): best=e; lastimp=t
        elif e<best: best=e
        if e<=tol: it=t; break
        if t-lastimp>1000: break
    return dict(part='E',fam=fam,d=d,n=n,r=r,k=k,seed=seed,sigma=sigma,tol=tol,succ=it is not None,it=it,explicit=ex)
def _call(j):
    try: return j[0](j[1])
    except Exception as e: return dict(part='ERR',args=list(j[1]),err=repr(e))
if __name__=="__main__":
    jobs=[]
    for r in (4,6):
        for k in (r,r+1,r+2,2*r):
            for s in range(40): jobs.append((runD,(r,k,s,0.5)))
    for r in (2,3):
        for k in sorted({r,r+1,r+2,2*r,r**3-1,r**3}):
            for s in range(20): jobs.append((runE,("G",4,10,r,k,s,"par",3000,0.0,1e-6)))
    for r in (4,6):
        for k in sorted({r,r+1,r+2,2*r}):
            for s in range(40):
                jobs.append((runE,("G",3,24,r,k,s,"par",3000,1e-3,1.5e-3)))
                jobs.append((runE,("W100",3,24,r,k,s,"par",3000,0.0,1e-6)))
    rng=np.random.default_rng(2); jobs=[jobs[i] for i in rng.permutation(len(jobs))]
    print('jobs',len(jobs),flush=True); t0=time.time()
    with Pool(int(sys.argv[2]) if len(sys.argv)>2 else 3) as p, open(sys.argv[1],'w') as f:
        for i,x in enumerate(p.imap_unordered(_call,jobs,chunksize=1)):
            f.write(json.dumps(x)+"\n"); f.flush()
            if i%100==0: print(i,round(time.time()-t0),flush=True)
    print('done',round(time.time()-t0),flush=True)
