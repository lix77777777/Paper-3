# Paper-3 stage-1 robustness runs (protocol frozen in FROZEN_P3.md before this file was written).
import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np, json, sys, time, string
from multiprocessing import Pool
from functools import reduce

def kr_gram(F, skip):
    return reduce(lambda a,b: a*b, [F[m].T@F[m] for m in range(len(F)) if m!=skip])

def mttkrp(T, F, mode):
    d=T.ndim; L=string.ascii_lowercase[:d]
    ins=[L]+[L[m]+'z' for m in range(d) if m!=mode]
    return np.einsum(','.join(ins)+'->'+L[mode]+'z', T, *[F[m] for m in range(d) if m!=mode], optimize=True)

def solve(T,F,mode):
    M=mttkrp(T,F,mode); G=kr_gram(F,mode)
    w,V=np.linalg.eigh(G); keep=w>1e-12*max(w.max(),1e-300)
    S=(M@V[:,keep]/w[keep])@V[:,keep].T
    return S,M,G

def resid(S,M,G,nT2):
    v=nT2-2*np.sum(S*M)+np.sum((S.T@S)*G); return np.sqrt(max(v,0.0)/nT2)

def truth(fam,d,n,r,rng):
    F=[rng.standard_normal((n,r))/np.sqrt(n) for _ in range(d)]
    if fam=="W100": F[0]=F[0]*np.exp(rng.uniform(0,np.log(100),r))
    T=np.einsum(','.join(string.ascii_lowercase[m]+'z' for m in range(d))+'->'+string.ascii_lowercase[:d], *F, optimize=True)
    return T

def run(a):
    fam,d,n,r,k,seed,alg,maxit,sigma,tol=a
    rng=np.random.default_rng([4242,{"G":1,"W100":2}[fam],d,n,r,seed])
    T=truth(fam,d,n,r,rng)
    if sigma>0:
        N=rng.standard_normal(T.shape); T=T+sigma*np.linalg.norm(T)*N/np.linalg.norm(N)
    nT2=float(np.sum(T*T))
    irng=np.random.default_rng([77,d,n,r,k,seed])
    F=[irng.standard_normal((n,k)) for _ in range(d)]
    best=np.inf; lastimp=0; it=None; r2=None; t0=time.time()
    for t in range(1,maxit+1):
        if alg=="par":
            outs=[solve(T,F,m) for m in range(d)]
            es=[resid(S,M,G,nT2) for (S,M,G) in outs]; e=min(es)
            if t==2:
                Fx=[outs[0][0]]+F[1:]
                R=truth_recon(Fx); r2=float(np.linalg.norm(T-R)/np.sqrt(nT2))
            F=[S/np.maximum(np.linalg.norm(S,axis=0),1e-300) for (S,_,_) in outs]
        else:
            for m in range(d):
                S,M,G=solve(T,F,m); F[m]=S
            e=resid(S,M,G,nT2)
            if t==2: r2=e
            # rebalance column norms across modes (exact gauge for sequential ALS)
            nr=[np.maximum(np.linalg.norm(Fm,axis=0),1e-300) for Fm in F]; g=np.prod(nr,axis=0)**(1.0/d)
            F=[Fm/nm*g for Fm,nm in zip(F,nr)]
        if not np.isfinite(e): break
        if e<best*(1-1e-3): best=e; lastimp=t
        elif e<best: best=e
        if e<=tol: it=t; break
        if t-lastimp>1000: break
    return dict(fam=fam,d=d,n=n,r=r,k=k,seed=seed,alg=alg,sigma=sigma,succ=it is not None,it=it,best=float(best),r2=r2,T=t,sec=round(time.time()-t0,2))

def truth_recon(F):
    d=len(F); return np.einsum(','.join(string.ascii_lowercase[m]+'z' for m in range(d))+'->'+string.ascii_lowercase[:d], *F, optimize=True)

def ks(r,d):
    return sorted({r,r+1,r+2,r+4,2*r,r**(d-1)-1,r**(d-1)})

if __name__=="__main__":
    out=sys.argv[1]; jobs=[]
    # E1/E2/E3/E7: G, order 3
    for n,seeds in ((24,40),(48,20)):
        for r in (4,6,8):
            for k in ks(r,3):
                for s in range(seeds):
                    jobs.append(("G",3,n,r,k,s,"par",3000,0.0,1e-6))
                    if k<=r+2: jobs.append(("G",3,n,r,k,s,"seq",3000,0.0,1e-6))
    # E4: order 4
    for r in (2,3):
        for k in sorted({r,r+1,r+2,2*r,r**3-1,r**3}):
            for s in range(20): jobs.append(("G",4,10,r,k,s,"par",3000,0.0,1e-6))
    # E5 noise, E6 conditioning
    for r in (4,6):
        for k in sorted({r,r+1,r+2,2*r}):
            for s in range(40):
                jobs.append(("G",3,24,r,k,s,"par",3000,1e-3,1.5e-3))
                jobs.append(("W100",3,24,r,k,s,"par",3000,0.0,1e-6))
    # cheap jobs first? no: shuffle deterministic for load balance
    rng=np.random.default_rng(0); idx=rng.permutation(len(jobs)); jobs=[jobs[i] for i in idx]
    print("jobs",len(jobs),flush=True); t0=time.time()
    with Pool(int(sys.argv[2]) if len(sys.argv)>2 else 6) as p, open(out,"a") as f:
        for i,res in enumerate(p.imap_unordered(run,jobs,chunksize=1)):
            f.write(json.dumps(res)+"\n"); f.flush()
            if i%200==0: print(i,round(time.time()-t0),flush=True)
    print("done",len(jobs),round(time.time()-t0),flush=True)
