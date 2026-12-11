# Validation batch (FROZEN_V.md). Explicit residuals, SVD solves, both success criteria.
import os; os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, time
from multiprocessing import Pool
import p3_als as P
def kr(P1,Q1): return np.einsum('ia,ja->ija',P1,Q1).reshape(-1,P1.shape[1])
def unf(T,m): return np.moveaxis(T,m,0).reshape(T.shape[m],-1)
def recon(X,Y,Z): return np.einsum('ia,ja,ka->ijk',X,Y,Z)
def others(F,m): return [F[i] for i in range(3) if i!=m]
def svd_solve(T,F,m):
    K=kr(*others(F,m)); return np.linalg.lstsq(K,unf(T,m).T,rcond=1e-12)[0].T
def put(F,m,S): G=list(F); G[m]=S; return G
def Nrm(F): return [M/np.maximum(np.linalg.norm(M,axis=0),1e-300) for M in F]
def half_explicit(T,F,nT):
    return min(np.linalg.norm(recon(*put(F,m,svd_solve(T,F,m)))-T) for m in range(3))/nT
def full_weighted(T,F,nT):
    q=Nrm(F); A=np.einsum('ia,ja,ka->ijka',*q).reshape(-1,q[0].shape[1])
    lam=np.linalg.lstsq(A,T.ravel(),rcond=1e-12)[0]; return np.linalg.norm(A@lam-T.ravel())/nT
def krmin(F):
    s=[np.linalg.svd(kr(*others(F,m)),compute_uv=False) for m in range(3)]; return float(min(v[-1]/max(v[0],1e-300) for v in s))
def run(a):
    meth,r,k,seed,maxit=a; n=24
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT=np.linalg.norm(T); nT2=nT**2
    irng=np.random.default_rng([77,3,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    if meth=='hat': F=Nrm(F)
    itH=itW=itG=None; eH=eW=1.0; t0=time.time(); w=0.5
    for t in range(1,maxit+1):
        if meth in('par-gram','hat','raw','seq'):
            outs=[P.solve(T,F,m) for m in range(3)] if meth!='seq' else None
        if meth=='par-gram':
            eG=min(P.resid(S,M,G,nT2) for S,M,G in outs)
            if itG is None and eG<=1e-6: itG=t
            Fn=Nrm([o[0] for o in outs])
        elif meth=='par-svd':
            Fn=Nrm([svd_solve(T,F,m) for m in range(3)])
        elif meth=='seq':
            G=list(F)
            for m in range(3): G[m]=P.solve(T,G,m)[0]
            nr=[np.maximum(np.linalg.norm(x,axis=0),1e-300) for x in G]; g=np.prod(nr,axis=0)**(1/3); Fn=[x/m*g for x,m in zip(G,nr)]
        elif meth=='raw':
            Fn=[(1-w)*x+w*o[0] for x,o in zip(F,outs)]
        elif meth=='hat':
            Fn=Nrm([(1-w)*x+w*y for x,y in zip(F,Nrm([o[0] for o in outs]))])
        chk = t<=10 or t%10==0 or t==maxit
        if chk:
            # criteria evaluated at the current iterate F (before this round's update), as in the paper's scripts
            if itH is None:
                eH=half_explicit(T,F,nT)
                if eH<=1e-6: itH=t
            if itW is None:
                eW=full_weighted(T,F,nT) if meth!='raw' else np.linalg.norm(recon(*F)-T)/nT
                eWw=full_weighted(T,F,nT) if meth=='raw' else eW
                if eWw<=1e-6: itW=t
        if itH is not None and itW is not None: break
        if meth in('par-gram','par-svd') and itH is not None and t>itH+200: break
        F=Fn
        if not all(np.all(np.isfinite(x)) for x in F): break
    eRawFull=float(np.linalg.norm(recon(*F)-T)/nT) if meth=='raw' and all(np.all(np.isfinite(x)) for x in F) else None
    fin=all(np.all(np.isfinite(x)) for x in F)
    return dict(meth=meth,r=r,k=k,seed=seed,itH=itH,itW=itW,itG=itG,eH=float(eH),eW=float(eW),rawfull=eRawFull,
                krmin=krmin(F) if fin else None,maxabs=float(max(np.abs(x).max() for x in F)) if fin else None,T=t,sec=round(time.time()-t0,1))
def tworound(a):
    r,seed=a; n=24; k=r*r
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT=np.linalg.norm(T); nT2=nT**2
    irng=np.random.default_rng([77,3,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    out=[]
    for t in range(1,4):
        outs=[P.solve(T,F,m) for m in range(3)]
        eG=min(P.resid(S,M,G,nT2) for S,M,G in outs)
        out.append(dict(round=t,gram=float(eG),explicit=float(half_explicit(T,F,nT))))
        F=Nrm([o[0] for o in outs])
    return dict(meth='r2',r=r,k=k,seed=seed,rounds=out)
if __name__=="__main__":
    jobs=[]
    for r in (8,6,4):
        for meth,mx in (('hat',5000),('raw',5000),('par-gram',3000),('par-svd',3000),('seq',3000)):
            for k in (r,r+1,r+2,r+4,2*r):
                for s in range(20): jobs.append((meth,r,k,s,mx))
    with Pool(int(sys.argv[2])) as p, open(sys.argv[1],'w') as f:
        for x in p.imap_unordered(tworound,[(r,s) for r in (4,6,8) for s in range(20)]): f.write(json.dumps(x)+"\n"); f.flush()
        for x in p.imap_unordered(run,jobs,chunksize=1): f.write(json.dumps(x)+"\n"); f.flush()
