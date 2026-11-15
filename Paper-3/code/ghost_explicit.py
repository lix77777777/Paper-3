# FROZEN_V3 batch: explicit residuals for degenerate limits, planted ghosts, noise-free loose-tolerance control.
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); 
import numpy as np, json
from multiprocessing import Pool
import p3_als as P
from validate import kr, unf, recon, svd_solve, put
def best_half(T,F,nT):
    best=(np.inf,None,None)
    for m in range(3):
        S=svd_solve(T,F,m); e=np.linalg.norm(recon(*put(F,m,S))-T)/nT
        if e<best[0]: best=(e,m,S)
    return best
def krmin(F):
    s=[np.linalg.svd(kr(*[F[i] for i in range(3) if i!=m]),compute_uv=False) for m in range(3)]; return float(min(v[-1]/max(v[0],1e-300) for v in s))
def classify(F,m,S,Ft,r,k):
    G=put(F,m,S); nrm=np.linalg.norm(S,axis=0); ghost=bool(nrm.min()<=1e-5*nrm.max())
    U=[g/np.maximum(np.linalg.norm(g,axis=0),1e-300) for g in G]; V=[f/np.linalg.norm(f,axis=0) for f in Ft]
    C=np.abs(U[0].T@V[0])*np.abs(U[1].T@V[1])*np.abs(U[2].T@V[2])  # k x r
    cnt=(C>=0.999**3).sum(0); dup=bool((cnt>=2).any())
    cover=[float(min(np.abs(U[q][:,int(np.argmax(C[:,i]))]@V[q][:,i]) for q in range(3))) for i in range(r)]
    return dict(ghost=ghost,dup=dup,min_true_cos=min(cover),ghostnorm_ratio=float(nrm.min()/nrm.max()),maxcoef=float(nrm.max()))
def runA(a):
    r,s=a; n=24; k=r+1
    rng=np.random.default_rng([4242,1,3,n,r,s]); T=P.truth("G",3,n,r,rng); nT=np.linalg.norm(T)
    rng2=np.random.default_rng([4242,1,3,n,r,s]); Ft=[rng2.standard_normal((n,r))/np.sqrt(n) for _ in range(3)]
    irng=np.random.default_rng([77,3,n,r,k,s]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    it6=None; emin=np.inf; c6=None
    for t in range(1,3001):
        e,m,S=best_half(T,F,nT); emin=min(emin,e)
        if it6 is None and e<=1e-6: it6=t; c6=classify(F,m,S,Ft,r,k); c6['krmin']=krmin(F)
        if e<=1e-10: return dict(task='A',r=r,seed=s,succ=True,it=t,it6=it6,c6=c6,e=float(e),krmin=krmin(F),**classify(F,m,S,Ft,r,k))
        outs=[P.solve(T,F,q) for q in range(3)]
        F=[x/np.maximum(np.linalg.norm(x,axis=0),1e-300) for x,_,_ in outs]
    return dict(task='A',r=r,seed=s,succ=False,it6=it6,c6=c6,emin=float(emin),e=float(e),krmin=krmin(F))
def runB(a):
    g,s=a; n,r,eps=24,6,1e-6
    rng=np.random.default_rng([4242,1,3,n,r,s]); Ft=[rng.standard_normal((n,r))/np.sqrt(n) for _ in range(3)]
    T=np.einsum('iz,jz,kz->ijk',*Ft); nT=np.linalg.norm(T); q=np.random.default_rng(s+1000); F=[]
    for m in range(3):
        L=Ft[m]/np.linalg.norm(Ft[m],axis=0); Gh=q.standard_normal((n,g)); Gh/=np.linalg.norm(Gh,axis=0)
        L=L+eps*q.standard_normal(L.shape); F.append(np.concatenate([L,Gh],1))
    e0=best_half(T,F,nT)[0]; emin=np.inf; tmin=0
    for t in range(1,3001):
        e,m,S=best_half(T,F,nT)
        if e<emin: emin=e; tmin=t
        if e<=1e-10: return dict(task='B',g=g,seed=s,succ=True,it=t,e=float(e),e0=float(e0),**classify(F,m,S,Ft,r,r+g))
        outs=[P.solve(T,F,q) for q in range(3)]
        F=[x/np.maximum(np.linalg.norm(x,axis=0),1e-300) for x,_,_ in outs]
    return dict(task='B',g=g,seed=s,succ=False,e=float(e),e0=float(e0),emin=float(emin),tmin=tmin)
def runC(a):
    r,s=a; x=P.run(("G",3,24,r,r+2,s,"par",3000,0.0,1.5e-3)); x['task']='C'; return x
if __name__=="__main__":
    jobs=[('B',(g,s)) for g in (1,2,3) for s in range(10)]+[('A',(r,s)) for r in (6,4) for s in range(20)]+[('C',(r,s)) for r in (4,6) for s in range(40)]
    f_={'A':runA,'B':runB,'C':runC}
    def go(j): return f_[j[0]](j[1])
    with Pool(int(sys.argv[2])) as p, open(sys.argv[1],'w') as f:
        for x in p.imap_unordered(go,jobs,chunksize=1): f.write(json.dumps(x)+"\n"); f.flush()
