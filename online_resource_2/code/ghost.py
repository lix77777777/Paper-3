import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
import p3_als as P
from multiprocessing import Pool
def run(a):
    n,r,k,seed,maxit=a
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT2=float(np.sum(T*T))
    # recover true factors for alignment
    rng2=np.random.default_rng([4242,1,3,n,r,seed]); Ft=[rng2.standard_normal((n,r))/np.sqrt(n) for _ in range(3)]
    irng=np.random.default_rng([77,3,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    hist=[]; it=None
    for t in range(1,maxit+1):
        outs=[P.solve(T,F,m) for m in range(3)]
        e=min(P.resid(S,M,G,nT2) for S,M,G in outs); hist.append(e)
        if e<=1e-10: it=t; break
        Fprev=F; F=[S/np.maximum(np.linalg.norm(S,axis=0),1e-300) for S,_,_ in outs]
    S=[o[0] for o in outs]; nrm=[np.linalg.norm(s,axis=0) for s in S]
    # alignment of each column (current unit F) to true columns in each mode
    al=[]
    for j in range(k):
        best=max(range(r),key=lambda i: np.prod([abs(F[m][:,j]@Ft[m][:,i])/np.linalg.norm(Ft[m][:,i]) for m in range(3)]))
        al.append((best,[round(float(abs(F[m][:,j]@Ft[m][:,best])/np.linalg.norm(Ft[m][:,best])),4) for m in range(3)]))
    # period-2 check on residual history
    h=np.array(hist[-20:])
    return dict(r=r,k=k,seed=seed,succ=it is not None,it=it,e=float(e),norms=[[float(x) for x in v] for v in nrm],align=al,tail=[float(x) for x in h[-6:]])
if __name__=="__main__":
    jobs=[(24,r,k,s,3000) for r in (4,6) for k in (r+1,r+2) for s in range(20)]
    with Pool(6) as p, open(sys.argv[1],"w") as f:
        for x in p.imap_unordered(run,jobs): f.write(json.dumps(x)+"\n"); f.flush()
