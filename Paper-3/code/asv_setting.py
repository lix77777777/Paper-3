import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, time
from multiprocessing import Pool
import p3_als as P
def run(a):
    k,s=a; n,r=200,8
    rng=np.random.default_rng([4242,1,3,n,r,s]); T=P.truth("G",3,n,r,rng); nT2=float(np.sum(T*T)); nT=np.sqrt(nT2)
    irng=np.random.default_rng([77,3,n,r,k,s]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    it=None; hist=[]; t0=time.time()
    for t in range(1,301):
        outs=[P.solve(T,F,m) for m in range(3)]
        es=[P.resid(S,M,G,nT2) for S,M,G in outs]; e=min(es); hist.append(e)
        if e<=1e-6:
            m=int(np.argmin(es)); Fx=list(F); Fx[m]=outs[m][0]
            ex=float(np.linalg.norm(P.truth_recon(Fx)-T)/nT); it=t; break
        F=[S/np.maximum(np.linalg.norm(S,axis=0),1e-300) for S,_,_ in outs]
    return dict(n=n,r=r,k=k,seed=s,it=it,best=float(min(hist)),explicit=ex if it else None,sec=round(time.time()-t0))
if __name__=="__main__":
    with Pool(3) as p, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','res_asv200.jsonl'),'w') as f:
        for x in p.imap_unordered(run,[(k,s) for k in (8,10) for s in range(10)]): f.write(json.dumps(x)+"\n"); f.flush()
