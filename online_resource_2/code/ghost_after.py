# Exploratory (no advance prediction): continue the k=r+1 runs of ghost_explicit.py task A for the full 3000 rounds
# (no stop at 1e-10) and record what happens after the first pass below 1e-6 and 1e-10.
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from multiprocessing import Pool
import p3_als as P
from ghost_explicit import best_half, krmin
def run(a):
    r,s=a; n=24; k=r+1
    rng=np.random.default_rng([4242,1,3,n,r,s]); T=P.truth("G",3,n,r,rng); nT=np.linalg.norm(T)
    irng=np.random.default_rng([77,3,n,r,k,s]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    it6=it10=None; emin=np.inf; ehist=[]
    for t in range(1,3001):
        e,m,S=best_half(T,F,nT); emin=min(emin,e)
        if it6 is None and e<=1e-6: it6=t
        if it10 is None and e<=1e-10: it10=t
        if t%100==0: ehist.append(float(e))
        outs=[P.solve(T,F,q) for q in range(3)]
        F=[x/np.maximum(np.linalg.norm(x,axis=0),1e-300) for x,_,_ in outs]
    return dict(r=r,seed=s,it6=it6,it10=it10,emin=float(emin),efinal=float(e),last500max=float(max(ehist[-5:])),krmin=krmin(F))
if __name__=="__main__":
    with Pool(8) as p, open(sys.argv[1],'w') as f:
        for x in p.imap_unordered(run,[(r,s) for r in (6,4) for s in range(20)]): f.write(json.dumps(x)+"\n"); f.flush()
