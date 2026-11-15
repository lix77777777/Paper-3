# Batch V8 (FROZEN_V8.md): budget dependence at k=r+1,r+2 and full-iterate behaviour at k=r^2.
import os; os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); 
import numpy as np, json, time
from multiprocessing import Pool
from validate import P, Nrm, half_explicit, full_weighted, krmin
def run(a):
    r,k,seed,maxit=a; n=24
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT=np.linalg.norm(T)
    irng=np.random.default_rng([77,3,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    itH=None; itW=None; hist=[]; t0=time.time(); minH=1.0
    for t in range(1,maxit+1):
        eH=half_explicit(T,F,nT); minH=min(minH,eH)
        if itH is None and eH<=1e-6: itH=t
        if k==r*r:
            eW=full_weighted(T,F,nT)
            if itW is None and eW<=1e-6: itW=t
            if t<=5 or t%100==0: hist.append((t,float(eH),float(eW)))
            if t==2: H2=float(eH)
        elif itH is not None: break
        outs=[P.solve(T,F,m) for m in range(3)]
        F=Nrm([o[0] for o in outs])
        if not all(np.all(np.isfinite(x)) for x in F): break
    out=dict(r=r,k=k,seed=seed,itH=itH,minH=float(minH),lastH=float(eH),T=t,sec=round(time.time()-t0,1))
    if k==r*r: out.update(itW=itW,H2=H2,hist=hist,krmin=krmin(F))
    return out
if __name__=="__main__":
    jobs=[(r,k,s,12000) for r in (4,6) for k in (r+1,r+2) for s in range(40)]+[(r,r*r,s,3000) for r in (3,4) for s in range(20)]
    with Pool(int(sys.argv[2])) as p, open(sys.argv[1],'w') as f:
        for x in p.imap_unordered(run,jobs,chunksize=1): f.write(json.dumps(x)+"\n"); f.flush()
