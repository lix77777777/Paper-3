import os; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, json, sys, time, warnings
warnings.filterwarnings("ignore")
import tensorly as tl
from tensorly.decomposition import parafac
from tensorly.cp_tensor import CPTensor
from multiprocessing import Pool
def run(a):
    mode,n,r,k,seed=a
    rng=np.random.default_rng([31337,n,r,seed]); A,B,C=[rng.standard_normal((n,r)) for _ in range(3)]
    T=np.einsum('ia,ja,ka->ijk',A,B,C); nT=np.linalg.norm(T); t0=time.time()
    if mode=="rand-long":
        cp=parafac(T,rank=k,init="random",n_iter_max=3000,tol=0,random_state=seed)
    elif mode=="gauss-short":
        irng=np.random.default_rng([77,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
        cp=parafac(T,rank=k,init=CPTensor((np.ones(k),F)),n_iter_max=100)
    elif mode=="asv":   # ASV25 setting: init='random', 100 iterations, default tol
        cp=parafac(T,rank=k,init='random',n_iter_max=100,random_state=seed)
    else:             # our Gaussian init, long budget, tol=0
        irng=np.random.default_rng([77,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
        cp=parafac(T,rank=k,init=CPTensor((np.ones(k),F)),n_iter_max=3000,tol=0)
    e=float(np.linalg.norm(T-tl.cp_to_tensor(cp))/nT)
    return dict(mode=mode,n=n,r=r,k=k,seed=seed,err=e,succ=e<=1e-6,sec=round(time.time()-t0,1))
if __name__=="__main__":
    jobs=[(m,200,8,k,s) for m in ("gauss-short","rand-long") for k in (8,16) for s in range(10)]
    with Pool(2) as p, open(sys.argv[1],"w") as f:
        for x in p.imap_unordered(run,jobs): f.write(json.dumps(x)+"\n"); f.flush()
