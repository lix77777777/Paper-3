# Exploratory: the 7 instances of kr_n12.py with lambda_max>2; normalized relaxed map hat f_w, w=1/2, same 5 inits; success = best half-update <= 1e-6 within 5000 rounds.
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
import jac, p3_als as P
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'data')
Nn=lambda F:[M/np.maximum(np.linalg.norm(M,axis=0),1e-300) for M in F]
res=[]
for d in json.load(open(D+'/kr_n12.json')):
    if d['lmax']<=2: continue
    n,r,s=d['n'],d['r'],d['seed']
    rng=np.random.default_rng([555,n,r,s]); A,B,C=[rng.standard_normal((n,r))/np.sqrt(n) for _ in range(3)]
    T=jac.recon(A,B,C); nT2=float(np.sum(T*T)); succ=0
    for i in range(5):
        irng=np.random.default_rng([99,n,r,s,i]); q=Nn([irng.standard_normal((n,r)) for _ in range(3)])
        for t in range(5000):
            outs=[P.solve(T,q,m) for m in range(3)]
            if min(P.resid(S,M,G,nT2) for S,M,G in outs)<=1e-6: succ+=1; break
            q=Nn([0.5*a+0.5*b for a,b in zip(q,Nn([o[0] for o in outs]))])
    res.append(dict(n=n,r=r,seed=s,lmax=d['lmax'],succ_hat=succ)); print(res[-1],flush=True)
json.dump(res,open(D+'/kr_n12_relax.json','w'))
