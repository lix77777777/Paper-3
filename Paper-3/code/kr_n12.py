# Exploratory: n=12, k=r=8 and r=4. Same truth instances as kr_spectrum.py; normalized parallel ALS from 5 random inits each.
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
import jac, p3_als as P
res=[]; spec={(d['n'],d['r']):d['lmax'] for d in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','kr_spectrum.json')))}
for n,r in ((12,4),(12,8)):
    for s in range(10):
        rng=np.random.default_rng([555,n,r,s]); A,B,C=[rng.standard_normal((n,r))/np.sqrt(n) for _ in range(3)]
        T=jac.recon(A,B,C); nT2=float(np.sum(T*T)); succ=0
        for i in range(5):
            irng=np.random.default_rng([99,n,r,s,i]); F=[irng.standard_normal((n,r)) for _ in range(3)]
            for t in range(3000):
                outs=[P.solve(T,F,m) for m in range(3)]
                if min(P.resid(S,M,G,nT2) for S,M,G in outs)<=1e-6: succ+=1; break
                F=[S/np.maximum(np.linalg.norm(S,axis=0),1e-300) for S,_,_ in outs]
        res.append(dict(n=n,r=r,seed=s,lmax=spec[(n,r)][s],succ=succ)); print(res[-1],flush=True)
json.dump(res,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','kr_n12.json'),'w'))
