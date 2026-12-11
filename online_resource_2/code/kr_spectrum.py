# k=r: lambda_max(M*M|Q) = 1+|most negative non-scaling eigenvalue of L| at the true decomposition, by n and r.
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
import fixedpoints as FP
out=[]
for n,r in ((12,4),(12,8),(24,4),(24,8),(100,8)):
    v=[1+FP.one(("true",n,r,r,s))['rest_rho'] for s in range(10)]
    out.append(dict(n=n,r=r,lmax=v)); print(n,r,'lmax min %.3f max %.3f; #>2: %d/10'%(min(v),max(v),sum(x>2 for x in v)),flush=True)
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','kr_spectrum.json'),'w'))
