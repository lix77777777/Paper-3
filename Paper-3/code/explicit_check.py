# Exploratory (post hoc, no advance prediction): explicit-residual confirmation of counts that the paper
# earlier reported with the normal-equation residual, and an unnormalized-vs-normalized comparison at k=r+1.
#  part A: n=48 runs of p3_als.py (same tensors, inits, stopping rule); at the round where the normal-equation
#          residual first reaches 1e-6, the explicit residual of the same half-update is computed.
#  part B: n=12 runs of kr_n12.py / kr_n12_relax.py, same confirmation.
#  part C: n=24, k=r+1, seeds 0-19: normalized vs unnormalized parallel ALS (Gram solves), explicit best
#          half-update residual checked every round, 3000 rounds, no early stopping.
import os; os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, time
from multiprocessing import Pool
import p3_als as P, jac
def recon(F): return np.einsum('ia,ja,ka->ijk',*F)
def expl(T,F,outs,nT):
    return min(np.linalg.norm(recon([outs[m][0] if i==m else F[i] for i in range(3)])-T) for m in range(3))/nT
def Nn(F): return [M/np.maximum(np.linalg.norm(M,axis=0),1e-300) for M in F]
def runA(a):
    n,r,k,seed,alg=a; d=3; tol=1e-6
    rng=np.random.default_rng([4242,1,d,n,r,seed]); T=P.truth("G",d,n,r,rng); nT2=float(np.sum(T*T)); nT=np.sqrt(nT2)
    irng=np.random.default_rng([77,d,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(d)]
    best=np.inf; lastimp=0; it=None; ex=None
    for t in range(1,3001):
        if alg=="par":
            outs=[P.solve(T,F,m) for m in range(d)]; e=min(P.resid(S,M,G,nT2) for S,M,G in outs)
            if e<=tol: ex=float(expl(T,F,outs,nT))
            Fn=Nn([S for S,_,_ in outs])
        else:
            G_=list(F)
            for m in range(d): S,M,G=P.solve(T,G_,m); G_[m]=S
            e=P.resid(S,M,G,nT2)
            if e<=tol: ex=float(np.linalg.norm(recon(G_)-T)/nT)
            nr=[np.maximum(np.linalg.norm(x,axis=0),1e-300) for x in G_]; g=np.prod(nr,axis=0)**(1/3); Fn=[x/m_*g for x,m_ in zip(G_,nr)]
        if not np.isfinite(e): break
        if e<best*(1-1e-3): best=e; lastimp=t
        elif e<best: best=e
        if e<=tol: it=t; break
        if t-lastimp>1000: break
        F=Fn
    return dict(part='A',n=n,r=r,k=k,seed=seed,alg=alg,succ=it is not None,it=it,explicit=ex)
def runB(a):
    n,r,s,mode=a
    rng=np.random.default_rng([555,n,r,s]); A,B,C=[rng.standard_normal((n,r))/np.sqrt(n) for _ in range(3)]
    T=jac.recon(A,B,C); nT2=float(np.sum(T*T)); nT=np.sqrt(nT2); out=[]
    for i in range(5):
        irng=np.random.default_rng([99,n,r,s,i]); F=[irng.standard_normal((n,r)) for _ in range(3)]
        if mode=='hat': F=Nn(F)
        res=None
        for t in range(3000 if mode=='par' else 5000):
            outs=[P.solve(T,F,m) for m in range(3)]
            if min(P.resid(S,M,G,nT2) for S,M,G in outs)<=1e-6: res=float(expl(T,F,outs,nT)); break
            F=Nn([o[0] for o in outs]) if mode=='par' else Nn([0.5*a_+0.5*b_ for a_,b_ in zip(F,Nn([o[0] for o in outs]))])
        out.append(res)
    return dict(part='B',n=n,r=r,seed=s,mode=mode,explicit=out)
def runC(a):
    r,seed,norm=a; n=24; k=r+1
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT=np.linalg.norm(T)
    irng=np.random.default_rng([77,3,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    if norm: F=Nn(F)
    first=None; emin=np.inf
    stop=None
    for t in range(1,3001):
        try: outs=[P.solve(T,F,m) for m in range(3)]
        except np.linalg.LinAlgError: stop=t; break
        if not all(np.all(np.isfinite(o[0])) for o in outs): stop=t; break
        e=expl(T,F,outs,nT); emin=min(emin,e)
        if first is None and e<=1e-6: first=t
        F=Nn([o[0] for o in outs]) if norm else [o[0] for o in outs]
    return dict(part='C',r=r,k=k,seed=seed,norm=norm,first=first,emin=float(emin),stop=stop,maxabs=float(max(np.abs(x).max() for x in F)))
def _call(j):
    try: return j[0](j[1])
    except Exception as ex: return dict(part='ERR',fn=j[0].__name__,args=list(j[1]),err=repr(ex))
if __name__=="__main__":
    out=sys.argv[1]; npr=int(sys.argv[2]) if len(sys.argv)>2 else 3
    jobs=[]
    for r in (4,6,8):
        for k in P.ks(r,3):
            for s in range(20):
                jobs.append((runA,(48,r,k,s,"par")))
                if k<=r+2: jobs.append((runA,(48,r,k,s,"seq")))
    kn=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','kr_n12.json')))
    for d in kn:
        jobs.append((runB,(d['n'],d['r'],d['seed'],'par')))
        if d['lmax']>2: jobs.append((runB,(d['n'],d['r'],d['seed'],'hat')))
    for r in (4,6,8):
        for s in range(20):
            for norm in (True,False): jobs.append((runC,(r,s,norm)))
    rng=np.random.default_rng(1); jobs=[jobs[i] for i in rng.permutation(len(jobs))]
    print('jobs',len(jobs),flush=True); t0=time.time()
    with Pool(npr) as p, open(out,'w') as f:
        for i,x in enumerate(p.imap_unordered(_call,jobs,chunksize=1)):
            f.write(json.dumps(x)+"\n"); f.flush()
            if i%50==0: print(i,round(time.time()-t0),flush=True)
    print('done',round(time.time()-t0),flush=True)
