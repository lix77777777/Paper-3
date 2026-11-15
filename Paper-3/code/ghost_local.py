import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, p3_als as P
def solve(T,F,m,thr):
    M=P.mttkrp(T,F,m); G=P.kr_gram(F,m); w,V=np.linalg.eigh(G); keep=w>thr*w.max()
    return (M@V[:,keep]/w[keep])@V[:,keep].T, M, G
def trial(n,r,g,seed,eps,thr,maxit=3000,ghost_w=0.0):
    rng=np.random.default_rng([4242,1,3,n,r,seed]); Ft=[rng.standard_normal((n,r))/np.sqrt(n) for _ in range(3)]
    T=np.einsum('iz,jz,kz->ijk',*Ft); nT2=np.sum(T*T)
    q=np.random.default_rng(seed+1000)
    F=[]
    for m in range(3):
        L=Ft[m]/np.linalg.norm(Ft[m],axis=0); Gh=q.standard_normal((n,g)); Gh/=np.linalg.norm(Gh,axis=0)
        L=L+eps*q.standard_normal(L.shape)
        F.append(np.concatenate([L,Gh],1))
    es=[]; gn=[]
    for t in range(maxit):
        outs=[solve(T,F,m,thr) for m in range(3)]
        e=min(P.resid(S,M,G,nT2) for S,M,G in outs); es.append(e)
        gn.append(float(np.linalg.norm(outs[0][0][:,r:])))
        if e<1e-12: break
        F=[S/np.maximum(np.linalg.norm(S,axis=0),1e-300) for S,_,_ in outs]
    return len(es), es[-1], gn[-1], max(gn)
for g in (1,2,3):
  for thr in (1e-12,1e-300):
    for eps in (1e-6,1e-3,1e-2):
        res=[trial(24,6,g,s,eps,thr) for s in range(10)]
        print('ghosts',g,'thr',thr,'eps',eps,'succ',sum(x[1]<1e-12 for x in res),'/10  final e median %.1e'%np.median([x[1] for x in res]),' max ghost coef %.1e'%max(x[3] for x in res), 'iters',[x[0] for x in res])
