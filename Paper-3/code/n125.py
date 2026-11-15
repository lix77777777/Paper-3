import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
import p3_als as P
from multiprocessing import Pool
def setup(n,r,seed):
    rng=np.random.default_rng([4242,1,3,n,r,seed]); Ft=[rng.standard_normal((n,r))/np.sqrt(n) for _ in range(3)]
    return Ft, np.einsum('iz,jz,kz->ijk',*Ft)
def phi(F): return np.einsum('iz,jz,kz->ijk',*F)
def raw_converge(T,n,r,k,seed,w=0.5,maxit=20000):
    irng=np.random.default_rng([77,3,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    nT=np.linalg.norm(T)
    for t in range(maxit):
        G=[P.solve(T,F,m)[0] for m in range(3)]; F=[(1-w)*a+w*b for a,b in zip(F,G)]
        if t%10==0 and np.linalg.norm(phi(F)-T)<1e-13*nT: return F
    return None
def N(F): return [M/np.maximum(np.linalg.norm(M,axis=0),1e-300) for M in F]
def hf(T,q,w):
    S=[P.solve(T,q,m)[0] for m in range(3)]
    return N([(1-w)*a+w*b for a,b in zip(q,N(S))]), S
def halfres(T,q,S):
    nT=np.linalg.norm(T)
    return min(np.linalg.norm(phi([S[0],q[1],q[2]])-T),np.linalg.norm(phi([q[0],S[1],q[2]])-T),np.linalg.norm(phi([q[0],q[1],S[2]])-T))/nT
def core(F,Ft,T):
    Qs=[np.linalg.qr(M)[0] for M in Ft]
    return [Q.T@M for Q,M in zip(Qs,F)], np.einsum('ijk,ia,jb,kc->abc',T,*Qs)
def Jblocks(U,V,W):
    r,k=U.shape; I=np.eye(r)
    J1=np.einsum('ip,ja,ka->ijkpa',I,V,W).reshape(r**3,r*k)
    J2=np.einsum('ia,jp,ka->ijkpa',U,I,W).reshape(r**3,r*k)
    J3=np.einsum('ia,ja,kp->ijkpa',U,V,I).reshape(r**3,r*k)
    return J1,J2,J3
def orth(A,tol=1e-10):
    u,s,_=np.linalg.svd(A,full_matrices=False); return u[:,s>tol*s[0]]
def lmaxQ(U,V,W):
    Js=Jblocks(U,V,W); r,k=U.shape
    Pb=orth(np.stack([np.einsum('i,j,k->ijk',U[:,j],V[:,j],W[:,j]).ravel() for j in range(k)],1))
    Us=[]
    for J in Js:
        S=orth(J); S=S-Pb@(Pb.T@S); Us.append(orth(S))
    Wm=np.concatenate(Us,1); return float(np.linalg.eigvalsh(Wm.T@Wm)[-1]), [u.shape[1] for u in Us]
def local_test(T,qs,w,seed,eps=1e-6,maxit=3000):
    rng=np.random.default_rng(seed); q=N([M+eps*rng.standard_normal(M.shape)/np.sqrt(M.size) for M in qs])
    e0=None
    for t in range(maxit):
        q,S=hf(T,q,w); e=halfres(T,q if False else q,S) if False else None
        if t==0 or t%25==0 or t==maxit-1:
            # residual of half-updates at current q
            Sq=[P.solve(T,q,m)[0] for m in range(3)]; e=halfres(T,q,Sq)
            if e0 is None: e0=e
            if not np.isfinite(e) or e>1e-2: return 'unstable',e0,e
    return ('stable' if e<e0*1e-3 else 'unstable' if e>e0 else 'undecided'),e0,e
def n1(a):
    r,k,seed=a; n=24; Ft,T=setup(n,r,seed); F=raw_converge(T,n,r,k,seed)
    if F is None: return dict(task='N1',r=r,k=k,seed=seed,conv=False)
    U,_=core(F,Ft,T); lm,dims=lmaxQ(*U); ws=2/lm; q=N(F); out=dict(task='N1',r=r,k=k,seed=seed,conv=True,lmax=lm,wstar=ws,Qdims=dims)
    if k==r:
        out['w_mid']=(2/3+ws)/2; out['mid']=local_test(T,q,out['w_mid'],seed)
        out['w_hi']=ws+0.05; out['hi']=local_test(T,q,ws+0.05,seed); out['hi_frozen_skip']=bool(ws+0.05>=1)
    else:
        out['w07']=local_test(T,q,0.7,seed); out['w05']=local_test(T,q,0.5,seed)
    return out
def D2(U,V,W,h,g):
    r,k=U.shape
    def sp(m,hh): return hh[m*r*k:(m+1)*r*k].reshape(r,k)
    hx,hy,hz=[sp(m,h) for m in range(3)]; gx,gy,gz=[sp(m,g) for m in range(3)]
    e=lambda a,b,c: np.einsum('ia,ja,ka->ijk',a,b,c)
    return (e(hx,gy,W)+e(gx,hy,W)+e(hx,V,gz)+e(gx,V,hz)+e(U,hy,gz)+e(U,gy,hz)).ravel()
def rankJ(U,V,W,tol=1e-9):
    J=np.concatenate(Jblocks(U,V,W),1); s=np.linalg.svd(J,compute_uv=False); return int(np.sum(s>tol*s[0])), J
def n2(a):
    r,k,seed=a; n=24; Ft,T=setup(n,r,seed); F=raw_converge(T,n,r,k,seed)
    if F is None: return dict(task='N2',r=r,k=k,seed=seed,conv=False)
    (U,V,W),Tc=core(F,Ft,T)
    rk,J=rankJ(U,V,W); u,s,vt=np.linalg.svd(J); K=vt[rk:].T; Rperp=u[:,rk:]
    scale=np.linalg.norm(np.concatenate([U.ravel(),V.ravel(),W.ravel()]))
    worst=0.0
    for i in range(K.shape[1]):
        for j in range(i,K.shape[1]):
            d=D2(U,V,W,K[:,i],K[:,j]); worst=max(worst,np.linalg.norm(Rperp.T@d)/max(np.linalg.norm(d),1e-300) if np.linalg.norm(d)>1e-12 else 0.0)
    # nearby exact points via Gauss-Newton projection
    rng=np.random.default_rng(seed); v0=np.concatenate([U.ravel(),V.ravel(),W.ravel()]); rks=[]
    for _ in range(5):
        v=v0+1e-5*rng.standard_normal(v0.size)/np.sqrt(v0.size)
        for it in range(300):
            Fs=[m.reshape(r,k) for m in np.split(v,3)]; R=(phi(Fs)-Tc).ravel()
            if np.linalg.norm(R)<1e-14: break
            Jn=np.concatenate(Jblocks(*Fs),1); d=np.linalg.lstsq(Jn,R,rcond=1e-12)[0]; nd=np.linalg.norm(d)
            v=v-d*min(1.0,1e-5/max(nd,1e-300))
        rks.append((rankJ(*[m.reshape(r,k) for m in np.split(v,3)])[0], float(np.linalg.norm(R)), float(np.linalg.norm(v-v0))))
    return dict(task='N2',r=r,k=k,seed=seed,conv=True,kerdim=3*r*k-rk,rankJ=rk,obstruction=worst,near=rks)
def n5(a):
    r,k,seed,w=a; n=24; Ft,T=setup(n,r,seed)
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT2=float(np.sum(T*T))
    irng=np.random.default_rng([77,3,n,r,k,seed]); q=N([irng.standard_normal((n,k)) for _ in range(3)]); it=None
    for t in range(1,5001):
        outs=[P.solve(T,q,m) for m in range(3)]
        e=min(P.resid(S,M,G,nT2) for S,M,G in outs)
        if e<=1e-6: it=t; break
        q=N([(1-w)*a+w*b for a,(b,_,_) in zip(q,[(N([o[0]])[0],0,0) for o in outs])])
    return dict(task='N5',r=r,k=k,seed=seed,w=w,succ=it is not None,it=it,e=float(e))
def dispatch(a): return {'N1':n1,'N2':n2,'N5':n5}[a[0]](a[1:])
if __name__=="__main__":
    jobs=[]
    for r in (4,6):
        for k in (r,r+1,r+2,2*r):
            for s in range(10): jobs.append(('N1',r,k,s))
    for r in (4,5):
        for k in (r+1,r+2,2*r):
            for s in range(10): jobs.append(('N2',r,k,s))
    for r in (4,6):
        for k in (r,r+1,r+2,2*r):
            for s in range(40): jobs.append(('N5',r,k,s,0.5))
    with Pool(int(sys.argv[2]) if len(sys.argv)>2 else 4) as p, open(sys.argv[1],'w') as f:
        for x in p.imap_unordered(dispatch,jobs): f.write(json.dumps(x)+"\n"); f.flush()
