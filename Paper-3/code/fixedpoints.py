import os; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, jac, json, sys
from multiprocessing import Pool

def phi_jac(U,V,W):
    r,k=U.shape; I=np.eye(r)
    JU=np.einsum('ip,ja,ka->ijkpa',I,V,W).reshape(r**3,r*k)
    JV=np.einsum('ia,jp,ka->ijkpa',U,I,W).reshape(r**3,r*k)
    JW=np.einsum('ia,ja,kp->ijkpa',U,V,I).reshape(r**3,r*k)
    return np.concatenate([JU,JV,JW],axis=1)

def gn_refine(Tc,U,V,W,it=50):
    r,k=U.shape
    for _ in range(it):
        R=(jac.recon(U,V,W)-Tc).ravel()
        if np.linalg.norm(R)<1e-14: break
        d=np.linalg.lstsq(phi_jac(U,V,W),-R,rcond=1e-10)[0]
        dU,dV,dW=[x.reshape(r,k) for x in np.split(d,3)]
        U,V,W=U+dU,V+dV,W+dW
    return U,V,W,np.linalg.norm(jac.recon(U,V,W)-Tc)/np.linalg.norm(Tc)

def classify(U,V,W,Ut=None):
    r,k=U.shape
    extra={}
    if Ut is not None:
        tau=np.stack([np.einsum('i,j,k->ijk',U[:,j],V[:,j],W[:,j]).ravel() for j in range(k)],1)
        tt=np.stack([np.einsum('i,j,k->ijk',*[M[:,i] for M in Ut]).ravel() for i in range(Ut[0].shape[1])],1)
        sv=np.linalg.svd(np.concatenate([tau/np.linalg.norm(tau,axis=0),tt/np.linalg.norm(tt,axis=0)],1),compute_uv=False)
        rk=int(np.sum(sv>1e-8*sv[0])); extra=dict(dim_sum=rk,dim_inter=k+Ut[0].shape[1]-rk)
    Ks=[jac.kr(V,W),jac.kr(U,W),jac.kr(U,V)]
    sv=[np.linalg.svd(K,compute_uv=False) for K in Ks]
    krmin=min(s[-1]/s[0] for s in sv)
    Jt,G=jac.jac_tangent(U,V,W)
    ev=np.sort(np.linalg.eigvalsh(Jt))
    n_m2=int(np.sum(np.abs(ev+2)<1e-6))
    n_unst=int(np.sum(ev< -1-1e-6))          # includes the k scale modes at -2
    n_open=int(np.sum((ev< -1-1e-6)&(ev> -2+1e-6)))
    rest=np.sort(ev)[k:]  # remove k most negative (scale -2 modes)
    # sequential linearization (Gauss-Seidel) spectral radius beyond eigenvalue-1 modes
    G3=G; d=G.shape[0]//3
    L=np.tril(G3,-1)  # block lower part: blocks are identity on diagonal so strict lower = block lower
    # Block GS: (I+L_b) e' = -U_b e ; L_b,U_b block strict parts
    Lb=np.zeros_like(G3); Ub=np.zeros_like(G3)
    for a in range(3):
        for b in range(3):
            blk=G3[a*d:(a+1)*d,b*d:(b+1)*d]
            if a>b: Lb[a*d:(a+1)*d,b*d:(b+1)*d]=blk
            if a<b: Ub[a*d:(a+1)*d,b*d:(b+1)*d]=blk
    Sgs=-np.linalg.solve(np.eye(3*d)+Lb,Ub)
    evs=np.linalg.eigvals(Sgs); seqmax=float(np.max(np.abs(evs)))
    seq_gt1=int(np.sum(np.abs(evs)>1+1e-6))
    return dict(**extra,krmin=float(krmin),evmin=float(ev[0]),evmax=float(ev[-1]),n_m2=n_m2,n_unst=n_unst,n_open=n_open,
                rest_min=float(rest[0]),rest_rho=float(max(abs(rest[0]),0)),seqmax=seqmax,seq_gt1=seq_gt1)

def one(a):
    src,n,r,k,seed=a
    rng=np.random.default_rng([555,n,r,seed]); A,B,C=[rng.standard_normal((n,r))/np.sqrt(n) for _ in range(3)]
    T=jac.recon(A,B,C); Tc,Q=jac.core(T,A,B,C)
    Ut=[q.T@M for q,M in zip(Q,(A,B,C))]
    if src=="true":
        U,V,W=[q.T@M for q,M in zip(Q,(A,B,C))]
        return dict(src=src,n=n,r=r,k=k,seed=seed,res=0.0,**classify(U,V,W,Ut))
    irng=np.random.default_rng([66,n,r,k,seed]); X,Y,Z=[irng.standard_normal((n,k)) for _ in range(3)]
    ok=False
    for t in range(3000):
        if src=="seq": X,Y,Z=jac.g_seq(T,X,Y,Z); X,Y,Z=jac.balance(X,Y,Z)
        else:
            X,Y,Z=jac.g_par(T,X,Y,Z); X,Y,Z=[M/np.linalg.norm(M,axis=0) for M in (X,Y,Z)]
        if t%10==9:
            e=min(np.linalg.norm(jac.recon(*g)-T) for g in [(jac.lsq(T,0,Y,Z),Y,Z)])/np.linalg.norm(T)
            if e<1e-7: ok=True; break
    if not ok: return dict(src=src,n=n,r=r,k=k,seed=seed,res=None)
    X=jac.lsq(T,0,Y,Z)
    U,V,W=[q.T@M for q,M in zip(Q,(X,Y,Z))]
    U,V,W=jac.balance(U,V,W)
    U,V,W,res=gn_refine(Tc,U,V,W)
    U,V,W=jac.balance(U,V,W)
    if res>1e-11: return dict(src=src,n=n,r=r,k=k,seed=seed,res=float(res),fail="refine")
    return dict(src=src,n=n,r=r,k=k,seed=seed,res=float(res),**classify(U,V,W,Ut))

if __name__=="__main__":
    jobs=[]
    for r in (3,4,5,6):
        for s in range(10): jobs.append(("true",24,r,r,s))
        for k in sorted({r+1,r+2,r+3,r+4,2*r,2*r+1,3*r,r*r-2,r*r-1}):
            if r<k<r*r:
                for s in range(12): jobs.append(("seq",24,r,k,s))
        for s in range(30): jobs.append(("par",24,r,r+1,s))
    with Pool(int(sys.argv[2])) as p, open(sys.argv[1],"w") as f:
        for res in p.imap_unordered(one,jobs): f.write(json.dumps(res)+"\n"); f.flush()
