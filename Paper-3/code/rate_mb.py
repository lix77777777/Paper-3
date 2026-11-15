import os; os.environ["OMP_NUM_THREADS"]="2"
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
import p3_als as P, jac
from multiprocessing import Pool
def dPhi(X,Y,Z):
    n,k=X.shape; I=np.eye(n)
    JX=np.einsum('ip,ja,ka->ijkpa',I,Y,Z).reshape(n**3,n*k)
    JY=np.einsum('ia,jp,ka->ijkpa',X,I,Z).reshape(n**3,n*k)
    JZ=np.einsum('ia,ja,kp->ijkpa',X,Y,I).reshape(n**3,n*k)
    return np.concatenate([JX,JY,JZ],1)
def rank(Jm):
    s=np.linalg.svd(Jm,compute_uv=False); s=s/s[0]
    gaps=s[:-1]/np.maximum(s[1:],1e-300); i=int(np.argmax(np.where(s[:-1]>1e-9,gaps,0)))
    return i+1, float(s[i]), float(s[i+1]) if i+1<len(s) else 0.0
def run(a):
    n,r,k,seed,w=a
    rng=np.random.default_rng([4242,1,3,n,r,seed]); T=P.truth("G",3,n,r,rng); nT=np.linalg.norm(T)
    irng=np.random.default_rng([77,3,n,r,k,seed]); F=[irng.standard_normal((n,k)) for _ in range(3)]
    hist=[]
    for t in range(20000):
        e=np.linalg.norm(jac.recon(*F)-T)/nT; hist.append(e)
        if e<1e-11 or not np.isfinite(e): break
        G=[P.solve(T,F,m)[0] for m in range(3)]
        F=[(1-w)*Fm+w*Gm for Fm,Gm in zip(F,G)]
    if e>=1e-11: return dict(r=r,k=k,seed=seed,conv=False)
    h=np.array(hist); idx=np.where((h<1e-8)&(h>1e-10))[0]
    emp=float(np.exp(np.polyfit(idx,np.log(h[idx]),1)[0])) if len(idx)>3 else None
    X,Y,Z=F
    Ks=[jac.kr(Y,Z),jac.kr(X,Z),jac.kr(X,Y)]; krm=min(np.linalg.svd(K,compute_uv=False)[-1]/np.linalg.svd(K,compute_uv=False)[0] for K in Ks)
    # theory rate from tangent Gram (core coordinates)
    Q=[np.linalg.qr(M)[0] for M in (X,Y,Z)]  # ranges are within true ranges (dim r) only if k>=r; use QR of true factors instead
    A=[np.linalg.qr(np.linalg.svd(M,full_matrices=False)[0][:,:r])[0] for M in (X,Y,Z)]
    U,V,W=[q.T@M for q,M in zip(A,(X,Y,Z))]
    Jt,G=jac.jac_tangent(U,V,W); lam=np.linalg.eigvalsh(G); nz=lam[lam>1e-8]
    th=float(np.max(np.abs(1-w*nz)))
    # Morse-Bott: rank of dPhi at p vs nearby random points (full n coordinates)
    r0=rank(dPhi(X,Y,Z)); rs=[]
    prng=np.random.default_rng(seed)
    for _ in range(5):
        D=[prng.standard_normal(M.shape) for M in F]; nd=np.sqrt(sum(np.sum(d*d) for d in D))
        rs.append(rank(dPhi(*[M+1e-3*d/nd for M,d in zip(F,D)]))[0])
    return dict(r=r,k=k,seed=seed,conv=True,iters=len(hist),emp_rate=emp,theory_rate=th,krmin=float(krm),rank_p=r0,rank_near=rs)
if __name__=="__main__":
    jobs=[(24,r,k,s,0.5) for (r,k) in [(4,5),(4,6),(4,8),(5,7),(6,8),(6,10)] for s in range(8)]
    with Pool(3) as p, open(sys.argv[1],"w") as f:
        for x in p.imap_unordered(run,jobs): f.write(json.dumps(x)+"\n"); f.flush()
