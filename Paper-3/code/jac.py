# Linearization of Jacobi (parallel) and Gauss-Seidel (sequential) ALS at exact fixed points.
import os; os.environ["OMP_NUM_THREADS"]="2"
import numpy as np

def kr(P,Q): return np.einsum('ia,ja->ija',P,Q).reshape(-1,P.shape[1])
def unf(T,m): return np.moveaxis(T,m,0).reshape(T.shape[m],-1)
def recon(X,Y,Z): return np.einsum('ia,ja,ka->ijk',X,Y,Z)

def lsq(T,m,P,Q):
    K=kr(P,Q); return np.linalg.lstsq(K,unf(T,m).T,rcond=None)[0].T

def g_par(T,X,Y,Z): return lsq(T,0,Y,Z),lsq(T,1,X,Z),lsq(T,2,X,Y)
def g_seq(T,X,Y,Z):
    X=lsq(T,0,Y,Z); Y=lsq(T,1,X,Z); Z=lsq(T,2,X,Y); return X,Y,Z

def balance(X,Y,Z):
    nx,ny,nz=[np.linalg.norm(M,axis=0) for M in (X,Y,Z)]; g=(nx*ny*nz)**(1/3)
    return X/nx*g,Y/ny*g,Z/nz*g

def jac_param(T,X,Y,Z,g,h=1e-6):
    n,k=X.shape; v0=np.concatenate([M.ravel() for M in (X,Y,Z)]); D=len(v0)
    def f(v):
        Ms=np.split(v,3); return np.concatenate([M.ravel() for M in g(T,*[m.reshape(n,k) for m in Ms])])
    J=np.empty((D,D))
    for i in range(D):
        e=np.zeros(D); e[i]=h; J[:,i]=(f(v0+e)-f(v0-e))/(2*h)
    return J

def jac_tangent(X,Y,Z):
    """Exact analytic Jacobi linearization in tangent coordinates: J = I - M^T M (Gram of S1,S2,S3)."""
    n,k=X.shape; bases=[]
    Ks=[kr(Y,Z),kr(X,Z),kr(X,Y)]
    for m in range(3):
        # orthonormal basis of S_m = { D K_m^T } in unfolding m, embedded as full tensors
        Qk,_=np.linalg.qr(Ks[m]);  # n^2 x k
        B=[]
        for i in range(n):
            for a in range(k):
                E=np.zeros((n,n*n)); E[i]=Qk[:,a]
                B.append(np.moveaxis(E.reshape(n,n,n),0,m).ravel())
        bases.append(np.array(B).T)
    Mmat=np.concatenate(bases,axis=1)
    G=Mmat.T@Mmat
    return np.eye(G.shape[0])-G, G

def core(T,A,B,C):
    Q=[np.linalg.qr(M)[0] for M in (A,B,C)]
    return np.einsum('ijk,ia,jb,kc->abc',T,*Q), Q
