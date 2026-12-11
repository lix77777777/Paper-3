# Exact rational certificate: nondegenerate exact points exist at k=r^2.
# Core coordinates n=r, T=sum_i e_i^{(x)3}. Draw integer Y,Z (r x r^2) with K_X=Y(.)Z invertible,
# set X=T_(1) K_X^{-T}; then Phi(X,Y,Z)=T exactly, and we check rank K_Y=rank K_Z=r^2 exactly.
import sympy as sp, random, sys
def kr(P,Q):
    r,k=P.shape; return sp.Matrix(r*Q.shape[0],k,lambda i,j: P[i//Q.shape[0],j]*Q[i%Q.shape[0],j])
def certify(r,seed):
    random.seed(seed); k=r*r
    Y=sp.Matrix(r,k,lambda i,j: random.randint(-3,3)); Z=sp.Matrix(r,k,lambda i,j: random.randint(-3,3))
    KX=kr(Y,Z)
    if KX.det()==0: return None
    T1=sp.zeros(r,r*r)
    for i in range(r): T1[i,i*r+i]=1   # mode-1 unfolding of sum_i e_i(x)e_i(x)e_i, column index (j,l)->j*r+l
    X=T1*KX.T.inv()
    assert X*KX.T==T1                  # Phi(p)=T exactly
    KY=kr(X,Z); KZ=kr(X,Y)
    return dict(r=r,seed=seed,rankKX=KX.rank(),rankKY=KY.rank(),rankKZ=KZ.rank(),X=X,Y=Y,Z=Z)
if __name__=="__main__":
    for r in (2,3,4,5):
        for seed in range(50):
            c=certify(r,seed)
            if c and c['rankKY']==c['rankKZ']==r*r:
                print('r=%d seed=%d ranks %d %d %d  max|denominator| %d'%(r,seed,c['rankKX'],c['rankKY'],c['rankKZ'],max(sp.fraction(x)[1] for x in c['X']))); sys.stdout.flush(); break
            else: print('r=%d seed=%d failed'%(r,seed))
