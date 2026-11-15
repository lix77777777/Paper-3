# Exact rational certificate: for k=r^2, after ONE parallel-ALS round from a rational init, the r^2 vectors
# y_j (x) z_j (core coordinates) are linearly independent, so the second-round half-update fits T exactly.
# Nonvanishing at one rational point => the polynomial is nonzero => holds for Lebesgue-a.e. initialization.
import sympy as sp, random, sys
def kr(P,Q):  # columnwise Kronecker
    return sp.Matrix.hstack(*[sp.Matrix(sp.kronecker_product(P[:,j],Q[:,j])) for j in range(P.shape[1])])
def run(r,n,seed):
    random.seed(seed); R=lambda a,b: sp.Matrix(a,b,lambda i,j: sp.Rational(random.randint(-9,9),random.randint(1,5)))
    A,B,C=R(n,r),R(n,r),R(n,r); k=r*r
    X,Y,Z=R(n,k),R(n,k),R(n,k)
    # T_(2) = B (C ⊙ A)^T with columns ordered to match (Z ⊙ X); update Y1 = T_(2) (Z⊙X) G^{-1}, G=(Z^TZ)*(X^TX)
    G=sp.matrix_multiply_elementwise(Z.T*Z,X.T*X); Y1=B*(kr(C,A).T*kr(Z,X))*G.inv()
    G=sp.matrix_multiply_elementwise(Y.T*Y,X.T*X); Z1=C*(kr(B,A).T*kr(Y,X))*G.inv()
    # core coordinates: Y1 = B*Yc, Z1 = C*Zc
    Yc=(B.T*B).inv()*B.T*Y1; Zc=(C.T*C).inv()*C.T*Z1
    assert B*Yc==Y1 and C*Zc==Z1
    M=kr(Yc,Zc); return M.det()
for r,n in ((2,3),(3,4),(4,5)):
    d=run(r,n,r); print('r',r,'n',n,'k',r*r,'det(core KR after round 1) =', 'nonzero' if d!=0 else 'ZERO', sp.N(d,6))
