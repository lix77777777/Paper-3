# Dump the rational witnesses used by witness_r2.py (same RNG) and their exact determinants.
import sympy as sp, random, os
import witness_r2 as W  # noqa: runs and prints the certificate
def mats(r,n,seed):
    random.seed(seed); R=lambda a,b: sp.Matrix(a,b,lambda i,j: sp.Rational(random.randint(-9,9),random.randint(1,5)))
    A,B,C=R(n,r),R(n,r),R(n,r); k=r*r; X,Y,Z=R(n,k),R(n,k),R(n,k); return A,B,C,X,Y,Z
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'data')
with open(D+'/witness_matrices.txt','w') as f:
    for r,n in ((2,3),(3,4),(4,5)):
        A,B,C,X,Y,Z=mats(r,n,r); d=W.run(r,n,r)
        f.write(f'r={r} n={n} k={r*r} exact det = {d}\n')
        for nm,M in zip('ABCXYZ',(A,B,C,X,Y,Z)): f.write(f'{nm} = {M.tolist()}\n')
        if r==2:
            print('LATEX det',sp.latex(d))
            for nm,M in zip('ABCXYZ',(A,B,C,X,Y,Z)): print(nm,sp.latex(M))
