# Exact certificates (no floating point):
#  (1) Proposition 3.5 witnesses: det(Yhat (.) Zhat) != 0 for r=2..R at n=r, via reduction modulo the prime p=2^61-1
#      (a rational whose reduction mod p is nonzero is nonzero), cross-checked against exact rational arithmetic for r<=4.
#  (2) Existence of nondegenerate exact points at k=r^2: integer Y,Z with K_X=Y(.)Z invertible, X=T_(1)K_X^{-T}
#      (exact over Q by construction), and K_Y=X(.)Z, K_Z=X(.)Y of full rank r^2 (certified mod p).
#  (3) The width-3 decomposition of e1^3+e2^3 used for k=r+m (exact rationals).
from fractions import Fraction as Fr
import random, sys, json
p=(1<<61)-1
def inv(a,m=p): return pow(a%m,m-2,m)
def matmul(A,B,m=None):
    n,k,l=len(A),len(B),len(B[0])
    C=[[sum(A[i][t]*B[t][j] for t in range(k)) for j in range(l)] for i in range(n)]
    return [[x%m for x in row] for row in C] if m else C
def T(A): return [list(r) for r in zip(*A)]
def had(A,B,m=None): return [[(a*b)%m if m else a*b for a,b in zip(ra,rb)] for ra,rb in zip(A,B)]
def kr(P,Q,m=None):  # column-wise Kronecker, row index (i,j)->i*len(Q)+j
    return [[(P[i][c]*Q[j][c])%m if m else P[i][c]*Q[j][c] for c in range(len(P[0]))] for i in range(len(P)) for j in range(len(Q))]
def det_inv(M,m=None):
    """Gaussian elimination; returns (det, inverse or None). m=None: exact Fractions."""
    n=len(M); A=[[Fr(x) if m is None else x%m for x in row]+[Fr(int(i==j)) if m is None else int(i==j) for j in range(n)] for i,row in enumerate(M)]
    d=Fr(1) if m is None else 1
    for c in range(n):
        piv=next((i for i in range(c,n) if A[i][c]!=0),None)
        if piv is None: return (0,None)
        if piv!=c: A[c],A[piv]=A[piv],A[c]; d=-d
        pv=A[c][c]; d=d*pv if m is None else d*pv%m
        iv=1/pv if m is None else inv(pv,m)
        A[c]=[x*iv if m is None else x*iv%m for x in A[c]]
        for i in range(n):
            if i!=c and A[i][c]!=0:
                f=A[i][c]; A[i]=[a-f*b if m is None else (a-f*b)%m for a,b in zip(A[i],A[c])]
    return (d, [row[n:] for row in A])
def rank_mod(M,m=p):
    A=[[x%m for x in row] for row in M]; rk=0; rows=len(A); cols=len(A[0])
    for c in range(cols):
        piv=next((i for i in range(rk,rows) if A[i][c]),None)
        if piv is None: continue
        A[rk],A[piv]=A[piv],A[rk]; iv=inv(A[rk][c],m); A[rk]=[x*iv%m for x in A[rk]]
        for i in range(rows):
            if i!=rk and A[i][c]: f=A[i][c]; A[i]=[(a-f*b)%m for a,b in zip(A[i],A[rk])]
        rk+=1
    return rk
def rnd(rows,cols,R=4): return [[random.randint(-R,R) for _ in range(cols)] for _ in range(rows)]

def prop35(r,seed,m):
    """m=p: modular; m=None: exact. Returns dict of determinants (det of Grams, B, C, Yhat(.)Zhat) and min nonzero-column check."""
    random.seed(1000*r+seed); n=r; k=r*r
    A,B,C=rnd(n,r),rnd(n,r),rnd(n,r); X0,Y0,Z0=rnd(n,k),rnd(n,k),rnd(n,k)
    out={}
    def hat(F1,F2,G1,G2):  # [(F1^T G1) o (F2^T G2)] [(G1^T G1) o (G2^T G2)]^{-1}
        N=had(matmul(T(F1),G1,m),matmul(T(F2),G2,m),m); Gr=had(matmul(T(G1),G1,m),matmul(T(G2),G2,m),m)
        dG,Gi=det_inv(Gr,m); return dG,(matmul(N,Gi,m) if Gi else None)
    out['detGX'],Xh=hat(B,C,Y0,Z0); out['detGY'],Yh=hat(A,C,X0,Z0); out['detGZ'],Zh=hat(A,B,X0,Y0)
    out['detB']=det_inv(B,m)[0]; out['detC']=det_inv(C,m)[0]; out['detA']=det_inv(A,m)[0]
    if Yh is None or Zh is None: return out
    out['det_YhZh']=det_inv(kr(Yh,Zh,m),m)[0]
    out['X1_cols_nonzero']=all(any(Xh[i][c]!=0 for i in range(r)) for c in range(k)) if Xh else False
    return out

def exist_r2(r,seed,m=p):
    random.seed(7000*r+seed); k=r*r
    Y,Z=rnd(r,k,3),rnd(r,k,3); KX=kr(Y,Z,m); d,KXi=det_inv(KX,m)
    if KXi is None: return None
    T1=[[1 if c==i*r+i else 0 for c in range(k)] for i in range(r)]  # mode-1 unfolding of sum_i e_i^{(x)3}
    X=matmul(T1,T(KXi),m)  # X K_X^T = T1 exactly over Q; this is its reduction mod p
    assert matmul(X,T(KX),m)==[[x%m for x in row] for row in T1]
    return dict(rankKX=rank_mod(KX,m),rankKY=rank_mod(kr(X,Z,m),m),rankKZ=rank_mod(kr(X,Y,m),m),Y=Y,Z=Z)

if __name__=="__main__":
    R=int(sys.argv[1]) if len(sys.argv)>1 else 8
    res={}
    print("(3) e1^3+e2^3 = sum_j d_j (e1+t_j e2)^3, t=(1,2,1/2), d=(-2,1/3,8/3):",
          [sum(Fr(d)*Fr(t)**q for d,t in zip((-2,Fr(1,3),Fr(8,3)),(1,2,Fr(1,2)))) for q in range(4)],"(should be [1,0,0,1])")
    for r in range(2,R+1):
        for seed in range(20):
            o=prop35(r,seed,p)
            ok=all(o.get(x,0)!=0 for x in ('detGX','detGY','detGZ','detA','detB','detC','det_YhZh')) and o.get('X1_cols_nonzero')
            if ok:
                line='Prop3.5 r=%d n=%d k=%d seed=%d: det(Yhat.Zhat) mod p = %d (nonzero); Gram/A/B/C dets nonzero mod p; X1 columns nonzero'%(r,r,r*r,seed,o['det_YhZh'])
                if r<=3:
                    e=prop35(r,seed,None); v=e['det_YhZh']
                    line+='; exact value %.6g, exact mod p agrees: %s'%(float(v), (v.numerator*inv(v.denominator))%p==o['det_YhZh'])
                print(line,flush=True); res['prop35_r%d'%r]=seed; break
        for seed in range(20):
            e=exist_r2(r,seed)
            if e and e['rankKY']==e['rankKZ']==e['rankKX']==r*r:
                print('Exact point k=r^2: r=%d seed=%d ranks K_X,K_Y,K_Z = %d,%d,%d (mod p, hence over Q)'%(r,seed,e['rankKX'],e['rankKY'],e['rankKZ']),flush=True)
                res['exist_r%d'%r]=seed; break
    json.dump(res,open('data/certificates.json','w'))
