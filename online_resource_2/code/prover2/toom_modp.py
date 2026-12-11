import os
"""Exact (mod-p) certificate that generic Toom-Cook points of 1_r (k=2r-1 terms) are clean.
All arithmetic is in F_p, p = 2^31-1, with dual numbers carrying exact derivatives w.r.t. all
9r-3 parameters. Inputs are small integers, so every denominator is a nonzero integer < p, hence a
unit mod p, and every computed quantity is the reduction mod p of the exact rational quantity.
Since rank over F_p of a reduced rational matrix is <= its rank over Q, we certify LOWER bounds:
  rank_Q J >= 6r^2-12r+8   and   rank_Q D(theta->p) >= 9r-8.
Columns of D lie in ker J exactly (Phi(p(theta)) = 1_r identically), so dim ker J >= 9r-8 and
dim ker J = 3rk - rank J <= 9r-8: equality, and the family fills E near the point (clean)."""
import sys
import numpy as np

p = 2147483647


class D:
    __slots__ = ('v', 'g')

    def __init__(self, v, g):
        self.v = v % p
        self.g = g % p

    def __add__(self, o):
        return D(self.v+o.v, self.g+o.g)

    def __sub__(self, o):
        return D(self.v-o.v, self.g-o.g)

    def __mul__(self, o):
        return D(self.v*o.v % p, (self.v*o.g % p + o.v*self.g % p) % p)

    def inv(self):
        iv = pow(int(self.v), p-2, p)
        return D(iv, (-(self.g*(iv*iv % p) % p)) % p)

    def __truediv__(self, o):
        return self*o.inv()


def rank_modp(M):
    M = M.copy() % p
    rows, cols = M.shape
    rk = 0
    for c in range(cols):
        piv = None
        for i in range(rk, rows):
            if M[i, c] != 0:
                piv = i; break
        if piv is None:
            continue
        M[[rk, piv]] = M[[piv, rk]]
        inv = pow(int(M[rk, c]), p-2, p)
        M[rk] = (M[rk]*inv) % p
        for i in range(rows):
            if i != rk and M[i, c] != 0:
                M[i] = (M[i]-(M[i, c]*M[rk]) % p) % p
        rk += 1
        if rk == rows:
            break
    return rk


def certify(r, tv, sv, av, bv):
    k = 2*r-1
    m = r+k+2*r+2*k
    def var(val, idx):
        g = np.zeros(m, dtype=np.int64); g[idx] = 1
        return D(np.int64(val % p), g)
    def const(val):
        return D(np.int64(val % p), np.zeros(m, dtype=np.int64))
    t = [var(tv[i], i) for i in range(r)]
    s = [var(sv[j], r+j) for j in range(k)]
    a = [var(av[i], r+k+i) for i in range(r)]
    b = [var(bv[i], 2*r+k+i) for i in range(r)]
    u = [var(1, 3*r+k+j) for j in range(k)]
    v = [var(1, 3*r+2*k+j) for j in range(k)]

    def L(nodes, x, i):
        e = const(1)
        for l in range(len(nodes)):
            if l != i:
                e = e*(x-nodes[l])/(nodes[i]-nodes[l])
        return e
    X = [[L(s, t[i], j)/(a[i]*b[i])*u[j] for j in range(k)] for i in range(r)]
    Y = [[a[i]*L(t, s[j], i)*v[j] for j in range(k)] for i in range(r)]
    Z = [[b[i]*L(t, s[j], i)/(u[j]*v[j]) for j in range(k)] for i in range(r)]
    Xv = np.array([[X[i][j].v for j in range(k)] for i in range(r)], dtype=np.int64)
    Yv = np.array([[Y[i][j].v for j in range(k)] for i in range(r)], dtype=np.int64)
    Zv = np.array([[Z[i][j].v for j in range(k)] for i in range(r)], dtype=np.int64)
    # exactness mod p
    ok = True
    for i1 in range(r):
        for i2 in range(r):
            for i3 in range(r):
                val = 0
                for j in range(k):
                    val = (val + Xv[i1, j]*Yv[i2, j] % p * Zv[i3, j]) % p
                if val != (1 if i1 == i2 == i3 else 0):
                    ok = False
    # KR ranks
    kr = lambda A, B: np.array([[A[i1, j]*B[i2, j] % p for j in range(k)] for i1 in range(r) for i2 in range(r)], dtype=np.int64)
    krr = [rank_modp(kr(Yv, Zv)), rank_modp(kr(Xv, Zv)), rank_modp(kr(Xv, Yv))]
    # Jacobian J (r^3 x 3rk)
    Jm = np.zeros((r**3, 3*r*k), dtype=np.int64)
    for i1 in range(r):
        for i2 in range(r):
            for i3 in range(r):
                row = (i1*r+i2)*r+i3
                for j in range(k):
                    Jm[row, 0*r*k+i1*k+j] = Yv[i2, j]*Zv[i3, j] % p
                    Jm[row, 1*r*k+i2*k+j] = Xv[i1, j]*Zv[i3, j] % p
                    Jm[row, 2*r*k+i3*k+j] = Xv[i1, j]*Yv[i2, j] % p
    rJ = rank_modp(Jm)
    Dm = np.array([X[i][j].g for i in range(r) for j in range(k)] + [Y[i][j].g for i in range(r) for j in range(k)]
                  + [Z[i][j].g for i in range(r) for j in range(k)], dtype=np.int64)
    # sanity: J @ D == 0 mod p (family tangent vectors in ker J)
    JD = np.zeros((r**3, m), dtype=np.int64)
    for c in range(m):
        col = Dm[:, c]
        acc = np.zeros(r**3, dtype=np.int64)
        for q in range(3*r*k):
            if col[q]:
                acc = (acc + Jm[:, q]*col[q] % p) % p
        JD[:, c] = acc
    rD = rank_modp(Dm)
    return ok, krr, rJ, rD, int(np.count_nonzero(JD))


if __name__ == "__main__":
    for r in [int(x) for x in sys.argv[1:]]:
        k = 2*r-1
        tv = [3*i+1 for i in range(r)]
        sv = [3*j+2 + (100 if j % 2 else 0) for j in range(k)]
        av = [i+2 for i in range(r)]
        bv = [2*i+5 for i in range(r)]
        assert len(set(tv+sv)) == r+k
        ok, krr, rJ, rD, nzJD = certify(r, tv, sv, av, bv)
        print('r=%d k=%d  Phi=1 mod p: %s  KR ranks %s (k=%d)  rank_p J=%d (need >= %d)  rank_p D=%d (need >= %d)  nonzeros(J D)=%d  ==> %s'
              % (r, k, ok, krr, k, rJ, 6*r*r-12*r+8, rD, 9*r-8, nzJD,
                 'CERTIFIED CLEAN' if (ok and min(krr) == k and rJ >= 6*r*r-12*r+8 and rD >= 9*r-8 and nzJD == 0) else 'not certified'),
              flush=True)
