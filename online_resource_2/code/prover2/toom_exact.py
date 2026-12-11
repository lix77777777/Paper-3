import os
"""Exact rational certificate for Toom-Cook points of 1_r (k=2r-1):
rank J (over QQ) = 6r^2-12r+8 and rank of the parametrization differential = 9r-8.
Also exact check of Phi(p) = 1_r."""
import sys, time
import sympy as sp


def lagr_sym(nodes, x, i):
    e = sp.Integer(1)
    for l in range(len(nodes)):
        if l != i:
            e *= (x-nodes[l])/(nodes[i]-nodes[l])
    return e


def build(r, t, s, al, be, sx, sy):
    k = len(s)
    Y = sp.Matrix(r, k, lambda i, j: al[i]*lagr_sym(t, s[j], i)*sy[j])
    Z = sp.Matrix(r, k, lambda i, j: be[i]*lagr_sym(t, s[j], i)/(sx[j]*sy[j]))
    X = sp.Matrix(r, k, lambda i, j: lagr_sym(s, t[i], j)/(al[i]*be[i])*sx[j])
    return X, Y, Z


def phi(X, Y, Z, r, k):
    return [sum(X[a, j]*Y[b, j]*Z[c, j] for j in range(k)) for a in range(r) for b in range(r) for c in range(r)]


def jac_full(X, Y, Z, r, k):
    rows = []
    for a in range(r):
        for b in range(r):
            for c in range(r):
                row = []
                for (m, M) in enumerate((X, Y, Z)):
                    for p in range(r):
                        for j in range(k):
                            if m == 0:
                                v = (Y[b, j]*Z[c, j] if p == a else 0)
                            elif m == 1:
                                v = (X[a, j]*Z[c, j] if p == b else 0)
                            else:
                                v = (X[a, j]*Y[b, j] if p == c else 0)
                            row.append(v)
                rows.append(row)
    return sp.Matrix(rows)


if __name__ == "__main__":
    for r in [int(a) for a in sys.argv[1:]]:
        t0 = time.time()
        k = 2*r-1
        tv = [sp.Rational(2*i+1, 2*r+1)*(-1)**i for i in range(r)]              # distinct rationals
        sv = [sp.Rational(3*j+1, 2*k+3) - sp.Rational(1, 2) for j in range(k)]
        sv = [x + sp.Rational(1, 97) for x in sv]
        av = [sp.Rational(i+2, i+3) for i in range(r)]
        bv = [sp.Rational(2*i+3, i+2) for i in range(r)]
        assert len(set(tv+sv)) == r+k
        one = [sp.Integer(1)]*k
        X, Y, Z = build(r, tv, sv, av, bv, one, one)
        vals = phi(X, Y, Z, r, k)
        target = [1 if (a == b == c) else 0 for a in range(r) for b in range(r) for c in range(r)]
        exact = all(sp.simplify(v-tt) == 0 for v, tt in zip(vals, target))
        Jm = jac_full(X, Y, Z, r, k)
        rkJ = Jm.rank()
        # parametrization differential (symbolic in theta, evaluated at theta0)
        T = sp.symbols('t0:%d' % r); S = sp.symbols('s0:%d' % k); A = sp.symbols('a0:%d' % r); B = sp.symbols('b0:%d' % r)
        SX = sp.symbols('u0:%d' % k); SY = sp.symbols('v0:%d' % k)
        Xs, Ys, Zs = build(r, T, S, A, B, SX, SY)
        flat = list(Xs)+list(Ys)+list(Zs)
        th = list(T)+list(S)+list(A)+list(B)+list(SX)+list(SY)
        th0 = dict(zip(th, tv+sv+av+bv+one+one))
        D = sp.Matrix([[sp.diff(f, v).subs(th0) for v in th] for f in flat])
        rkD = D.rank()
        print('r=%d k=%d exact=%s rankJ=%d (pred %d) kerdim=%d rank_param=%d (pred %d) time=%.1fs'
              % (r, k, exact, rkJ, 6*r*r-12*r+8, 3*r*k-rkJ, rkD, 9*r-8, time.time()-t0), flush=True)
