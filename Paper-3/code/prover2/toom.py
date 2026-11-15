import os
"""Toom-Cook (evaluation-interpolation) decompositions of the unit tensor 1_r with k = 2r-1 terms.
X_ij = M_j(t_i)/(alpha_i beta_i), Y_ij = alpha_i L_i(s_j), Z_ij = beta_i L_i(s_j),
L_i = Lagrange basis on nodes t (deg r-1), M_j = Lagrange basis on nodes s (deg 2r-2).
Checks: exactness, KR ranks, dim ker J vs 9r-8, rank of the family's parametrization differential,
all-order cleanness test."""
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *


def lagr(nodes, x):
    nodes = np.asarray(nodes, float)
    out = np.ones((len(nodes),))
    for i in range(len(nodes)):
        for l in range(len(nodes)):
            if l != i:
                out[i] *= (x-nodes[l])/(nodes[i]-nodes[l])
    return out


def toom(t, s, al, be, sx=None, sy=None):
    r = len(t); k = len(s)
    Y = np.array([al*lagr(t, sj) for sj in s]).T
    Z = np.array([be*lagr(t, sj) for sj in s]).T
    X = np.array([lagr(s, ti) for ti in t])/(al*be)[:, None]
    if sx is not None:     # term scalings (a_j, b_j, c_j = 1/(a_j b_j))
        X = X*sx[None, :]; Y = Y*sy[None, :]; Z = Z/(sx*sy)[None, :]
    return [X, Y, Z]


def param_rank(t, s, al, be):
    r = len(t); k = len(s)
    th0 = np.concatenate([t, s, al, be, np.ones(k), np.ones(k)])

    def F(th):
        tt = th[:r]; ss = th[r:r+k]; aa = th[r+k:2*r+k]; bb = th[2*r+k:3*r+k]
        sx = th[3*r+k:3*r+2*k]; sy = th[3*r+2*k:]
        return vec(toom(tt, ss, aa, bb, sx, sy))
    h = 1e-6
    D = np.array([(F(th0+h*e)-F(th0-h*e))/(2*h) for e in np.eye(len(th0))]).T
    sv = np.linalg.svd(D, compute_uv=False)
    return int(np.sum(sv > 1e-7*sv[0])), sv


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for r in range(2, 8):
        t = np.cos(np.pi*(2*np.arange(1, r+1)-1)/(2*r)) + 0.02*rng.standard_normal(r)
        s = 1.1*np.cos(np.pi*(2*np.arange(1, 2*r)-1)/(2*(2*r-1))) + 0.02*rng.standard_normal(2*r-1)
        al = rng.uniform(0.7, 1.4, r); be = rng.uniform(0.7, 1.4, r)
        U = toom(t, s, al, be)
        res = np.linalg.norm(phi(*U)-unit(r))
        Jm = Jfull(*U); sv = np.linalg.svd(Jm, compute_uv=False); rk, gap = gaprank(sv)
        pr, psv = param_rank(t, s, al, be)
        rho, kd, ct, gap2, smin = clean_test(U, unit(r), ts=(3e-2, 1e-2, 3e-3), nh=3)
        worst = max(x[1] for row in ct for x in row)
        print(json.dumps(dict(r=r, k=2*r-1, exact_res=float(res), kr=kr_ranks(*U), rankJ=rk, kerdim=3*r*(2*r-1)-rk,
                              pred=9*r-8, param_rank=pr, gap=gap, clean_worst=worst, blocks=sorted(blocks(U)[0]))), flush=True)
