"""Reproduce the raw-relaxed-ALS geometry checks, 15 November 2026.

Numerics: NumPy SVD, absolute rank threshold 1e-9, five perturbations of
joint Frobenius norm 1e-3, default_rng(20261115) restarted for each row.
Certificates: exact rational arithmetic using fractions.Fraction.
No optimization output or pre-existing experiment logs are used.
"""
from fractions import Fraction as Q
from itertools import product
import json
import numpy as np


def phi(p):
    return np.einsum("ia,ja,ka->ijk", *p)


def jac(p):
    n, k = p[0].shape
    columns = []
    for mode in range(3):
        for j in range(k):
            for a in range(n):
                v = [p[m][:, j] if m != mode else np.eye(n)[:, a]
                     for m in range(3)]
                columns.append(np.einsum("i,j,k->ijk", *v).ravel())
    return np.stack(columns, axis=1)


def kr(a, b):
    return np.einsum("ia,ja->ija", a, b).reshape(-1, a.shape[1])


def rank(a):
    return int(np.linalg.matrix_rank(a, tol=1e-9))


def binary3(n):
    v = np.zeros((n, 3))
    v[0], v[1] = 1, [1, 2, .5]
    return [v * np.array([-2, 1/3, 8/3]), v.copy(), v.copy()]


def grid2(n):
    p = [[], [], []]
    for s, t in product([-1, 1], repeat=2):
        x, y, z = np.zeros((3, n))
        x[:2], y[:2], z[:2] = [.25, s*t*.25], [1, s], [1, t]
        for out, v in zip(p, (x, y, z)):
            out.append(v)
    return [np.array(a).T for a in p]


def extend(p, n):
    return [np.concatenate([a, np.eye(n)[:, 2:]], axis=1) for a in p]


def split_pair(p, a, b):
    out = []
    for m, v in enumerate(p):
        new = np.stack([v[:, a] + t*v[:, b] for t in (1, 2, .5)], axis=1)
        if m == 0:
            new *= np.array([-2, 1/3, 8/3])
        out.append(np.concatenate([np.delete(v, [a, b], axis=1), new], axis=1))
    return out


V_ROWS = [[2, 2, -1, 2, 3, 5], [1, 2, -1, 3, 4, 7], [0, 1, 1, 1, 2, 3]]
D = [1, -1, 1, 6, 3, -1]
H_ROWS = [
    [[Q(-16, 3), 12, 0, -18, -15, Q(22, 3)],
     [Q(1, 3), 4, -1, -12, -6, Q(11, 3)], [3, 0, 0, 0, 0, 0]],
    [[6, 14, 2, 0, 1, 0], [0, 5, 2, Q(1, 2), 0, 0], [-2, 0, 0, 0, 0, 0]],
    [[0]*6, [0]*6, [1, 0, 0, 0, 0, 0]],
]


def rref(a):
    a = [[Q(x) for x in row] for row in a]
    m, n, i, pivots = len(a), len(a[0]), 0, []
    for j in range(n):
        h = next((h for h in range(i, m) if a[h][j]), None)
        if h is None:
            continue
        a[i], a[h] = a[h], a[i]
        v = a[i][j]
        a[i] = [x/v for x in a[i]]
        for h in range(m):
            if h != i and a[h][j]:
                v = a[h][j]
                a[h] = [x-v*y for x, y in zip(a[h], a[i])]
        pivots.append(j)
        i += 1
        if i == m:
            break
    return a, pivots


def determinant(a):
    a = [[Q(x) for x in row] for row in a]
    n, value = len(a), Q(1)
    for i in range(n):
        j = next((j for j in range(i, n) if a[j][i]), None)
        if j is None:
            return Q(0)
        if i != j:
            a[i], a[j] = a[j], a[i]
            value = -value
        pivot = a[i][i]
        value *= pivot
        for j in range(i+1, n):
            c = a[j][i]/pivot
            for h in range(i+1, n):
                a[j][h] -= c*a[i][h]
            a[j][i] = 0
    return value


def outer(a, b, c):
    return [a[i]*b[j]*c[k] for i, j, k in product(range(3), repeat=3)]


def exact_jac(p):
    cols = []
    for m in range(3):
        for j in range(len(p[0])):
            for a in range(3):
                v = [p[q][j] if q != m else [Q(i == a) for i in range(3)]
                     for q in range(3)]
                cols.append(outer(*v))
    return [list(row) for row in zip(*cols)]


def det3(a, b, c):
    return (a[0]*(b[1]*c[2]-b[2]*c[1])
            - a[1]*(b[0]*c[2]-b[2]*c[0])
            + a[2]*(b[0]*c[1]-b[1]*c[0]))


def certificates():
    v = list(zip(*V_ROWS))
    p = [[tuple(d*x for x in u) for u, d in zip(v, D)], v, v]
    h = [[tuple(Q(H_ROWS[m][i][j]) for i in range(3)) for j in range(6)]
         for m in range(3)]
    flat_h = [x for block in h for col in block for x in col]
    j = exact_jac(p)
    residual = [sum(outer(p[0][a], p[1][a], p[2][a])[i] for a in range(6))
                - (3 if i in (0, 13, 26) else 0) for i in range(27)]
    jh = [sum(a*b for a, b in zip(row, flat_h)) for row in j]
    q = sum(det3(h[0][a], h[1][a], p[2][a])
            + det3(h[0][a], p[1][a], h[2][a])
            + det3(p[0][a], h[1][a], h[2][a]) for a in range(6))
    cubic = sum(det3(h[0][a], h[1][a], h[2][a]) for a in range(6))
    square = [[u[a]*u[b] for u in v]
              for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    j1 = exact_jac([[tuple(x+y for x, y in zip(col, dh))
                    for col, dh in zip(block, hb)] for block, hb in zip(p, h)])
    out = dict(residual_L1=str(sum(map(abs, residual))), Jh_L1=str(sum(map(abs, jh))),
               square_determinant=str(determinant(square)), alternating_quadratic=str(q),
               alternating_cubic=str(cubic), rank_J=len(rref(j)[1]),
               rank_J_at_p_plus_h=len(rref(j1)[1]))
    assert out == dict(residual_L1="0", Jh_L1="0", square_determinant="-18",
                       alternating_quadratic="3", alternating_cubic="-2",
                       rank_J=26, rank_J_at_p_plus_h=27)
    return out


def numerical_row(p, label, target_scale=1):
    n, k = p[0].shape
    t = np.zeros((n, n, n))
    t[np.arange(n), np.arange(n), np.arange(n)] = target_scale
    rng = np.random.default_rng(20261115)
    nearby = []
    for _ in range(5):
        noise = [rng.normal(size=a.shape) for a in p]
        norm = np.sqrt(sum(np.sum(a*a) for a in noise))
        nearby.append(rank(jac([a + 1e-3*b/norm for a, b in zip(p, noise)])))
    j = jac(p)
    return dict(family=label, n=n, k=k, residual=float(np.linalg.norm(phi(p)-t)),
                kr_ranks=[rank(kr(p[a], p[b])) for a, b in ((0, 1), (0, 2), (1, 2))],
                rank_J=rank(j), kernel_dimension=3*n*k-rank(j), nearby_ranks=nearby)


if __name__ == "__main__":
    rows = []
    for n in (2, 3, 4):
        rows.append(numerical_row(extend(binary3(n), n), "binary3+singletons"))
        rows.append(numerical_row(extend(grid2(n), n), "grid2+singletons"))
    v = np.array(V_ROWS, dtype=float)
    rows.append(numerical_row([v*np.array(D), v, v], "symmetric6", target_scale=3))
    rows.append(numerical_row(split_pair(extend(grid2(3), 3), 0, 4), "split_grid2"))
    p = grid2(3)
    t = np.zeros((3, 3, 3))
    t[np.arange(3), np.arange(3), np.arange(3)] = 1
    residual = (phi(p)-t).ravel()
    false_fixed = dict(F=float(residual@residual/2), gradient_norm=float(np.linalg.norm(jac(p).T@residual)))
    print(json.dumps(dict(numerical_rows=rows, rational_certificates=certificates(),
                          nonexact_stationary_point=false_fixed), indent=2))
