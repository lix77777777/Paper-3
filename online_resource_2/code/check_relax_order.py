"""Retrospective replay of the R1/R2 runs (prediction batch 2) in data/res_relax.jsonl.

relax.py balances the three proposals before mixing them with the current
factors. The written protocol (prereg/FROZEN_P3b.md) specifies balancing
before the solves and after mixing only. This script reruns every distinct
setting in both orders with the original seeds, solver, budget and threshold,
checks that the implementation reproduces the archived first-hit rounds, and
prints the per-cell hit counts and the R1/R2 verdicts for both orders.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import p3_als as als
from relax import bal


def run(job):
    order, n, r, k, seed, w, maxit = job
    truth_rng = np.random.default_rng([4242, 1, 3, n, r, seed])
    target = als.truth("G", 3, n, r, truth_rng)
    norm2 = float(np.sum(target * target))
    start_rng = np.random.default_rng([77, 3, n, r, k, seed])
    factors = bal([start_rng.standard_normal((n, k)) for _ in range(3)])
    hit = None
    for t in range(1, maxit + 1):
        outs = [als.solve(target, factors, m) for m in range(3)]
        if min(als.resid(S, M, G, norm2) for S, M, G in outs) <= 1e-6:
            hit = t
            break
        proposals = [S for S, _, _ in outs]
        if order == "implemented":
            proposals = bal(proposals)
        factors = bal([(1 - w) * x + w * y for x, y in zip(factors, proposals)])
        if not np.all(np.isfinite(factors[0])):
            break
    return order, (r, k, seed, w), hit


if __name__ == "__main__":
    records = Path(__file__).resolve().parent / "data" / "res_relax.jsonl"
    archive = {}
    for line in records.read_text().splitlines():
        row = json.loads(line)
        key = (row["r"], row["k"], row["seed"], row["w"])
        hit = row["it"]
        if row["succ"] != (hit is not None):
            raise ValueError(f"Inconsistent hit flag and first-hit round for {key}")
        if key in archive and archive[key] != hit:
            raise ValueError(f"Conflicting archived first-hit rounds for {key}")
        archive[key] = hit
    jobs = [(order, 24, r, k, s, w, 3000) for order in ("implemented", "written")
            for (r, k, s, w) in sorted(archive)]
    with Pool() as pool:
        hits = {(o, key): h for o, key, h in pool.imap_unordered(run, jobs)}
    mismatches = sum(hits[("implemented", key)] != archive[key] for key in archive)
    changed = sum((hits[("implemented", key)] is None) != (hits[("written", key)] is None)
                  for key in archive)
    print("Distinct settings:", len(archive))
    print("Implementation vs archived first-hit rounds, mismatches:", mismatches)
    print("Settings whose hit status differs between the two orders:", changed)
    if mismatches:
        raise SystemExit("Historical replay differs from the archive")

    def hit_count(order, r, k, w):
        return sum(hits[(order, (r, k, seed, w))] is not None for seed in range(20))

    for order in ("implemented", "written"):
        r1 = [hit_count(order, r, k, 0.5) for r in (4, 6, 8)
              for k in (r + 1, r + 2, r + 4, 2 * r)]
        r2 = [hit_count(order, r, k, 0.8) for r in (4, 6, 8) for k in (r + 2, 2 * r)]
        passing_cells = sum(count >= 16 for count in r1)
        print(order, "R1 hits per listed cell:", r1, "cells with >= 16/20:",
              passing_cells, "of", len(r1), "R1:", "PASS" if passing_cells >= 10 else "FAIL")
        print(order, "R2 hits per cell:", r2, "R2:",
              "PASS" if all(count <= 4 for count in r2) else "FAIL")
