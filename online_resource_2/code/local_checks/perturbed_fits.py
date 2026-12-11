"""Factor distances for the overparameterized starts in the archived N1 window test.

Run with one BLAS thread. Writes one JSON record per construction start to stdout.
This is an exploratory, paired comparison with a fixed observation radius.
"""
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
source = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(source))
import numpy as np

import n125
from validate import krmin

RADIUS = 1e-3
BUDGET = 100


def distance(q, center):
    return float(np.sqrt(sum(np.sum((a - b) ** 2) for a, b in zip(q, center))))


def trace(tensor, q0, center, weight):
    q = q0
    distances = [distance(q, center)]
    if distances[0] >= RADIUS:
        raise ValueError("Perturbation starts outside the observation ball")
    first_exit = None
    for t in range(1, BUDGET + 1):
        q, _ = n125.hf(tensor, q, weight)
        d = distance(q, center)
        if not np.isfinite(d):
            raise ArithmeticError("Nonfinite factor distance")
        distances.append(d)
        if d > RADIUS:
            first_exit = t
            break
    return {"first_exit": first_exit, "distance": distances}


def replay(entry):
    r, k, seed = (entry[key] for key in ("r", "k", "seed"))
    n = 24
    _, tensor = n125.setup(n, r, seed)
    fit = n125.raw_converge(tensor, n, r, k, seed)
    record = {"r": r, "k": k, "seed": seed, "fit_reached": fit is not None}
    if record["fit_reached"] != entry["conv"]:
        raise ValueError(f"Construction does not reproduce N1 at {(r, k, seed)}")
    if fit is None:
        return record
    center = n125.N(fit)
    rng = np.random.default_rng(seed)
    q0 = n125.N([m + 1e-6 * rng.standard_normal(m.shape) / np.sqrt(m.size)
                 for m in center])
    record["fit_relative_residual"] = float(
        np.linalg.norm(n125.phi(fit) - tensor) / np.linalg.norm(tensor))
    record["min_design_ratio"] = krmin(center)
    record["undamped"] = trace(tensor, q0, center, 1.0)
    record["half_damped"] = trace(tensor, q0, center, 0.5)
    return record


if __name__ == "__main__":
    data = (source / "data" / "res_n125.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in data]
    entries = sorted((row for row in records if row["task"] == "N1" and row["k"] > row["r"]),
                     key=lambda row: (row["r"], row["k"], row["seed"]))
    assert len(entries) == len({(e["r"], e["k"], e["seed"]) for e in entries}) == 60
    for entry in entries:
        print(json.dumps(replay(entry), allow_nan=False), flush=True)
