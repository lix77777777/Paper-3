"""Retrospective replay of the F3 fit window on the starts in data/res_rate.jsonl."""
import json
from pathlib import Path

import p3_als as als
import jac
import numpy as np


def replay(row):
    n, r, k, seed = 24, row["r"], row["k"], row["seed"]
    truth_rng = np.random.default_rng([4242, 1, 3, n, r, seed])
    target = als.truth("G", 3, n, r, truth_rng)
    scale = np.linalg.norm(target)
    start_rng = np.random.default_rng([77, 3, n, r, k, seed])
    factors = [start_rng.standard_normal((n, k)) for _ in range(3)]
    errors = []
    for _ in range(20000):
        error = np.linalg.norm(jac.recon(*factors) - target) / scale
        errors.append(error)
        if not np.isfinite(error) or error < 1e-11:
            break
        proposals = [als.solve(target, factors, mode)[0] for mode in range(3)]
        factors = [(x + y) * 0.5 for x, y in zip(factors, proposals)]
    return np.asarray(errors)


def fit(errors, lower, upper):
    rounds = np.flatnonzero((lower < errors) & (errors < upper))
    if len(rounds) < 4:
        raise ValueError("Insufficient samples for the log-residual fit")
    return np.exp(np.polyfit(rounds, np.log(errors[rounds]), 1)[0])


if __name__ == "__main__":
    records = Path(__file__).resolve().parent / "data" / "res_rate.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    differences, relative_errors = [], []
    for row in sorted(rows, key=lambda x: (x["r"], x["k"], x["seed"])):
        errors = replay(row)
        converged = bool(errors[-1] < 1e-11)
        if converged != row["conv"]:
            raise RuntimeError(f"Historical convergence status differs at {(row['r'], row['k'], row['seed'])}")
        if not converged:
            continue
        first_crossing = np.flatnonzero(errors <= 1e-9)[0]
        rate = fit(errors[:first_crossing], 1e-9, 1e-8)
        rho = row["theory_rate"]
        relative_errors.append(abs(rate - rho) / rho)
        differences.append(abs(fit(errors, 1e-10, 1e-8) - row["emp_rate"]))
        print(row["r"], row["k"], row["seed"], "rate", rate, "rho", rho, flush=True)
    print("Converged starts:", len(relative_errors), "of", len(rows))
    print("Largest rate discrepancy on the historical fit window:", max(differences))
    print("Maximum relative error on the last decade before 1e-9:", max(relative_errors))
