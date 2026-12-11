"""Replay the square-width validation starts and report mode 1 separately."""
import json
from pathlib import Path

import validate as validation
import numpy as np


def relative_residuals(rank, seed):
    size = 24
    width = rank**2
    tensor_rng = np.random.default_rng([4242, 1, 3, size, rank, seed])
    tensor = validation.P.truth("G", 3, size, rank, tensor_rng)
    start_rng = np.random.default_rng([77, 3, size, rank, width, seed])
    factors = [start_rng.standard_normal((size, width)) for _ in range(3)]
    first = validation.Nrm([validation.P.solve(tensor, factors, m)[0] for m in range(3)])
    norm = np.linalg.norm(tensor)
    residuals = []
    for mode in range(3):
        proposal = validation.svd_solve(tensor, first, mode)
        reconstruction = validation.recon(*validation.put(first, mode, proposal))
        residuals.append(np.linalg.norm(reconstruction - tensor) / norm)
    return residuals


if __name__ == "__main__":
    records = Path(__file__).parent / "data" / "res_val.jsonl"
    mode_one, saved_best, replayed_best = [], [], []
    with records.open() as source:
        for line in source:
            run = json.loads(line)
            if run["meth"] != "r2":
                continue
            second = next(step for step in run["rounds"] if step["round"] == 2)
            residuals = relative_residuals(run["r"], run["seed"])
            saved_best.append(second["explicit"])
            mode_one.append(residuals[0])
            replayed_best.append(min(residuals))
    print("Validation starts:", len(mode_one))
    print("Maximum recorded round-two H:", max(saved_best))
    print("Maximum replayed round-two H:", max(replayed_best))
    print("Maximum replayed round-two mode-1 residual:", max(mode_one))
    print("Largest absolute difference between matched H values:",
          max(abs(a - b) for a, b in zip(saved_best, replayed_best)))
