"""Measure raw-factor error on the orthogonal width-two example from Section 1.1."""
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

import jac
import p3_als


def experiment():
    fit = [np.eye(2) for _ in range(3)]
    tensor = jac.recon(*fit)
    factors = [m.copy() for m in fit]
    for m in factors:
        m[:, 0] *= 1 + 1e-3
    weight = 0.5
    _, gram = jac.jac_tangent(*fit)
    spectrum = np.linalg.eigvalsh(gram)
    positive = spectrum[spectrum > 1e-8]
    records = []
    for t in range(21):
        error = np.sqrt(sum(np.sum((m - a) ** 2) for m, a in zip(factors, fit)))
        records.append({"round": t, "factor_error": float(error)})
        if t < 20:
            updates = [p3_als.solve(tensor, factors, mode)[0] for mode in range(3)]
            factors = [(1 - weight) * m + weight * u for m, u in zip(factors, updates)]
    return {"weight": weight, "initial_relative_scaling": 1e-3, "gram_eigenvalue_cutoff": 1e-8,
            "gram_eigenvalues": spectrum.tolist(),
            "spectral_bound": float(max(abs(1 - weight * positive))), "trace": records}


if __name__ == "__main__":
    print(json.dumps(experiment(), allow_nan=False))
