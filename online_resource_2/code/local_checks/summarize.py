"""Summarize the run-level outputs of the two local checks."""
import json
from pathlib import Path

data_dir = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (data_dir / "perturbed_fits.jsonl").read_text().splitlines()]
fits = [row for row in rows if row["fit_reached"]]
assert len(rows) == len({(x["r"], x["k"], x["seed"]) for x in rows})
print("Construction attempts, fitted:", len(rows), len(fits))
print("Smallest relative design singular value:", min(x["min_design_ratio"] for x in fits))
print("Largest raw relative fit residual:", max(x["fit_relative_residual"] for x in fits))
initial = [x["undamped"]["distance"][0] for x in fits]
print("Initial joint Frobenius distance range:", min(initial), max(initial))
for method in ("undamped", "half_damped"):
    exits = [x[method]["first_exit"] for x in fits if x[method]["first_exit"] is not None]
    for x in fits:
        trace = x[method]["distance"]
        assert x["undamped"]["distance"][0] == x["half_damped"]["distance"][0]
        if x[method]["first_exit"] is None:
            assert len(trace) == 101 and max(trace) <= 1e-3
        else:
            assert len(trace) == x[method]["first_exit"] + 1
            assert max(trace[:-1]) <= 1e-3 < trace[-1]
    print(method, "exits:", len(exits), "of", len(fits),
          "first crossing rounds:", (min(exits), max(exits)) if exits else "none")

control = json.loads((data_dir / "clean_factor_rate.json").read_text())
errors = [row["factor_error"] for row in control["trace"]]
ratios = [b / a for a, b in zip(errors, errors[1:])]
bound = control["spectral_bound"]
print("Exact-width factor control. Gram bound:", bound)
print("Consecutive error ratios over", len(ratios), "rounds:", min(ratios), max(ratios))
print("Largest absolute difference from bound:", max(abs(x - bound) for x in ratios))
