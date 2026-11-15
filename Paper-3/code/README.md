# Code and data for "Overparameterization Can Destabilize Parallel Alternating Least Squares"

Everything runs on CPU with Python 3 (tested with 3.13), NumPy, SciPy, SymPy, Matplotlib and TensorLy.

```
pip install numpy scipy sympy matplotlib tensorly
python3 reproduce.py            # recompute every number, table and the multiplicity table from data/ (about a minute)
python3 reproduce.py --rerun    # rerun all experiments first (several CPU-hours), then the summaries
python3 make_figures.py         # regenerate ../fig/width_sweep.pdf and ../fig/rate_window.pdf
```

## Layout
- `p3_als.py` - core ALS implementations (parallel, sequential) and the main width sweep (Table 2, robustness).
- `validate.py`, `score_v.py` - validation with explicit residuals and both success criteria (validation table, Figure 1).
- `budget.py`, `budget_r2.py`, `score_v8.py` - iteration-budget dependence and the full iterate at k=r^2 (budget table).
- `fixedpoints.py`, `jac.py`, `mult_table.py` - exact points, spectra, multiplicity of -2 vs both bounds.
- `prover2/fd_check.py` - finite-difference check of the -2 eigenvalue; `prover2/targetB.py`, `prover2/lyap_check.py` - normalized relaxed map.
- `rawrelax.py`, `rate_mb.py`, `n125.py`, `n34.py` - relaxed maps, rates, window tests.
- `ghost.py`, `ghost_explicit.py`, `ghost_local.py` - degenerate points at k=r+1.
- `kr_spectrum.py`, `kr_n12.py`, `kr_n12_relax.py` - the k=r threshold.
- `asv_setting.py`, `tly.py`, `tly2.py` - the earlier experimental setting (n=200) and TensorLy runs.
- `witness_r2.py`, `witness_dump.py` - exact rational certificates for Proposition 3.5 (k=r^2, r<=4).
- `certificates.py` - modular-prime (p=2^61-1) certificates for Proposition 3.5 at n=r, 2<=r<=10 (with exact rational agreement for r<=3), for the existence of nondegenerate exact points at k=r^2 (r<=10), and the (r,k)=(2,3) identity used in Proposition A.9; output in `data/certificates.txt`, `data/certificates.json`.
- `explicit_check.py`, `explicit_check2.py`, `explicit_check3.py` - exploratory, post hoc: recompute the explicit residual (from the reconstructed tensor) for every run flagged as a success by the normal-equation residual (n=48, n=12, robustness runs, random-initialization runs of the normalized relaxed map, raw relaxed full iterate); `unnorm_drift.py` - column-norm drift of the unnormalized iteration. Outputs in `data/res_explicit_check*.jsonl`, `data/unnorm_drift.json`; summarized by `reproduce.py`.
- `prover_raw_relaxed_checks.py` - exact checks of the counterexamples.
- `prereg/` - advance-prediction files (`FROZEN_*.md`), their SHA-256 hashes with local time stamps, and scores. The hashes are protocol records kept by the authors, not third-party registrations.
- `data/` - all raw results (JSON lines).

Seeds: every run derives its random generator from (experiment tag, n, r, k, seed index); see the `default_rng([...])` calls in each script.
