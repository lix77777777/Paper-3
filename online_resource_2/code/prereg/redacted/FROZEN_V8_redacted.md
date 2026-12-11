Redacted copy: internal working labels removed; predictions, thresholds and tests unchanged. SHA-256 of the original (withheld until after review): 8413fe22ca3910ed191d1daff79ec6945b01ac1c48743cb992f5f9fa8b215d78.

# FROZEN_V8 (written 2026-11-16, before budget.py exists). Budget dependence and full-iterate behaviour at k=r^2.
Setting: normalized parallel ALS exactly as validate.py 'par-gram' (Gram pseudo-inverse solves, cutoff 1e-12; truth/init seeds as validate.py), n=24.
Success = first round at which the EXPLICIT best half-update relative residual (SVD lstsq half-update, reconstruction) is <= 1e-6, checked every round.
A) k in {r+1, r+2}, r in {4,6}, seeds 0..39, budget 12000 rounds. Report success counts at budgets 100, 300, 1000, 3000, 6000, 12000.
 B1 r=4,k=5: count at 12000 >= 16/40.
 B2 r=6,k=7: count at 12000 >= 26/40.
 B3 k=r+2: count at 12000 <= 8/40 for each r.
 B4 For each cell, count at 3000 within 3 of the explicit-residual validation/main counts scaled to 40 (r=4,k=5: 8; r=6,k=7: 21; k=r+2: 0 and 1).
B) k=r^2, r in {3,4}, seeds 0..19, budget 3000 rounds. Track explicit best half-update (H) and full iterate with optimal weights (W).
 B5 H <= 1e-8 at round 2 in >= 19/20 runs for each r.
 B6 W <= 1e-6 at some round in <= 2/20 runs for each r.
 B7 H at round 3000 > 1e-3 in >= 15/20 runs for each r.
