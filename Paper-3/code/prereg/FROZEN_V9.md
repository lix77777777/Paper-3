# FROZEN_V9 (written 2026-11-16 before tly2.py exists). Separate initialization from budget in the TensorLy (sequential ALS) comparison.
Same tensors/seeds as tly.py (n=200, r=8, k in {8,16}, seeds 0..9). Two new crossed arms:
 'rand-long': init='random' (TensorLy), n_iter_max=3000, tol=0.
 'gauss-short': our N(0,1) init, n_iter_max=100, default tol.
Success: relative error <= 1e-6. Existing arms: asv (random,100) 2/10 at k=8, 0/10 at k=16; long (gauss,3000) 8/10, 6/10.
 T1 gauss-short, k=8: <= 4/10.
 T2 rand-long, k=8: >= 3/10.
 T3 gauss-short, k=16: 0/10.
