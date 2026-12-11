# FROZEN_V3: explicit-residual rerun of the degenerate-limit analysis + noise-free control (written before ghost_explicit.py exists)
A) Rerun of ghost.py runs (n=24, r in {4,6}, k=r+1, seeds 0..19, same seeds/iteration), but stopping on EXPLICIT best half-update relative residual <= 1e-10 (SVD lstsq half-update, reconstruction-based residual), budget 3000.
 G1 Success count within 2 of the original 17/40 (Gram residual <= 1e-10).
 G2 Every success is degenerate (KR min singular-value ratio <= 1e-6 at the stopping iterate) and is a ghost (one half-update column with norm <= 1e-5 x largest) or a duplicate (two columns aligned with one true component, product of three |cos| >= 0.999).
 G3 In every success, r columns align with the r true components with |cos| >= 0.999 in each mode.
B) Planted ghost test (ghost_local.py, eps=1e-6, cutoff 1e-12) with explicit criterion <= 1e-10: success counts for g=1,2,3 within 1 of 9,4,2.
C) Noise-free control at the noisy tolerance: normalized parallel ALS, n=24, r in {4,6}, k=r+2, seeds 0..39 (same truth/init seeds as the noise runs), tol 1.5e-3 on best half-update: predicted success <= 10/40 for each r (i.e. noise, not the loose tolerance, drives the 23/40 and 25/40).
