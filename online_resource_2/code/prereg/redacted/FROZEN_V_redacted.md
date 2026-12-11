Redacted copy: internal working labels removed; predictions, thresholds and tests unchanged. SHA-256 of the original (withheld until after review): 1bad5173cd791dbf8604718e61859ab389ba8742debf123bf180b7687f2f629a.

# FROZEN_V: validation batch for the TMLR revision (written before validate.py exists)
Purpose: answer follow-up questions (explicit residuals, SVD solves, one success criterion for all methods).
Setting: order 3, n=24, family G truth seeds [4242,1,3,24,r,s], init seeds [77,3,24,r,k,s], s=0..19, r in {4,6,8}.
Methods: par-gram (paper's normalized parallel ALS, Gram pseudo-inverse), par-svd (same map, every solve by SVD lstsq on explicit Khatri-Rao matrix, rcond 1e-12),
seq (sequential ALS with rebalancing), raw (raw relaxed w=1/2, balanced init), hat (normalized-space relaxed w=1/2).
Widths k in {r, r+1, r+2, r+4, 2r}; budget 3000 rounds (par/seq) and 5000 (raw/hat). Plus par-gram two rounds at k=r^2.
All residuals EXPLICIT: ||T - recon||_F/||T||_F with recon built from factors, half-updates solved by SVD lstsq.
Criteria: H = best half-update (min over 3 modes) <= 1e-6; W = full iterate with optimal nonnegative-free weights (lstsq for k weights on current unit-normalised columns) <= 1e-6. Checked every 10 rounds (every round for the first 10).
Predictions:
V1 For par-gram, the H success count per (r,k) cell agrees with the Gram-residual success count of the same 20 seeds in res_robust.jsonl within 2.
V2 At k=r+1, at least 80% of par-gram runs flagged successful by the Gram residual are also H-successful with explicit residual.
V3 par-svd H success count at k=r+1 is within 4 of par-gram per r.
V4 par-gram: at k=r, W success >= 90% of H success (pooled over r); for k>=r+2, W success <= H success in every cell.
V5 hat: W success within 2 of H success in every cell with k<=r+2.
V6 k=r^2: explicit H residual after round 2 <= 1e-8 in all 60 runs.
V7 raw: W (optimal weights) success >= raw full-iterate success count recorded in res_raw.jsonl minus 2 per cell.
