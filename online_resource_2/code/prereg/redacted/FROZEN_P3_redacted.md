Redacted copy: internal working labels removed; predictions, thresholds and tests unchanged. SHA-256 of the original (withheld until after review): 4ee4a9eb4cc231793af44538ed50316bbcf834533c1417a15695a7b80d9c0ef5.

# FROZEN_P3 — stage 1 predictions, written BEFORE any new run (2026-11-15; exact time = file mtime / sha256 log)

Object: Jacobi ("parallel") ALS = Algorithm 1 of Arvanitakis–Srinivas–Vijayaraghavan (NeurIPS 2025), per-column renormalization after each round (exact gauge, see the implementation notes). Sequential (Gauss–Seidel) ALS as reference. Success := relative residual <= 1e-6 (noiseless). Same code base as s4/als.py, extended. Nothing below is retuned after runs.

## Empirical robustness (E)
E1 (more seeds, larger n): family G, par, n in {24, 48}, r in {4, 6, 8}, 3000-round budget, >=40 seeds (n=24) / >=20 seeds (n=48): success(k=r) >= 0.90 in every cell.
E2 (window): same cells, k in {r+2, r+4, 2r, r^2-1}: success <= 0.05 in every cell.
E3 (k=r^2): 2-round exact (<=1e-8 after round-2 X-update) >= 0.95 in every cell where k=r^2 <= n^2 is run.
E4 (order 4): order-4 tensors, n=10, r in {2,3}, G family, par, 20 seeds, 3000 rounds: success(k=r) >= 0.8; success(k in {r+2, 2r}) <= 0.10; 2-round exact at k=r^3 >= 0.9 and at k=r^3-1 <= 0.1 (prior for the r^3 statement: 70%).
E5 (noise): T + sigma*||T||*N/||N||, sigma=1e-3, n=24, r in {4,6}: define success as residual <= 1.05*sigma-level oracle residual ||noise_part||... concretely residual <= 1.5e-3. Prediction: success(k=r) >= 0.8, success(k in {r+2, 2r}) <= 0.10.
E6 (conditioning): W family with lambda log-uniform on [1,100], n=24, r in {4,6}: success(k=r) >= 0.7 for par; window k in {r+2,2r} <= 0.10. (prior 60%)
E7 (sequential, same G cells as E1): success(k in {r+1, r+2}) >= 0.9.

## Theory / linearization (T), checked numerically before proofs
Setup: at an exact decomposition (X,Y,Z) with all three Khatri–Rao matrices full column rank, the parallel ALS map g is stationary. Claim C0 (derived on paper before runs): in tangent coordinates e_i in S_i = {mode-i tangent tensors}, Dg acts as e -> e - Pi(sum e), i.e. J = I - M*M with M(e1,e2,e3)=e1+e2+e3. Hence every eigenvalue of Dg lies in [-2, 1]; -2 eigenvectors = S1∩S2∩S3 (contains the k per-column scale directions, removed by renormalization).
T1: numerically Dg spectrum ⊂ [-2-1e-8, 1+1e-8] at every tested fixed point (100%).
T2 (k=r): at the true decomposition of family G (n=24, r<=10), spectral radius of Dg after removing the k scale (-2) modes and the neutral (eigenvalue 1) gauge/fiber modes is < 1 in 100% of instances; for orthonormal factors it is 0 (quadratic local convergence).
T3 (window): at exact fixed points with r+2 <= k <= min(2r, r^2-1) (obtained by refining sequential-ALS successes), Dg has an eigenvalue < -1 outside the scale modes in >= 95% of points (=> linear instability of the renormalized parallel map). Prior 70%.
T4 (a conjectured claim): the extra unstable eigenvalue equals exactly -2 (dim S1∩S2∩S3 > k) at >= 95% of window fixed points. Prior 40%.
T5 (k=r+1): among fixed points reached by successful parallel runs at k=r+1, >= 90% are linearly stable (no eigenvalue < -1 outside scale modes). Prior 50%.
T6 (sequential): at every tested fixed point, linearized sequential ALS has no eigenvalue of modulus > 1 + 1e-8 (Gauss–Seidel / alternating projections). Prior 85%.

## Decision rule (frozen)
GO for a paper iff (E1 & E2 hold in >= 80% of cells) AND (T3 holds) AND at least one of (a) local convergence at k=r, (b) window instability theorem, gets 2 independent certifications with no unresolved WRONG. Otherwise KILL (or downgrade to a short note).
