# FROZEN_R — rescue-stage predictions, written BEFORE any rescue run (time = mtime + sha256 log)
Map (exactly the analysed one): raw relaxed Jacobi ALS  p <- (1-w) p + w g(p), g = parallel ALS (min-norm LS), NO normalization or balancing anywhere.
Instances: family G (A,B,C iid N(0,1/n)), n=24, Gaussian N(0,1) init (seeded as in s4/p3). Success: half-update OR full-iterate relative residual <= 1e-6 within 5000 rounds. Report both.
Degenerate limit := min over the three Khatri–Rao matrices of sigma_min/sigma_max < 1e-4 at the final iterate.

F1: w=0.5, r in {4,6,8}, k in {r+1, r+2, r+4, 2r} (11 distinct cells), 40 seeds: full-iterate success >= 0.8 in >= 9 of 11 cells, and >= 90% of successes end at NON-degenerate limits. Prior 60%.
F2 (sharp threshold at w=2/3): w in {0.6, 0.75, 0.9}, r in {4,6}, k in {r+2, 2r}, 40 seeds: full-iterate success through NON-degenerate limits >= 0.7 for w=0.6, and <= 0.1 for w=0.75 and w=0.9 in every cell. Prior 55%.
F3 (rate = theory): for 20 converged w=0.5 runs, the empirical linear rate of the full residual over the last decade before 1e-9 is within 15% of max{|1 - w*lam| : lam nonzero eigenvalue of M*M at the limit}. Prior 60%.
F4 (Morse–Bott): at >= 95% of 40 non-degenerate exact limits, rank dPhi(p) equals rank dPhi at 5 random points within distance 1e-3 of p (i.e. the fiber is locally a manifold with tangent ker dPhi = ker M). Prior 50%.
F5 (k=r baseline): w=0.5 at k=r succeeds >= 0.9 (r in {4,6,8}).
Decision for Priority 1: if F1 and F4 hold, attempt the theorem "for 0<w<2/3 the raw relaxed map converges locally linearly to non-degenerate exact decompositions, for every r<k<=r^2; for 2/3<w<=1 every such point is unstable".
