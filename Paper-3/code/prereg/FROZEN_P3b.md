# FROZEN_P3b — addendum predictions, written BEFORE these runs (after FROZEN_P3 scoring; time = mtime)
Motivation (from the linearization J = I - M*M, eigenvalues 1 - lambda, lambda in [0,3]): relaxed parallel ALS
F <- (1-w) F + w g(F) has linearization I - w M*M, eigenvalues 1 - w*lambda in [1-3w, 1]; for w < 2/3 no eigenvalue below -1.
Implementation: balanced gauge (each component's three column norms set to their geometric mean) before computing g and after mixing.
R1: w = 1/2, family G, n=24, r in {4,6,8}, k in {r+1, r+2, r+4, 2r}, 20 seeds, 3000 rounds: success >= 0.8 in >= 10 of 12 cells. Prior 55%.
R2: w = 0.8 (> 2/3), same r, k in {r+2, 2r}: success <= 0.2 in every cell. Prior 60%.
L1 (reconcile ASV25 sequential data): TensorLy parafac, init='random', n_iter_max=100, default tol, n=200, r=8, k in {8,16}, 10 seeds: mean relative error >= 0.05 at k=8. Prior 70%.
L2: TensorLy parafac started from our N(0,1) init (passed as CPTensor), n_iter_max=3000, tol=0: success (rel err <= 1e-6) >= 0.5 at k=8 and >= 0.7 at k=16. Prior 65%.
