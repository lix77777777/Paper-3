Redacted copy: internal working labels removed; predictions, thresholds and tests unchanged. SHA-256 of the original (withheld until after review): 16bf500ca0940feafae7e38e62ad8cde98b183ec4a7eb27dcf50af36dab143bd.

# FROZEN_R2 — written BEFORE any of these runs (follow-up questions)
Maps: raw relaxed f_w (as FROZEN_R); normalized-space relaxation  hf_w(q) = N((1-w) q + w N(g(q))), N = unit-normalize every column, q has unit columns.
Instances: family G, n=24 unless stated, seeds as before.
Spectral quantities at a nondegenerate exact point (core coordinates): S_i = range J_i, P = span{tau_j}, Q_i = S_i ⊖ P, W=[U1 U2 U3] (orthonormal bases of Q_i); lmax = lambda_max(W^T W); w* := 2/lmax.

N1 (dichotomy, local): fixed points from converged raw w=0.5 runs (normalized). Perturb q by 1e-6 (random, renormalized), run hf_w 3000 steps; "local stable" = distance of residual to 0 shrinks by 1e3.
 N1a k=r (r in {4,6}, 10 seeds each): lmax<3 strictly (lmax <= 3-1e-6) in 20/20; hf_w stable for w = (2/3+w*)/2 in >= 18/20 and unstable for w = min(w*+0.05, 0.98) in >= 18/20 (skip instance if w*+0.05 >= 1; count reported).
 N1b k in {r+1, r+2, 2r} (r in {4,6}, 10 seeds each): lmax >= 3-1e-8 in 100%; hf_w unstable at w=0.7 in >= 95% and stable at w=0.5 in >= 90%.
N2 (corrected Morse–Bott test at generic limits): at >= 90% of 30 nondegenerate limits (k in {r+1,r+2,2r}, r in {4,5}) the second-order obstruction Pi_{(Ran J)perp} D2Phi[h,h'] vanishes (relative 1e-8) for all h,h' in ker J, AND rank J at 5 nearby exact points (obtained by Gauss–Newton projection from 1e-4 perturbations) equals rank J at the limit. Prior 65%.
N3 (budget): w=0.5 raw map, (r,k) in {(6,12),(8,16)}, the seeds that failed at 5000 rounds, rerun to 100000 rounds: >= 80% reach 1e-6.
N4 (k=r control): raw map w in {0.75,0.9}, r in {4,6}, k=r, 40 seeds: full-iterate success <= 0.05.
N5 (global, normalized-space relaxation): hf_w, w=0.5, r in {4,6}, k in {r, r+1, r+2, 2r}, 40 seeds, 5000 rounds, success = half-update residual <= 1e-6: success >= 0.8 at every k in {r, r+1, r+2}.
