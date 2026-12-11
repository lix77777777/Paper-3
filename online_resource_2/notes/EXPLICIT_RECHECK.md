# CPU explicit recheck of previously unrechecked n=24 flags (2026-11-23, Asia/Seoul)

Protocol: same tensors and initializations as the original sweep (p3_als.truth/init seeds),
normalized parallel ALS, stop at the first round whose normal-equation residual is <= 1e-6,
and compute the explicit best half-update residual at that same iterate. Jobs finished in 1.2s on CPU.

k=r, seeds 20-39: all 60 flagged successes confirmed (20/20 at each of r=4,6,8).
Together with validation seeds 0-19 and the earlier n=48 recheck, all 179/180 k=r successes are now explicitly confirmed.

k=r+2 flagged successes, also confirmed:
- (r,k,seed)=(6,8,33): it=762, normal=9.771026e-07, explicit=9.772882e-07
- (r,k,seed)=(8,10,23): it=2683, normal=5.285495e-07, explicit=5.287302e-07
- (r,k,seed)=(8,10,39): it=241, normal=7.241371e-07, explicit=7.244458e-07
