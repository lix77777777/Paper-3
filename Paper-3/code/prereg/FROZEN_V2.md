# FROZEN_V2: parallel ALS in the earlier experimental setting (written before asv_setting.py exists)
Setting: n=200, r=8, family G (seeds [4242,1,3,200,8,s]), N(0,1) init, paper's normalized parallel ALS (identical half-update residuals to the unnormalized Algorithm 1 of asv25), s=0..9, k in {8,10}, budget 300 rounds, success = best half-update relative residual <= 1e-6 (explicit residual recheck at the end).
P1 k=r=8: at least 8/10 succeed within 300 rounds.
P2 k=8: at most 5/10 succeed within 20 rounds.
P3 k=r+2=10: 0/10 succeed within 300 rounds.
