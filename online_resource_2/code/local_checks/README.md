# Local factor tests

Both CPU checks are exploratory. Run these commands from this directory after extracting Online Resource 2.

    python3 perturbed_fits.py > replay.jsonl
    python3 clean_factor_rate.py > replay_rate.json
    python3 summarize.py
    sha256sum -c SHA256SUMS

The summary reads the archived raw files. The two replay commands produce separate files for comparison. Both drivers use the parent directory's archived block solver.

- Section 6.5 uses the 60 overparameterized N1 construction starts from ../data/res_n125.jsonl. The driver checks the fit status against every original record and repeats the Gaussian perturbation in ../n125.py. It runs w=1 and w=1/2 from the same perturbed ordered unit factors, measuring the product Frobenius distance to the normalized numerical fit from round 0 until the first distance greater than 0.001 or round 100. This is an observation radius chosen for this comparison. Each line of perturbed_fits.jsonl identifies rank, width, seed and construction status. A successful construction also has its residual, normalized design condition measure and both distance histories. Three starts never produced a fit at the prescribed construction tolerance.
- Section 6.6 uses the orthogonal two-term example of Section 1.1. The positive common diagonal form is preserved by the raw half-damped iteration, so the three identity matrices are the reference for factor error. clean_factor_rate.json stores the Gram spectrum at the identities and the joint Frobenius errors for rounds 0 through 20. The script extracts the positive Gram spectrum with the same numerical cutoff as the rate study.

The .time files record single-process user, system and elapsed seconds. Small floating-point differences across linear algebra implementations are possible.
