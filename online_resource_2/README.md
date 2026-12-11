# Online Resource 2

Overparameterization Can Destabilize Parallel Alternating Least Squares
Xiang Li · Hanyang University ERICA · kkwanan77@gmail.com

The code directory contains the CPU implementations and their saved outputs.
Unzip the archive before use. In code/ run:

    python3 summarize_article.py
    python3 check_round_two.py
    python3 check_rate_window.py
    python3 check_relax_order.py
    python3 plot_residual_history.py
    python3 plot_rate_window.py

summarize_article.py is the entry point for the submitted article. It reads the
saved results, uses the article's display numbers, and counts each method,
rank, width and seed once. The two plot commands generate Figures 1 and
2, respectively. Their optional argument sets the output PDF path. The
original scripts used Python 3, NumPy, SciPy, SymPy, Matplotlib and TensorLy.

reproduce.py and the score_*.py scripts are historical summaries kept as they
were run for earlier drafts. Their headings use earlier display numbers (for
example, reproduce.py labels the original sweep "Table 2 / Fig 1"), and
score_v.py counts the repeated r=4, k=8 validation job twice.

To rerun the principal simulation batches, use

    python3 rerun_fresh.py OUTDIR

with a new directory OUTDIR outside code/. The wrapper copies the drivers, starts
with an empty OUTDIR/data/, and runs the principal batches, residual rechecks
and certificates before printing the current article summary. Allow several
CPU-hours. The historical p3_als.py appends to its output file. Use the fresh
directory wrapper for reruns. The figure scripts can also run separately. The
historical make_figures.py writes to a sibling fig/ directory that must exist.
It generated the earlier width sweep and rate figure.

## Map from results to inputs

- Table 2. validate.py, data/res_val.jsonl and summarize_article.py, which
  deduplicates the repeated r=4, k=8 job by method, rank, width and seed. Parenthesized stop counts are runs with an H hit, no W hit and final round T = itH + 201. H and W use their
  respective first observed hit. The round-two validation records store H. check_round_two.py uses the same
  seeds and SVD residual evaluation to report the mode-1 residual separately.
- Fig. 1 and Table S3. budget.py, budget_r2.py, data/res_budget*.jsonl and
  score_v8.py. The history figure uses the independent square-width file,
  res_budget_r2.jsonl. It contains the paired H and W traces used for the medians, pointwise min–max bands and final full-iterate ranges. For the
  one- and two-update reconstruction distances in Section 6.1, see
  code/diagnostics/. That directory contains the replay driver, run-level
  JSON lines, summary script, saved output and SHA-256 manifest. It also
  contains the independent count of early stops for Table 2. From that
  directory, run `sha256sum -c SHA256SUMS` to check the files.
- Original sweep and Table S2. p3_als.py and data/res_robust.jsonl. The
  round-two field r2 explicitly reconstructs the mode-1 proposal in the
  parallel arm. The sequential arm scores its last sequential block solve.
- Additional residual checks. explicit_check*.py, data/res_explicit_check*.jsonl
  and notes/EXPLICIT_RECHECK.md. verify_saved_flags.py replays the separate
  data/explicit_recheck_seeds2039.jsonl flags at their recorded stopping rounds.
- Spectra, multiplicities and rates. fixedpoints.py, jac.py, mult_table.py,
  prover2/fd_check.py, rawrelax.py, rate_mb.py, n125.py, n34.py. Figure 2 uses
  data/res_rate.jsonl and data/res_n125.jsonl. The retrospective script
  check_rate_window.py replays all rate starts, checks the historical fit
  window, and fits the last decade before the first crossing of 1e-9
  against the saved theoretical rate. In data/res_fixed.jsonl, the
  field n_open counts eigenvalues strictly between -2+1e-6 and -1-1e-6.
  Section 6.3 counts sequentially obtained numerical fits with n_open > 0.
- Sections 6.5 and 6.6. The exploratory paired factor-distance test and the orthogonal raw-factor control are in code/local_checks/. This directory includes both drivers, run-level traces, a summary, CPU timings and a SHA-256 manifest. Its README gives the reproduction commands.
- Prediction batch 2, R1 and R2. relax.py and data/res_relax.jsonl. relax.py
  also balances the three proposals before mixing, which the written protocol
  (prereg/FROZEN_P3b.md) does not specify. The retrospective script
  check_relax_order.py reruns all 340 distinct settings in both orders,
  checks the archived first-hit rounds, and prints both sets of cell counts.
  It takes about a minute on eight cores.
- Prediction batch 7 and first-hit continuations. ghost_explicit.py runs all
  three parts of batch 7 (prereg/FROZEN_V3.md): task A (G1 to G3) records the
  first H hit and stops at the tighter tolerance, task B is the planted-ghost
  rerun with explicit residuals, and task C is the noise-free control. Its
  output is data/res_ghostx.jsonl, and score_v3.py scores it. ghost_after.py
  is exploratory: it reruns the task A tensors and initializations to round
  3000 (data/res_ghost_after.jsonl).
- Further comparisons. Advance predictions cover asv_setting.py (batch 6,
  P1 to P3), tly.py and tly2.py (batches 2 and 9) and the robustness arms in
  p3_als.py (batch 1). kr_n12*.py and ghost_local.py are exploratory.
  ghost_local.py is the earlier planted-ghost sweep with the normal-equation
  check at 1e-12; its counts in data/ghost_local.txt (9, 4 and 2 of 10 at
  eps=1e-6) supplied the targets of batch 7, part B. JSON-lines files and
  small text or JSON outputs accompany the scripts in data/.
- Propositions 4.2 and 4.3. certificates.py works modulo 2**61-1, with exact
  rational cross-checks for the small ranks. In a directory containing data/
  run python3 certificates.py 10. The stored outputs are data/certificates.txt
  and data/certificates.json. Rational witnesses are in data/witness_*.txt;
  witness_dump.py writes their exact determinants to data/witness_matrices.txt.
- Prediction records. prereg/ contains all nine batches, their score records,
  and author-recorded hash files. The four designated predictions and two
  score sheets are supplied in their existing public redactions under
  prereg/redacted/. The public copies of batches 1, 4, 5 and 8 retain the predictions and thresholds. They omit internal labels and some attributions for follow-up questions. The recorded hash prefixes identify the originals.
  Historical section, theorem and figure numbers in frozen files refer to
  earlier drafts. The complete outcome ledger is in Online Resource 1.
