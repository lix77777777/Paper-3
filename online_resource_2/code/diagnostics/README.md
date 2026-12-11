# Diagnostics (scripts, outputs and hashes)

Run from code/diagnostics/ of Online Resource 2 (the parent directory .. is code/). CPU only.

1. count_censored.py reads ../data/res_val.jsonl (no simulation) and counts, per cell of
   Table 2 of the article, the undamped parallel runs that stopped 201 rounds after their
   first H hit without a W hit. Output: count_censored.out.
       python3 count_censored.py ../data/res_val.jsonl

2. fig1_period2.py reruns the 40 square-width runs of Fig. 1 (same seeds, solver and
   3000-update budget as budget.py and budget_r2.py) and records, at the pre-update checks 2001-3000,
   how far the refitted reconstruction moves in one and in two updates (Section 6.1).
   summarize_period2.py compares the rerun with the archived traces in
   ../data/res_budget_r2.jsonl (maximum deviation of H and W: 0.0) and summarizes it.
   Outputs: fig1_period2.jsonl, summarize_period2.out.
       python3 fig1_period2.py .. replay.jsonl 4
       python3 summarize_period2.py replay.jsonl ../data/res_budget_r2.jsonl
   The archived replay used four workers and about 6 CPU-minutes. replay.time
   records user, system and elapsed seconds. The sec field and the order of
   the JSON lines depend on scheduling. Compare scientific fields by rank and seed.

SHA256SUMS lists the SHA-256 hashes of the other files in this directory.
