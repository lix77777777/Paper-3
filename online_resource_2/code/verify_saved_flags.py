"""Replay the 63 n=24 flagged runs in the saved explicit-recheck ledger."""
import json
from pathlib import Path
from explicit_check import runA

def main():
    source = Path(__file__).parent / "data/explicit_recheck_seeds2039.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    for row in rows:
        job = (row["n"], row["r"], row["k"], row["seed"], "par")
        check = runA(job)
        if check["it"] != row["it"] or check["explicit"] > 1e-6:
            raise RuntimeError(f"Recheck differs for {job}: {check}")
        print(job, check["it"], check["explicit"])
    print(f"Confirmed {len(rows)} flags at their recorded rounds.")

if __name__ == "__main__":
    main()
