"""Rerun the simulation batches from an empty data directory.

    python3 rerun_fresh.py OUTDIR

OUTDIR must be a new directory outside this code tree. The frozen drivers and
prediction records are copied there. All numerical inputs for subsequent
batches and the final article summary are generated in the copy.
"""
from pathlib import Path
import shutil
import subprocess
import sys


# Commands and worker counts for the principal batches follow reproduce.py.
# n34 reads the new raw results; the n=12 checks use the new spectra.
BATCHES = (
    ("p3_als.py", "res_robust.jsonl", "6"),
    ("fixedpoints.py", "res_fixed.jsonl", "4"),
    ("relax.py", "res_relax.jsonl"),
    ("tly.py", "res_tly.jsonl"),
    ("rawrelax.py", "res_raw.jsonl"),
    ("rate_mb.py", "res_rate.jsonl"),
    ("n125.py", "res_n125.jsonl", "4"),
    ("n34.py",),
    ("ghost.py", "res_ghost.jsonl"),
    ("validate.py", "res_val.jsonl", "5"),
    ("ghost_explicit.py", "res_ghostx.jsonl", "3"),
    ("ghost_after.py", "res_ghost_after.jsonl"),
    ("asv_setting.py",),
    ("kr_spectrum.py",),
    ("kr_n12.py",),
    ("kr_n12_relax.py",),
    ("budget.py", "res_budget.jsonl", "8"),
    ("budget_r2.py", "res_budget_r2.jsonl", "6"),
    ("tly2.py", "res_tly2.jsonl"),
    ("prover2/fd_check.py", "fd_check.jsonl"),
    ("prover2/targetB.py", "tB.jsonl"),
    ("unnorm_drift.py",),
    ("explicit_check.py", "res_explicit_check.jsonl"),
    ("explicit_check2.py", "res_explicit_check2.jsonl"),
    ("explicit_check3.py", "res_explicit_check3.jsonl"),
)


def rerun(out):
    here = Path(__file__).resolve().parent
    out = out.resolve()
    if out == here or here in out.parents:
        sys.exit("OUTDIR must lie outside the code directory")
    if out.exists():
        sys.exit(f"OUTDIR must be new: {out}")
    shutil.copytree(here, out, ignore=shutil.ignore_patterns("data", "__pycache__"))
    data = out / "data"
    data.mkdir()
    for script, *args in BATCHES:
        print("Running", script, *args, flush=True)
        subprocess.run([sys.executable, out / script, *args], cwd=data, check=True)
    for script, args, log in (
        ("ghost_local.py", [], "ghost_local.txt"),
        ("witness_r2.py", [], "witness_r2.txt"),
        ("witness_dump.py", [], None),
        ("certificates.py", ["10"], "certificates.txt"),
    ):
        command = [sys.executable, out / script, *args]
        if log is None:
            subprocess.run(command, cwd=out, check=True)
        else:
            with (data / log).open("w") as stream:
                subprocess.run(command, cwd=out, stdout=stream, check=True)
    subprocess.run([sys.executable, out / "summarize_article.py"], cwd=out, check=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rerun(Path(sys.argv[1]))
