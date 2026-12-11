"""Plot the raw-damping rate estimates and the normalized spectral windows (Fig. 2)."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", nargs="?", default="rate_window.pdf")
args = parser.parse_args()
data = Path(__file__).parent / "data"
def read(name):
    return [json.loads(line) for line in (data/name).read_text().splitlines()]

rates = [x for x in read("res_rate.jsonl") if x.get("conv")]
windows = [x for x in read("res_n125.jsonl") if x["task"] == "N1" and x.get("conv")]
exact = [x["lmax"] for x in windows if x["r"] == x["k"]]
wider = [x["lmax"] for x in windows if x["r"] < x["k"]]
fig, (spectrum, rate) = plt.subplots(1, 2, figsize=(5.3,2.25), layout="constrained")
rate.scatter([x["theory_rate"] for x in rates], [x["emp_rate"] for x in rates],
             s=12, facecolor="none", edgecolor="#245778", linewidth=.8)
rate.axline((.8,.8), slope=1, color=".4", linestyle="--", linewidth=.7)
rate.set(xlabel="Estimated clean-fiber bound\non factor convergence", ylabel="Fitted residual decay rate")
spectrum.hist(exact, bins=12, color="#4a738b", label="$k=r$")
spectrum.axvline(3, color="#8d441e", linestyle="--", lw=1.6,
              label=f"$k>r$ ({len(wider)} fits)")
spectrum.set(xlabel=r"$\lambda_{\max}$", ylabel="Count at exact width")
spectrum.legend(loc="upper center", fontsize=7, frameon=False)
for ax in (spectrum, rate):
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
fig.savefig(args.output)
