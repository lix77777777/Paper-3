"""Square-width proposal and full-iterate residuals from the saved Figure 1 histories."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def plot(output):
    path = Path(__file__).parent / "data" / "res_budget_r2.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    fig = plt.figure(figsize=(5.25, 1.86))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.65, 1.65, .97],
                            left=.105, right=.98, bottom=.25, top=.83, wspace=.28)
    final_ax = fig.add_subplot(grid[2])
    colors = ("#245778", "#8d441e")

    for col, rank in enumerate((3, 4)):
        group = sorted((x for x in records if x["r"] == rank), key=lambda x: x["seed"])
        assert [x["seed"] for x in group] == list(range(20))
        history = np.array([x["hist"] for x in group])
        rounds = history[0, :, 0]
        assert np.all(history[:, :, 0] == rounds) and rounds[-1] == 3000
        ax = fig.add_subplot(grid[col])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(1e-6, color=".36", ls=":", linewidth=.8)
        for index, (color, label, marker, line) in enumerate(
            zip(colors, ("$H$", "$W$"), ("o", "s"), ("-", "--")), start=1
        ):
            for mask in (rounds <= 5, rounds >= 100):
                x, values = rounds[mask], history[:, mask, index]
                ax.fill_between(x, values.min(axis=0), values.max(axis=0),
                                color=color, alpha=.20, linewidth=0)
                mark = [i for i, t in enumerate(x) if t <= 5 or t == 100 or t % 500 == 0]
                ax.plot(x, np.median(values, axis=0), linestyle=line, marker=marker,
                        markevery=mark, markersize=2.8, lw=1.0, color=color,
                        label=label if x[0] == 1 else None)
        ax.set(xlim=(.77, 4600), ylim=(3e-16, 4), title=f"$r={rank}$", xlabel="Round")
        ax.set_xticks([1, 5, 100, 3000], ["1", "5", "100", "3000"])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_yticks([1e-15, 1e-9, 1e-6, 1])
        ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
        if col == 0:
            ax.set_ylabel("Relative residual")
            ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=7,
                      handlelength=1.2, handletextpad=.35, columnspacing=.6)
        else:
            ax.tick_params(axis="y", labelleft=False)
        final = 100 * history[:, -1, 2]
        low, med, high = np.percentile(final, [0, 50, 100])
        final_ax.vlines(col, low, high, lw=1.4, color=colors[1])
        final_ax.plot([col, col], [low, high], "_", color=colors[1], markersize=7)
        final_ax.plot(col, med, "s", color=colors[1], markersize=3.5)
        for end, offset, align in ((high, 2, "bottom"), (low, -2, "top")):
            final_ax.annotate(f"{end:.0f}%", (col, end), xytext=(0, offset),
                              textcoords="offset points", ha="center", va=align,
                              fontsize=6.5, color=colors[1])
    final_ax.set(xlim=(-.55, 1.55), ylim=(0, 102), title="$W$ at round 3000", xlabel="Rank")
    final_ax.set_xticks([0, 1], ["3", "4"])
    final_ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    for ax in fig.axes:
        ax.tick_params(labelsize=7, length=2.5)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.title.set_size(8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default="residual_history.pdf")
    plot(parser.parse_args().output)
