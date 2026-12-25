import csv

import matplotlib
matplotlib.use("Agg")        # draw straight to a file, no window
import matplotlib.pyplot as plt

CSV_PATH = "results/batch_speed.csv"
CHART_PATH = "results/batch_speed.png"

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
ENGINES = {                  # name in the CSV -> label, color, how far to nudge the label up or down
    "C++": ("My C++ engine (1 core)", "#257de0", 0),
    "Metal": ("My Metal engine (GPU)", "#f47230", 7),
    "PyTorch CPU": ("PyTorch, CPU", "#00b894", -2),
    "PyTorch GPU": ("PyTorch, GPU", "#f2a600", -9),
}


def read_medians(path):
    """The CSV -> {engine: (batch sizes, median microseconds)}."""
    lines = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            batches, times = lines.setdefault(row["engine"], ([], []))
            batches.append(int(row["batch"]))
            times.append(float(row["median_us"]))
    return lines


def main():
    lines = read_medians(CSV_PATH)
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    for engine, (label, color, nudge) in ENGINES.items():
        batches, times = lines[engine]
        ax.plot(batches, times, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1, label=label)
        ax.annotate(label, (batches[-1], times[-1]), xytext=(9, nudge), textcoords="offset points",
                    va="center", fontsize=9, color=INK)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(batches, [f"{batch:,}" for batch in batches])
    ax.set_yticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    for side in ax.spines.values():
        side.set_visible(False)

    ax.set_xlabel("Observations sent together (batch size)", color=MUTED)
    ax.set_ylabel("Median time for the whole batch (us, log scale)", color=MUTED)
    ax.set_title("My GPU engine passes my C++ engine at a batch of 64, but not PyTorch on the CPU", loc="left",
                 color=INK, fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper left", facecolor=SURFACE, edgecolor=SURFACE, framealpha=1, fontsize=9, labelcolor=INK)

    fig.savefig(CHART_PATH, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print(f"saved {CHART_PATH}")


if __name__ == "__main__":
    main()
