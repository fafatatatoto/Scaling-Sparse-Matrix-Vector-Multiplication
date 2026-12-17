#!/usr/bin/env python3
"""Milestone 2 exercise A: GFLOP/s against schedule and chunk size.

Input is a run_m2.sh CSV, normally from
  TAG=chunks THREADS="4 6 8" SCHEDULES="static dynamic,1 ..." ./scripts/run_m2.sh

One panel per matrix. The x axis lists the schedules in the order they first
appear in the CSV (so in SCHEDULES order). One line per thread count. The y
axis is GFLOP/s, not speedup: schedules are compared at the same thread count,
so dividing by the serial run would only add the serial run's own noise to
every point. The serial median is drawn as a dashed line, with its min-max as
a grey band. Repeats are reduced to the median, with min-max bars, the same
way as plot_m2.py.

guided shows as "guided,1": libgomp reports the default guided chunk as 1.
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: plot_m2_chunks.py results/m2_chunks.csv plots/m2_chunks.png", file=sys.stderr)
        return 2

    with open(sys.argv[1], newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print("csv has no rows", file=sys.stderr)
        return 1

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed", file=sys.stderr)
        return 1

    groups = defaultdict(list)
    schedules = []
    for r in rows:
        name = Path(r["matrix"]).stem
        if r["kernel"] == "serial":
            groups[(name, "serial", 1)].append(float(r["gflops"]))
        elif r["kernel"] == "omp":
            if r["schedule"] not in schedules:
                schedules.append(r["schedule"])
            groups[(name, r["schedule"], int(r["threads"]))].append(float(r["gflops"]))

    def med(values):
        ordered = sorted(values)
        return ordered[len(ordered) // 2]

    names = list(dict.fromkeys(key[0] for key in groups if key[1] == "serial"))
    threads = sorted({key[2] for key in groups if key[1] != "serial"})
    if not names or not schedules:
        print("need serial rows and omp rows", file=sys.stderr)
        return 1

    cols = min(4, len(names))
    nrows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.8 * cols, 3.3 * nrows), squeeze=False)
    cmap = plt.get_cmap("viridis")
    xs = list(range(len(schedules)))
    for index, name in enumerate(names):
        ax = axes[index // cols][index % cols]
        serial = groups[(name, "serial", 1)]
        base = med(serial)
        ax.axhspan(min(serial), max(serial), color="#cccccc", alpha=0.4, linewidth=0)
        ax.axhline(base, color="#666666", linestyle="--", linewidth=1, label="serial")
        for k, t in enumerate(threads):
            mid, low, high, used = [], [], [], []
            for x, s in zip(xs, schedules):
                values = groups.get((name, s, t))
                if not values:
                    continue
                m = med(values)
                used.append(x)
                mid.append(m)
                low.append(m - min(values))
                high.append(max(values) - m)
            color = cmap(k / max(1, len(threads) - 1) * 0.85)
            ax.errorbar(used, mid, yerr=[low, high], marker="o", markersize=3, capsize=2,
                        elinewidth=0.8, color=color, label=f"{t} threads")
        ax.set_xticks(xs)
        ax.set_xticklabels(schedules, rotation=45, ha="right", fontsize=7)
        ax.set_ylim(bottom=0)
        ax.set_title(name, fontsize=10)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        if index % cols == 0:
            ax.set_ylabel("GFLOP/s")
    for index in range(len(names), nrows * cols):
        axes[index // cols][index % cols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle("Schedule and chunk size (median, bars min-max)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))

    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
