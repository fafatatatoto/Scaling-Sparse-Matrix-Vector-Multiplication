#!/usr/bin/env python3
"""Figures for the README, one message each, from the PACE results.

usage: plot_readme.py [RESULTS_DIR] [PLOT_DIR]

plots/readme_roofline.png   serial SpMV on the roofline, colored by whether
                            the matrix fits in one L3 slice
plots/readme_openmp.png     minimum memory traffic rate of static OpenMP SpMV against
                            threads, next to the measured DRAM read bandwidth
plots/readme_mpi.png        time per SpMV against processes for row, column
                            and 2D partitions, on a banded and an irregular matrix
plots/readme_reorder.png    speedup of each reordering over the original order
                            on the three large matrices, 1 and 16 processes

Repeats are reduced to their median. Colors are the first three slots of the
dataviz reference palette (validated together); gray marks the context.
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY = "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2,
    "axes.titlesize": 12,
    "axes.titlecolor": TEXT,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def stem(path):
    return Path(path).stem


def roofline(results, out):
    roofs = read(results / "machine_pace_roof.csv")
    peak = statistics.median(float(r["peak_gflops"]) for r in roofs)
    bandwidth = statistics.median(float(r["read_gbps"]) for r in roofs)
    slice_mb = 32
    rows = [r for r in read(results / "table1_pace.csv") if r["matrix"] != "dense"]
    m2 = {r["matrix"]: float(r["working_set_mb"]) for r in read(results / "table_m2_pace.csv")}

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xs = [0.03, peak / bandwidth, 10]
    ax.plot(xs, [min(peak, x * bandwidth) for x in xs], color=TEXT2, linewidth=2)
    ax.text(0.45, 0.45 * bandwidth * 0.42, f"memory bandwidth, 1 core ({bandwidth:.0f} GB/s)",
            color=TEXT2, rotation=27, rotation_mode="anchor", fontsize=10)
    ax.text(9.5, peak * 1.12, f"peak, 1 core ({peak:.0f} Gflop/s)", color=TEXT2, ha="right", fontsize=10)

    groups = {True: ([], []), False: ([], [])}
    points = {}
    for r in rows:
        points[r["matrix"]] = (float(r["ai_x_reused"]), float(r["gflops"]))
        small = m2.get(r["matrix"], 0) <= slice_mb
        groups[small][0].append(float(r["ai_x_reused"]))
        groups[small][1].append(float(r["gflops"]))
    ax.scatter(*groups[True], s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3,
               label=f"matrix fits in one {slice_mb} MiB L3 slice")
    ax.scatter(*groups[False], s=60, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3,
               label=f"matrix larger than one L3 slice")

    large = [m for m in points if m2.get(m, 0) > slice_mb]
    x, y = points[large[0]]
    ax.annotate(", ".join(large), (x, y), xytext=(x * 1.5, y * 0.55), color=TEXT, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": TEXT2, "linewidth": 0.8})
    x, y = points["scircuit"]
    ax.annotate("scircuit (irregular access to x)", (x, y), xytext=(x * 0.32, y * 0.5), color=TEXT,
                fontsize=9, arrowprops={"arrowstyle": "-", "color": TEXT2, "linewidth": 0.8})

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.03, 10)
    ax.set_ylim(0.3, 150)
    ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10], ["0.03", "0.1", "0.3", "1", "3", "10"])
    ax.set_yticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_xlabel("arithmetic intensity (flop/byte)")
    ax.set_ylabel("Gflop/s")
    ax.set_title("Serial SpMV sits far below the compute peak")
    ax.legend(loc="upper left")
    fig.savefig(out)
    plt.close(fig)


def openmp(results, out):
    rate = defaultdict(list)
    for r in read(results / "m2_pace.csv"):
        if r["kernel"] == "omp" and r["schedule"].startswith("static"):
            rate[(stem(r["matrix"]), int(r["threads"]))].append(float(r["gbps_x_reused"]))
    roof = defaultdict(list)
    for r in read(results / "machine_m2_pace_roof.csv"):
        roof[int(r["stream_threads"])].append(float(r["read_gbps"]))
    threads = sorted(roof)
    matrices = [("pdb1HYS", BLUE), ("consph", ORANGE), ("cant", AQUA)]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ys = [statistics.median(roof[t]) for t in threads]
    ax.plot(threads, ys, color=TEXT2, linewidth=2, linestyle=(0, (4, 3)))
    ax.text(threads[-1] * 1.08, ys[-1], "memory\nbandwidth", color=TEXT2, va="center", fontsize=10)
    for matrix, color in matrices:
        ts = [t for t in threads if rate.get((matrix, t))]
        ax.plot(ts, [statistics.median(rate[(matrix, t)]) for t in ts], color=color, linewidth=2, marker="o",
                markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=matrix)
    ax.axvspan(6, threads[-1] * 1.05, color="#f4f4f4", zorder=0)
    ax.text(7, 9, "above the line: data comes partly from cache", color=TEXT2, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ticks = [t for t in threads if t in (1, 2, 4, 8, 16, 32, 64)]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"])
    ax.minorticks_off()
    ax.set_xlim(0.85, threads[-1] * 1.9)
    ax.set_ylim(7, 1300)
    ax.set_xlabel("OpenMP threads (static schedule)")
    ax.set_ylabel("GB/s")
    ax.set_title("Up to 4 threads SpMV runs at memory bandwidth; beyond that, caches help")
    ax.legend(loc="upper left", title="minimum traffic of SpMV on", title_fontsize=10, alignment="left")
    fig.savefig(out)
    plt.close(fig)


def mpi(results, out):
    times = defaultdict(list)
    for r in read(results / "m4_pace.csv"):
        times[(stem(r["matrix"]), r["scheme"], int(r["ranks"]))].append(float(r["time_s"]) * 1e3)
    schemes = [("row", "1D row", BLUE), ("col", "1D column", ORANGE), ("2d", "2D", AQUA)]
    panels = [("cant", "cant (banded)"), ("cage12", "cage12 (irregular)")]
    ranks = sorted({k[2] for k in times})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (matrix, title) in zip(axes, panels):
        ends = []
        for scheme, label, color in schemes:
            ys = [statistics.median(times[(matrix, scheme, p)]) for p in ranks]
            ax.plot(ranks, ys, color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=label)
            ends.append([ys[-1], label])
        top = max(statistics.median(v) for k, v in times.items() if k[0] == matrix)
        values = sorted(y for y, _ in ends)
        if all(b - a > 0.08 * top for a, b in zip(values, values[1:])):
            for y, label in ends:
                ax.text(ranks[-1] * 1.08, y, label, color=TEXT, va="center", fontsize=10)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ranks, [str(p) for p in ranks])
        ax.minorticks_off()
        ax.set_xlim(ranks[0] * 0.85, ranks[-1] * 1.6)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("MPI processes")
        ax.set_title(title)
    axes[0].set_ylabel("ms per SpMV")
    axes[0].legend(loc="upper right", title="partition", title_fontsize=10, alignment="left")
    fig.suptitle("1D row is fastest on a banded matrix; 2D wins on an irregular one at 8+ processes",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def reorder(results, out):
    times = defaultdict(list)
    for r in read(results / "m5_pace_large.csv"):
        key = (stem(r["matrix"]), r["reorder"], int(r["ranks"]))
        times[key].append(float(r["compute_s"] if r["ranks"] == "1" else r["time_s"]))
    matrices = list(dict.fromkeys(k[0] for k in times))
    orders = [("rcm", "RCM"), ("gp", "graph partitioning"), ("gray", "Gray"), ("degree", "degree"),
              ("random", "random")]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, p, title in zip(axes, (1, 16), ("1 process", "16 processes")):
        labels = []
        for i, (order, label) in enumerate(orders):
            speedups = sorted(statistics.median(times[(m, "none", p)]) / statistics.median(times[(m, order, p)])
                              for m in matrices)
            mid = statistics.median(speedups)
            color = BLUE if order in ("rcm", "gp") else GRAY
            ax.barh(i, mid, height=0.6, color=color)
            ax.plot([speedups[0], speedups[-1]], [i, i], color=TEXT, linewidth=1.2)
            labels.append((i, max(mid, speedups[-1]), f"{mid:.1f}×"))
        ax.axvline(1, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_yticks(range(len(orders)), [label for _, label in orders])
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(ax.get_xlim()[1], 3) * 1.12)
        pad = 0.02 * ax.get_xlim()[1]
        for i, x, text in labels:
            ax.text(max(x, 1) + pad, i, text, va="center", color=TEXT, fontsize=10)
        ax.set_xlabel("speedup over the original order")
        ax.set_title(title)
    axes[0].invert_yaxis()
    fig.suptitle("On M6, NLR and AS365, RCM and graph partitioning pay off; the others barely move",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, -0.04, "Bar: median of the three matrices. Line: their range. Dashed: no change.",
             color=TEXT2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> int:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    plots = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("plots")
    roofline(results, plots / "readme_roofline.png")
    openmp(results, plots / "readme_openmp.png")
    mpi(results, plots / "readme_mpi.png")
    reorder(results, plots / "readme_reorder.png")
    print(f"wrote {plots}/readme_roofline.png, readme_openmp.png, readme_mpi.png, readme_reorder.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
