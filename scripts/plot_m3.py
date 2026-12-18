#!/usr/bin/env python3
"""Milestone 3 plots and table from results/m3.csv.

usage: plot_m3.py M3_CSV MACHINE_CSV PLOT_DIR TABLE_CSV [PREFIX]

plots/<prefix>_gflops.png  one panel per matrix: GFLOP/s against block size,
                           one line per (kernel, threads); the dashed line of
                           the same color is CSR at that thread count. The
                           tick labels carry the fill ratio f.
plots/<prefix>_model.png   measured speedup over CSR (same thread count)
                           against the model byte ratio
                             CSR bytes / BCSR bytes   (bytes_x_reused)
                           for the fastest BCSR kernel present. Points on the
                           diagonal behave as "time = bytes / bandwidth".
results/table_m3.csv       one row per matrix and block size

GFLOP/s counts 2 * nnz for every kernel: fill zeros are not useful work.
Repeats are reduced as in plot_m2.py: the run with the median GFLOP/s, with
the group's min and max as error bars.
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

KERNEL_STYLE = {"bcsr": "--", "bcsr_unrolled": "-"}
THREAD_COLORS = ["#3d5a80", "#c44536", "#5b8e7d", "#8d6a9f", "#b8860b"]


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def median_row(group):
    ordered = sorted(group, key=lambda r: float(r["gflops"]))
    row = dict(ordered[len(ordered) // 2])
    row["_min"] = float(ordered[0]["gflops"])
    row["_max"] = float(ordered[-1]["gflops"])
    row["_count"] = len(ordered)
    return row


def short(path):
    return Path(path).stem


def block_key(block):
    r, c = block.split("x")
    return (int(r) * int(c), int(r), int(c))


def main() -> int:
    if len(sys.argv) not in (5, 6):
        print(__doc__, file=sys.stderr)
        return 1
    m3_path, _machine_path, plot_dir, table_path = sys.argv[1:5]
    prefix = sys.argv[5] if len(sys.argv) == 6 else "m3"

    groups = defaultdict(list)
    for r in read(m3_path):
        groups[(short(r["matrix"]), r["kernel"], r["block"], int(r["threads"]))].append(r)
    runs = {key: median_row(g) for key, g in groups.items()}

    matrices = list(dict.fromkeys(key[0] for key in runs))
    threads = sorted({key[3] for key in runs})
    kernels = [k for k in KERNEL_STYLE if any(key[1] == k for key in runs)]
    blocks = sorted({key[2] for key in runs if key[2] != "csr"}, key=block_key)

    def run(matrix, kernel, block, t):
        return runs.get((matrix, kernel, block, t))

    def csr(matrix, t):
        return run(matrix, "omp", "csr", t)

    def fill_of(matrix, block):
        for k in kernels:
            for t in threads:
                row = run(matrix, k, block, t)
                if row:
                    return float(row["fill_ratio"])
        return math.nan

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---- GFLOP/s per matrix ------------------------------------------------
    cols = 4
    rows_n = math.ceil(len(matrices) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.6 * rows_n), squeeze=False)
    xs = list(range(len(blocks)))
    for index, matrix in enumerate(matrices):
        ax = axes[index // cols][index % cols]
        for ti, t in enumerate(threads):
            color = THREAD_COLORS[ti % len(THREAD_COLORS)]
            base = csr(matrix, t)
            if base:
                ax.axhline(float(base["gflops"]), color=color, linestyle=":", linewidth=1.2,
                           label=f"CSR, {t} thr")
            for k in kernels:
                ys, lo, hi, px = [], [], [], []
                for x, b in zip(xs, blocks):
                    row = run(matrix, k, b, t)
                    if row:
                        g = float(row["gflops"])
                        px.append(x)
                        ys.append(g)
                        lo.append(g - row["_min"])
                        hi.append(row["_max"] - g)
                if ys:
                    ax.errorbar(px, ys, yerr=[lo, hi], color=color, linestyle=KERNEL_STYLE[k], marker="o",
                                markersize=3, linewidth=1.2, capsize=2, label=f"{k}, {t} thr")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{b}\nf={fill_of(matrix, b):.2f}" for b in blocks], fontsize=7)
        ax.set_title(matrix, fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)
        if index % cols == 0:
            ax.set_ylabel("GFLOP/s (2·nnz)")
    for index in range(len(matrices), rows_n * cols):
        axes[index // cols][index % cols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    gflops_png = Path(plot_dir) / f"{prefix}_gflops.png"
    fig.savefig(gflops_png, dpi=130)
    plt.close(fig)

    # ---- model byte ratio vs measured speedup -----------------------------
    best_kernel = "bcsr_unrolled" if "bcsr_unrolled" in kernels else (kernels[0] if kernels else None)
    table = []
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    markers = ["o", "s", "^", "v", "D", "P", "X", "*"]
    lim = 1.0
    for ti, t in enumerate(threads):
        color = THREAD_COLORS[ti % len(THREAD_COLORS)]
        first = True
        for bi, b in enumerate(blocks):
            px, py = [], []
            for matrix in matrices:
                base = csr(matrix, t)
                row = run(matrix, best_kernel, b, t) if best_kernel else None
                if not (base and row):
                    continue
                ratio = float(base["bytes_x_reused"]) / float(row["bytes_x_reused"])
                speedup = float(row["gflops"]) / float(base["gflops"])
                px.append(ratio)
                py.append(speedup)
                lim = max(lim, ratio, speedup)
            if px:
                ax.scatter(px, py, color=color, marker=markers[bi % len(markers)], s=28, alpha=0.85)
                if first:
                    ax.scatter([], [], color=color, marker="s", s=28, label=f"{t} threads")
                    first = False
    # Legend proxies: color = thread count (above), shape = block size (grey).
    for bi, b in enumerate(blocks):
        ax.scatter([], [], color="#777777", marker=markers[bi % len(markers)], s=28, label=b)
    lim *= 1.1
    ax.plot([0, lim], [0, lim], color="#999999", linestyle=":", linewidth=1, label="speedup = byte ratio")
    ax.axhline(1, color="#cccccc", linewidth=0.8)
    ax.axvline(1, color="#cccccc", linewidth=0.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("model byte ratio  CSR bytes / BCSR bytes   (>1: BCSR reads less)")
    ax.set_ylabel(f"measured speedup  {best_kernel} / CSR")
    ax.set_title("Does reading fewer bytes make it faster?", fontsize=10)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    model_png = Path(plot_dir) / f"{prefix}_model.png"
    fig.savefig(model_png, dpi=130)
    plt.close(fig)

    # ---- table -------------------------------------------------------------
    columns = ["matrix", "block", "fill_ratio", "model_byte_ratio"]
    for k in kernels:
        for t in threads:
            columns.append(f"{k}_T{t}_speedup")
    for matrix in matrices:
        for b in blocks:
            entry = {"matrix": matrix, "block": b, "fill_ratio": f"{fill_of(matrix, b):.4f}"}
            ratio = math.nan
            for k in kernels:
                for t in threads:
                    base = csr(matrix, t)
                    row = run(matrix, k, b, t)
                    value = ""
                    if base and row:
                        value = f"{float(row['gflops']) / float(base['gflops']):.3f}"
                        ratio = float(base["bytes_x_reused"]) / float(row["bytes_x_reused"])
                    entry[f"{k}_T{t}_speedup"] = value
            entry["model_byte_ratio"] = f"{ratio:.3f}"
            table.append(entry)
    with open(table_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)

    print(f"wrote {gflops_png}, {model_png}, {table_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
