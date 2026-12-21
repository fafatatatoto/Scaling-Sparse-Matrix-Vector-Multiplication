#!/usr/bin/env python3
"""Milestone 5 plots and table from results/m5.csv.

usage: plot_m5.py M5_CSV PLOT_DIR TABLE_CSV [PREFIX]

plots/<prefix>_locality.png  one panel per matrix: off_block_fraction (share of
                             nonzeros outside the p diagonal blocks) against
                             ranks, one line per reorder
plots/<prefix>_comm.png      one panel per matrix: comm_s against ranks; color
                             = reorder, dashed = row (Allgatherv, sends all of
                             x), solid = row_halo (sends only what is used)
plots/<prefix>_single.png    one panel per matrix: 1-rank compute GFLOP/s
                             (2 nnz / compute_s) per reorder: x reuse alone,
                             no communication. Only if ranks include 1.
results/table_m5.csv         one row per matrix, ranks and reorder, with
                             reorder_ms and breakeven_spmvs = reorder_s /
                             (time of none - time of this reorder), the
                             number of SpMVs that pay back the reordering
                             (row_halo time if run, else row; empty if the
                             reorder is not faster)

Repeats are reduced to the run with the median time_s. comm_s includes waiting
for slower ranks (see plot_m4.py).
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

REORDERS = ["none", "rcm", "random", "random_rcm", "degree", "gp", "gray"]
COLORS = {"none": "#3d5a80", "rcm": "#5b8e7d", "random": "#c44536", "random_rcm": "#b8860b",
          "degree": "#8e6c8a", "gp": "#2a9d8f", "gray": "#7f7f7f"}
STYLE = {"row": "--", "row_halo": "-"}


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    if len(sys.argv) not in (4, 5):
        print(__doc__, file=sys.stderr)
        return 1
    m5_path, plot_dir, table_path = sys.argv[1:4]
    prefix = sys.argv[4] if len(sys.argv) == 5 else "m5"

    groups = defaultdict(list)
    for r in read(m5_path):
        groups[(Path(r["matrix"]).stem, r["reorder"], r["scheme"], int(r["ranks"]))].append(r)
    runs = {}
    for key, g in groups.items():
        ordered = sorted(g, key=lambda r: float(r["time_s"]))
        runs[key] = ordered[len(ordered) // 2]

    matrices = list(dict.fromkeys(k[0] for k in runs))
    reorders = [o for o in REORDERS if any(k[1] == o for k in runs)]
    schemes = [s for s in STYLE if any(k[2] == s for k in runs)]
    ranks = sorted({k[3] for k in runs})

    def any_run(matrix, o, p):
        for s in schemes:
            if (matrix, o, s, p) in runs:
                return runs[(matrix, o, s, p)]
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 4
    rows_n = math.ceil(len(matrices) / cols)

    def panels(title_y):
        fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.4 * rows_n), squeeze=False)
        for index in range(len(matrices), rows_n * cols):
            axes[index // cols][index % cols].axis("off")
        for index in range(len(matrices)):
            ax = axes[index // cols][index % cols]
            ax.set_xticks(ranks)
            ax.grid(alpha=0.3)
            if index % cols == 0:
                ax.set_ylabel(title_y)
            if index // cols == rows_n - 1:
                ax.set_xlabel("ranks")
        return fig, axes

    def finish(fig, axes, name):
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 8), frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        path = Path(plot_dir) / f"{prefix}_{name}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path

    fig, axes = panels("off-block nnz fraction")
    for index, matrix in enumerate(matrices):
        ax = axes[index // cols][index % cols]
        for o in reorders:
            ps = [p for p in ranks if any_run(matrix, o, p)]
            ys = [float(any_run(matrix, o, p)["off_block_fraction"]) for p in ps]
            ax.plot(ps, ys, color=COLORS[o], marker="o", markersize=3, label=o)
        ax.set_ylim(0, 1)
        ax.set_title(matrix, fontsize=10)
    locality_png = finish(fig, axes, "locality")

    fig, axes = panels("comm ms per SpMV")
    for index, matrix in enumerate(matrices):
        ax = axes[index // cols][index % cols]
        for o in reorders:
            for s in schemes:
                ps = [p for p in ranks if (matrix, o, s, p) in runs]
                ys = [float(runs[(matrix, o, s, p)]["comm_s"]) * 1e3 for p in ps]
                ax.plot(ps, ys, color=COLORS[o], linestyle=STYLE[s], marker="o", markersize=3,
                        label=f"{o}, {s}")
        ax.set_ylim(bottom=0)
        ax.set_title(matrix, fontsize=10)
    comm_png = finish(fig, axes, "comm")

    single_png = None
    if 1 in ranks:
        fig, axes = panels("1-rank compute GFLOP/s")
        for index, matrix in enumerate(matrices):
            ax = axes[index // cols][index % cols]
            for k, o in enumerate(reorders):
                r = any_run(matrix, o, 1)
                if r:
                    ax.bar(k, 2 * float(r["nnz"]) / float(r["compute_s"]) / 1e9, color=COLORS[o], label=o)
            ax.set_xticks([])
            ax.set_xlabel("")
            ax.set_title(matrix, fontsize=10)
        single_png = finish(fig, axes, "single")

    def timed(matrix, o, p):
        for s in ("row_halo", "row"):
            if (matrix, o, s, p) in runs:
                return float(runs[(matrix, o, s, p)]["time_s"])
        return None

    columns = ["matrix", "ranks", "reorder", "parts", "bandwidth", "off_block_fraction", "max_halo",
               "total_halo", "reorder_ms", "breakeven_spmvs"]
    for s in schemes:
        columns += [f"{s}_time_ms", f"{s}_comm_ms"]
    table = []
    for matrix in matrices:
        for p in ranks:
            for o in reorders:
                base = any_run(matrix, o, p)
                if not base:
                    continue
                reorder_s = float(base["reorder_s"])
                t_none, t_this = timed(matrix, "none", p), timed(matrix, o, p)
                breakeven = ""
                if o != "none" and t_none and t_this and t_this < t_none:
                    breakeven = f"{reorder_s / (t_none - t_this):.1f}"
                entry = {"matrix": matrix, "ranks": p, "reorder": o, "parts": base["parts"],
                         "bandwidth": base["bandwidth"],
                         "off_block_fraction": f"{float(base['off_block_fraction']):.4f}",
                         "max_halo": base["max_halo"], "total_halo": base["total_halo"],
                         "reorder_ms": f"{reorder_s * 1e3:.3f}", "breakeven_spmvs": breakeven}
                for s in schemes:
                    r = runs.get((matrix, o, s, p))
                    entry[f"{s}_time_ms"] = f"{float(r['time_s']) * 1e3:.4f}" if r else ""
                    entry[f"{s}_comm_ms"] = f"{float(r['comm_s']) * 1e3:.4f}" if r else ""
                table.append(entry)
    with open(table_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)

    print(f"wrote {locality_png}, {comm_png}, {single_png or '(no 1-rank runs)'}, {table_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
