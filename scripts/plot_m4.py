#!/usr/bin/env python3
"""Milestone 4 plots and table from results/m4.csv.

usage: plot_m4.py M4_CSV PLOT_DIR TABLE_CSV [PREFIX]

plots/<prefix>_time.png     one panel per matrix: for each rank count, one
                            stacked bar per scheme, compute (dark) under
                            communication (light). The black tick is the
                            measured time of one SpMV.
plots/<prefix>_speedup.png  speedup over the 1-rank run of the same scheme
results/table_m4.csv        one row per matrix and rank count

compute_s and comm_s are each the maximum over ranks, so compute + comm can
differ from time_s. comm_s includes waiting: a rank that finishes its local
SpMV early waits inside the next collective for the slowest rank.
Repeats are reduced to the run with the median time_s.
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

SCHEMES = ["row", "col", "2d"]
COLORS = {"row": "#3d5a80", "col": "#c44536", "2d": "#5b8e7d"}


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def short(path):
    return Path(path).stem


def main() -> int:
    if len(sys.argv) not in (4, 5):
        print(__doc__, file=sys.stderr)
        return 1
    m4_path, plot_dir, table_path = sys.argv[1:4]
    prefix = sys.argv[4] if len(sys.argv) == 5 else "m4"

    groups = defaultdict(list)
    for r in read(m4_path):
        groups[(short(r["matrix"]), r["scheme"], int(r["ranks"]))].append(r)
    runs = {}
    for key, g in groups.items():
        ordered = sorted(g, key=lambda r: float(r["time_s"]))
        runs[key] = ordered[len(ordered) // 2]

    matrices = list(dict.fromkeys(key[0] for key in runs))
    schemes = [s for s in SCHEMES if any(key[1] == s for key in runs)]
    ranks = sorted({key[2] for key in runs})

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 4
    rows_n = math.ceil(len(matrices) / cols)

    # ---- time split --------------------------------------------------------
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.4 * cols, 3.6 * rows_n), squeeze=False)
    width = 0.8 / max(1, len(schemes))
    for index, matrix in enumerate(matrices):
        ax = axes[index // cols][index % cols]
        for si, s in enumerate(schemes):
            for pi, p in enumerate(ranks):
                r = runs.get((matrix, s, p))
                if not r:
                    continue
                x = pi + (si - (len(schemes) - 1) / 2) * width
                comp = float(r["compute_s"]) * 1e3
                comm = float(r["comm_s"]) * 1e3
                ax.bar(x, comp, width, color=COLORS[s], label=f"{s} compute" if pi == 0 else None)
                ax.bar(x, comm, width, bottom=comp, color=COLORS[s], alpha=0.35,
                       label=f"{s} comm" if pi == 0 else None)
                ax.plot([x - width / 2, x + width / 2], [float(r["time_s"]) * 1e3] * 2, color="black",
                        linewidth=1.2, label="time" if (pi == 0 and si == 0) else None)
        ax.set_xticks(range(len(ranks)))
        ax.set_xticklabels([str(p) for p in ranks])
        ax.set_title(matrix, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        if index % cols == 0:
            ax.set_ylabel("ms per SpMV")
        if index // cols == rows_n - 1:
            ax.set_xlabel("ranks")
    for index in range(len(matrices), rows_n * cols):
        axes[index // cols][index % cols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 7), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    time_png = Path(plot_dir) / f"{prefix}_time.png"
    fig.savefig(time_png, dpi=130)
    plt.close(fig)

    # ---- speedup -----------------------------------------------------------
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.4 * rows_n), squeeze=False)
    for index, matrix in enumerate(matrices):
        ax = axes[index // cols][index % cols]
        ax.plot(ranks, ranks, color="#999999", linestyle=":", linewidth=1, label="ideal")
        for s in schemes:
            base = runs.get((matrix, s, 1))
            if not base:
                continue
            ps = [p for p in ranks if (matrix, s, p) in runs]
            ys = [float(base["time_s"]) / float(runs[(matrix, s, p)]["time_s"]) for p in ps]
            ax.plot(ps, ys, color=COLORS[s], marker="o", markersize=3, label=s)
        ax.set_xticks(ranks)
        ax.set_title(matrix, fontsize=10)
        ax.grid(alpha=0.3)
        if index % cols == 0:
            ax.set_ylabel("speedup over 1 rank")
        if index // cols == rows_n - 1:
            ax.set_xlabel("ranks")
    for index in range(len(matrices), rows_n * cols):
        axes[index // cols][index % cols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    speedup_png = Path(plot_dir) / f"{prefix}_speedup.png"
    fig.savefig(speedup_png, dpi=130)
    plt.close(fig)

    # ---- table -------------------------------------------------------------
    columns = ["matrix", "ranks"]
    for s in schemes:
        columns += [f"{s}_grid", f"{s}_time_ms", f"{s}_comm_ms", f"{s}_comm_fraction", f"{s}_nnz_imbalance"]
    columns.append("fastest")
    table = []
    for matrix in matrices:
        for p in ranks:
            entry = {"matrix": matrix, "ranks": p}
            best, best_t = "", math.inf
            for s in schemes:
                r = runs.get((matrix, s, p))
                if not r:
                    continue
                t = float(r["time_s"])
                entry[f"{s}_grid"] = r["grid"]
                entry[f"{s}_time_ms"] = f"{t * 1e3:.4f}"
                entry[f"{s}_comm_ms"] = f"{float(r['comm_s']) * 1e3:.4f}"
                entry[f"{s}_comm_fraction"] = f"{float(r['comm_s']) / t:.3f}"
                entry[f"{s}_nnz_imbalance"] = f"{float(r['local_nnz_imbalance']):.3f}"
                if t < best_t:
                    best, best_t = s, t
            entry["fastest"] = best
            table.append(entry)
    with open(table_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)

    print(f"wrote {time_png}, {speedup_png}, {table_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
