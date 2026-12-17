#!/usr/bin/env python3
"""Milestone 2 plots and table from results/m2.csv and results/machine_m2.csv.

plots/m2_speedup.png    speedup over the serial kernel, one panel per matrix,
                        with three ceilings:
                          ideal       T
                          bandwidth   READ(T) * AI / serial GFLOP/s, shaded
                                      between ai_x_reloaded and ai_x_reused
                          imbalance   T / static_imbalance (static only)
plots/m2_bandwidth.png  model GB/s (x reused) against T for the best schedule,
                        with the read-only roof and the STREAM triad

READ(T) is the read-only roof (read_gbps), taken as the maximum measured at any
thread count up to T: more threads cannot shrink the memory system, so a dip
belongs to the kernel, not the ceiling. See docs/methodology.md.
results/table_m2.csv    one row per matrix

Repeats: run_m2.sh runs every point REPEATS times. Rows with the same matrix,
kernel, schedule and thread count are reduced to the run with the median
GFLOP/s (upper median for an even count), so every column of the kept row
comes from one real run. The min and max GFLOP/s of the group become error
bars. Machine rows are reduced per thread count to the median read_gbps and
the median stream_gbps.

likely_limit in the table is a rule of thumb, not a measurement, checked in order:
  overhead    best speedup < 1: the matrix is too small to pay for the threads
  cache       best run exceeds READ by >= 20%: the working set is partly
              served from cache, so DRAM bandwidth is not the ceiling
  bandwidth   best run reaches >= 80% of READ at its thread count
  imbalance   static at the largest T is within 10% of T / static_imbalance
              and static_imbalance >= 1.2
  other       neither: thread overhead, hybrid cores, cache effects
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

BANDWIDTH_FRACTION = 0.8
CACHE_FRACTION = 1.2
IMBALANCE_MIN = 1.2
IMBALANCE_SLACK = 1.1

COLORS = {"static": "#3d5a80", "dynamic": "#c44536", "guided": "#5b8e7d", "auto": "#8d6a9f",
          "nnz-balanced": "#2a9d8f"}


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def median_row(group):
    """The run with the median GFLOP/s, plus the group's min, max and count."""
    ordered = sorted(group, key=lambda r: float(r["gflops"]))
    row = dict(ordered[len(ordered) // 2])
    row["_min"] = float(ordered[0]["gflops"])
    row["_max"] = float(ordered[-1]["gflops"])
    row["_count"] = len(ordered)
    return row


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def color_for(schedule, index=None):
    """Fixed colours for the two-schedule main run; a palette when there are more."""
    if index is not None:
        import matplotlib.pyplot as plt

        return plt.get_cmap("tab10")(index % 10)
    return COLORS.get(schedule.split(",")[0], "#555555")


def main() -> int:
    if len(sys.argv) not in (5, 6):
        print(
            "usage: plot_m2.py results/m2.csv results/machine_m2.csv plots/ results/table_m2.csv [prefix]",
            file=sys.stderr,
        )
        return 2
    prefix = sys.argv[5] if len(sys.argv) == 6 else "m2"

    rows = read(sys.argv[1])
    machine = read(sys.argv[2])
    out_dir = Path(sys.argv[3])
    table_path = Path(sys.argv[4])
    if not rows or not machine:
        print("csv has no rows", file=sys.stderr)
        return 1

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed", file=sys.stderr)
        return 1

    by_threads = defaultdict(list)
    for r in machine:
        by_threads[int(r["stream_threads"])].append(r)
    triad = {t: median([float(r["stream_gbps"]) for r in g]) for t, g in by_threads.items()}
    measured_read = {t: median([float(r["read_gbps"]) for r in g]) for t, g in by_threads.items()}
    read_min = {t: min(float(r["read_gbps"]) for r in g) for t, g in by_threads.items()}
    read_max = {t: max(float(r["read_gbps"]) for r in g) for t, g in by_threads.items()}
    stream = {}  # read-only roof, running maximum over thread counts
    best_so_far = 0.0
    for t in sorted(measured_read):
        best_so_far = max(best_so_far, measured_read[t])
        stream[t] = best_so_far

    serial = {}
    info = {}
    runs = defaultdict(lambda: defaultdict(dict))  # matrix -> schedule -> T -> row
    imbalance = defaultdict(dict)  # matrix -> T -> static_imbalance
    groups = defaultdict(list)
    for r in rows:
        groups[(r["matrix"], r["kernel"], r["schedule"], r["threads"])].append(r)
    repeats = max(len(g) for g in groups.values())
    for group in groups.values():
        r = median_row(group)
        name = Path(r["matrix"]).stem
        if r["kernel"] == "serial":
            serial[name] = r
            info[name] = r
        elif r["kernel"] in ("omp", "omp_nnz"):
            t = int(r["threads"])
            series = "nnz-balanced" if r["kernel"] == "omp_nnz" else r["schedule"]
            runs[name][series][t] = r
            imbalance[name][t] = float(r["static_imbalance"])

    names = [n for n in serial if n in runs]
    if not names:
        print("no matrix has both a serial row and omp rows", file=sys.stderr)
        return 1
    all_threads = sorted({t for n in names for s in runs[n] for t in runs[n][s]})
    stream_threads = [t for t in all_threads if t in stream]

    # Speedup panels.
    cols = min(4, len(names))
    nrows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.6 * cols, 3.2 * nrows), squeeze=False)
    for index, name in enumerate(names):
        ax = axes[index // cols][index % cols]
        base = float(serial[name]["gflops"])
        ai_hi = float(info[name]["ai_x_reused"])
        ai_lo = float(info[name]["ai_x_reloaded"])

        ax.plot(all_threads, all_threads, color="#999999", linestyle=":", linewidth=1, label="ideal")
        if stream_threads:
            hi = [stream[t] * ai_hi / base for t in stream_threads]
            lo = [stream[t] * ai_lo / base for t in stream_threads]
            ax.fill_between(stream_threads, lo, hi, color="#e0b44c", alpha=0.25, linewidth=0)
            ax.plot(stream_threads, hi, color="#b8860b", linestyle="--", linewidth=1, label="bandwidth (read roof)")
        imb_t = sorted(imbalance[name])
        ax.plot(imb_t, [t / imbalance[name][t] for t in imb_t], color="#3d5a80", linestyle="-.",
                linewidth=1, label="imbalance (static)")

        series = sorted(runs[name])
        families = [s.split(",")[0] for s in series]
        crowded = len(set(families)) < len(families)  # two series would share a colour
        for series_index, schedule in enumerate(series):
            points = runs[name][schedule]
            ts = sorted(points)
            mid = [float(points[t]["gflops"]) / base for t in ts]
            low = [m - points[t]["_min"] / base for m, t in zip(mid, ts)]
            high = [points[t]["_max"] / base - m for m, t in zip(mid, ts)]
            ax.errorbar(ts, mid, yerr=[low, high], marker="o", markersize=3, capsize=2, elinewidth=0.8,
                        color=color_for(schedule, series_index if crowded else None), label=schedule)

        top = max(all_threads)
        ax.set_xlim(min(all_threads) - 0.5, top + 0.5)
        ax.set_xticks(all_threads)
        ax.set_ylim(0, top * 1.1)
        ax.set_title(name, fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)
        if index % cols == 0:
            ax.set_ylabel("speedup over serial")
        if index // cols == nrows - 1:
            ax.set_xlabel("threads")
    for index in range(len(names), nrows * cols):
        axes[index // cols][index % cols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    legend_cols = min(len(labels), 6)
    legend_rows = math.ceil(len(labels) / legend_cols)
    fig.legend(handles, labels, loc="lower center", ncol=legend_cols, frameon=False)
    fig.suptitle(f"OpenMP row-parallel CSR: speedup and ceilings (median of {repeats}, bars min-max)")
    fig.tight_layout(rect=(0, 0.04 * legend_rows + 0.01, 1, 0.97))
    out_dir.mkdir(parents=True, exist_ok=True)
    speedup_path = out_dir / f"{prefix}_speedup.png"
    fig.savefig(speedup_path, dpi=150)
    plt.close(fig)
    print(speedup_path)

    # Bandwidth against the roofs.
    fig, ax = plt.subplots(figsize=(8, 5))
    if stream_threads:
        ax.plot(stream_threads, [stream[t] for t in stream_threads], color="#1b1b1b", linewidth=2,
                label="read roof (running max)")
        ax.errorbar(stream_threads, [measured_read[t] for t in stream_threads],
                    yerr=[[measured_read[t] - read_min[t] for t in stream_threads],
                          [read_max[t] - measured_read[t] for t in stream_threads]],
                    color="#1b1b1b", linewidth=1, linestyle=":", marker="x", markersize=4, capsize=2,
                    label="read, measured")
        ax.plot(stream_threads, [triad[t] for t in stream_threads], color="#888888", linewidth=1,
                linestyle="--", label="STREAM triad")
    cmap = plt.get_cmap("tab10")
    for index, name in enumerate(names):
        best = {}
        for schedule in runs[name]:
            for t, r in runs[name][schedule].items():
                if t not in best or float(r["gflops"]) > float(best[t]["gflops"]):
                    best[t] = r
        ts = sorted(best)
        ax.plot(ts, [float(best[t]["gbps_x_reused"]) for t in ts], marker="o", markersize=3,
                color=cmap(index % 10), label=name)
    ax.set_xlabel("threads")
    ax.set_ylabel("GB/s (model, x reused)")
    ax.set_title(f"Achieved bandwidth, best schedule per thread count (median of {repeats})")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    bandwidth_path = out_dir / f"{prefix}_bandwidth.png"
    fig.savefig(bandwidth_path, dpi=150)
    plt.close(fig)
    print(bandwidth_path)

    # Table.
    fields = [
        "matrix", "nnz", "working_set_mb", "serial_gflops", "best_speedup", "best_threads", "best_schedule",
        "best_pct_read_roof", "max_threads", "static_imbalance_at_max", "static_speedup_at_max",
        "imbalance_ceiling_at_max", "dynamic_over_static_at_max", "best_spread_pct", "repeats",
        "likely_limit",
    ]
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with open(table_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name in names:
            base = float(serial[name]["gflops"])
            best_row, best_schedule = None, ""
            for schedule in runs[name]:
                for r in runs[name][schedule].values():
                    if best_row is None or float(r["gflops"]) > float(best_row["gflops"]):
                        best_row, best_schedule = r, schedule
            best_t = int(best_row["threads"])
            pct = float(best_row["gbps_x_reused"]) / stream[best_t] if best_t in stream else float("nan")

            t_max = max(imbalance[name])
            imb = imbalance[name][t_max]
            ceiling = t_max / imb
            static_row = runs[name].get("static", {}).get(t_max)
            static_speedup = float(static_row["gflops"]) / base if static_row else float("nan")
            dynamic = [runs[name][s][t_max] for s in runs[name] if s.startswith("dynamic") and t_max in runs[name][s]]
            dyn_over_static = (
                max(float(r["gflops"]) for r in dynamic) / float(static_row["gflops"])
                if dynamic and static_row else float("nan")
            )

            best_speedup = float(best_row["gflops"]) / base
            if best_speedup < 1.0:
                limit = "overhead"
            elif pct >= CACHE_FRACTION:
                limit = "cache"
            elif pct >= BANDWIDTH_FRACTION:
                limit = "bandwidth"
            elif imb >= IMBALANCE_MIN and static_speedup * IMBALANCE_SLACK >= ceiling:
                limit = "imbalance"
            else:
                limit = "other"

            writer.writerow({
                "matrix": name,
                "nnz": serial[name]["nnz"],
                "working_set_mb": f"{float(serial[name]['bytes_x_reused']) / 1e6:.1f}",
                "serial_gflops": f"{base:.3f}",
                "best_speedup": f"{float(best_row['gflops']) / base:.2f}",
                "best_threads": best_t,
                "best_schedule": best_schedule,
                "best_pct_read_roof": f"{100 * pct:.0f}",
                "max_threads": t_max,
                "static_imbalance_at_max": f"{imb:.3f}",
                "static_speedup_at_max": f"{static_speedup:.2f}",
                "imbalance_ceiling_at_max": f"{ceiling:.2f}",
                "dynamic_over_static_at_max": f"{dyn_over_static:.2f}",
                "best_spread_pct": f"{100 * (best_row['_max'] - best_row['_min']) / float(best_row['gflops']):.0f}",
                "repeats": best_row["_count"],
                "likely_limit": limit,
            })
    print(table_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
