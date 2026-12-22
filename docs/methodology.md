# Benchmark methodology

This file is the contract for later figures. If a definition changes, change it here and rerun. Do not silently compare numbers from two definitions.

## Kernel

Serial CSR, double precision, `y = Ax`. Each stored nonzero after symmetric expansion contributes one multiply and one add.

`--omp` times the OpenMP row-parallel kernel instead. It splits rows across threads with `schedule(runtime)`, so the schedule comes from `OMP_SCHEDULE` and the thread count from `OMP_NUM_THREADS` or `--threads N`. Each row is summed in the same order as the serial kernel, so `y` is bitwise identical; the test suite checks this. Flops and model bytes do not depend on the thread count.

Timed runs use `x = 1`. That vector is reproducible and avoids denormals. It does not check column indices: with every `x[j]` equal, a wrong column still produces the row sum. `--check` uses `x[j] = 1 + 0.25 * (j % 17)` and a separate triplet accumulator.

## Compiler

Release build:

```text
-O3 -march=native
```

C++20. No `-ffast-math`. No link-time optimization. LTO can see that every call writes the same `y` and delete the repeated calls. The timed loop and the kernel are in separate translation units for the same reason.

Debug builds are for tests. Performance numbers come from Release.

## Time

Clock is `std::chrono::steady_clock`.

One untimed SpMV runs first so the vectors are faulted in. The harness then chooses a batch size so one sample lasts about 10 ms. The batch caps at `2^20`. It records per-SpMV times until it has at least 7 samples and at least 1 second of timed work, whichever needs more iterations, and it stops at 100 samples. The reported time is the median. `min_s` and `max_s` are there so a noisy run is visible.

`benchmarks/tiny.mtx` checks the pipeline. Its runtime is call overhead. Performance claims use matrices whose working set is large enough to miss in cache.

## Rates

```text
gflops = 2 * nnz / median_s / 1e9
```

`1e9` is a decimal giga, not `2^30`.

Model bytes, per SpMV, from the storage the program actually allocates:

```text
values          8 * nnz
col_idx         4 * nnz          int32
row_ptr         8 * (nrows + 1)  int64
y               16 * nrows       write-allocate: a read and a write
x reused        8 * unique_cols  each touched x element loaded once
x reloaded      8 * nnz          every nonzero loads x again
```

```text
bytes_x_reused    = values + col_idx + row_ptr + y + x reused
bytes_x_reloaded  = values + col_idx + row_ptr + y + x reloaded
gbps_*            = bytes_* / median_s / 1e9
ai_*              = 2 * nnz / bytes_*        FLOP/byte
```

`ai_x_reused` is the higher intensity (optimistic locality). `ai_x_reloaded` is the lower intensity (no reuse of `x`). Measured traffic for an irregular matrix sits between them.

These GB/s numbers are model estimates. They are not `perf` or LIKWID counter measurements.

`row_ptr` is 8 bytes so a matrix with more than `2^31 - 1` nonzeros can still be indexed. Column indices are 4 bytes, so `nrows` and `ncols` must be at most `2^31 - 1`.

The code for this model is `src/traffic.cpp`. A test locks the byte count of `benchmarks/tiny.mtx` at 200 (x reused) and 224 (x reloaded).

## Matrix Market

Supported: coordinate format, field `real`, `integer`, or `pattern`, symmetry `general`, `symmetric`, `skew-symmetric`, or real `hermitian`.

Symmetric and Hermitian files store one triangle. The loader mirrors off-diagonal entries. `stored_nnz` is the header count. `expanded_nnz` is the triplet count after mirroring. `nnz` is the CSR length after duplicate `(row, col)` entries are summed. FLOP/s and traffic use `nnz`, because that is the work the kernel does.

SuiteSparse reports the stored triangle for symmetric matrices. `stored_nnz` is the number that matches the website. `nnz` is larger by the mirrored off-diagonals.

Explicit zeros are kept. They occupy memory and count as nonzeros. A zero skew-symmetric diagonal is structural and is dropped. A nonzero skew-symmetric diagonal is an error.

Duplicate coordinates are summed in sorted `(row, col)` order, not file order.

Fortran `D` exponents (`2.5D+01`) are accepted.

## CSV

`--csv` writes this header. Plot scripts select columns by name.

```text
matrix,nrows,ncols,stored_nnz,expanded_nnz,nnz,symmetry,field,median_s,min_s,max_s,gflops,bytes_x_reused,bytes_x_reloaded,gbps_x_reused,gbps_x_reloaded,ai_x_reused,ai_x_reloaded,unique_cols,samples,batch,kernel,threads,schedule,static_imbalance,block,fill_ratio
```

`kernel` is `serial`, `omp`, or `dense`. `threads` is the OpenMP thread count for `omp` and 1 otherwise. `schedule` is the `schedule(runtime)` setting in effect, such as `static` or `dynamic,64`, and `none` for serial and dense rows. `static_imbalance` is defined under [Load balance](#load-balance); it is 1 for serial and dense rows. `kernel` is also `omp_nnz` (M2), `bcsr` or `bcsr_unrolled` (M3). `block` is `RxC` for the BCSR kernels and `csr` otherwise; `fill_ratio` is defined under [Register blocking](#register-blocking-bcsr) and is 1 for CSR rows. BCSR rows leave `static_imbalance` as `nan`: it describes CSR rows, not block rows. Do not append rows to a CSV written before these columns existed.

## Load balance

`static_imbalance` models `schedule(static)` with no chunk on `threads` threads. Rows are cut into contiguous blocks the way libgomp does it: with `q = nrows / T` and `r = nrows % T`, the first `r` threads get `q + 1` rows and the rest get `q`.

```text
static_imbalance = max over threads of block nnz / (nnz / T)
```

It counts nonzeros only, so it assumes every thread runs at the same speed. Static speedup cannot exceed `T / static_imbalance`. On a hybrid CPU (performance and efficiency cores) static is also slowed by the slower cores, which this number does not see; a gap between static and dynamic beyond what `static_imbalance` predicts points to that.

The column is computed for every schedule, so on a `dynamic` row it still describes what static would have done.

## Register blocking (BCSR)

BCSR stores the matrix in aligned `r x c` blocks (layout in `include/bcsr.hpp`). A block is stored if it holds at least one CSR entry; its empty cells are stored as zeros.

```
nblocks     = number of stored blocks
fill_ratio  = nblocks * r * c / nnz          (>= 1)
```

`block_stats` computes both from CSR alone, so `--fill` works before any BCSR code exists. Byte model, with `nb_rows = ceil(nrows / r)`:

```
values         8 * nblocks * r * c
block_col      4 * nblocks
block_row_ptr  8 * (nb_rows + 1)
y             16 * nb_rows * r
x reused       8 * c * (distinct block columns)
x reloaded     8 * c * nblocks
```

Per real nonzero, ignoring `x`, `y` and the row pointers, CSR reads 12 bytes and BCSR reads `8 * fill_ratio + 4 / (r * c)`.

GFLOP/s counts `2 * nnz` for BCSR as for CSR: multiplying fill zeros is not useful work. BCSR kernels take padded vectors (`x` of `nb_cols * c`, `y` of `nb_rows * r`), so they need no edge checks. Before timing, the benchmark checks the BCSR result against `csr_spmv` with the tolerance below and stops on a mismatch; the timed run uses `x = 1` on the real columns and 0 in the padding.

## Correctness tolerance

`--check` fails when the maximum relative error against the triplet reference exceeds `1e-6`. The scale is `max(1, |y_ref|)`, so tiny rows are judged on an absolute tolerance of `1e-6`.

BCSR kernels are compared with `csr_spmv` per row, failing when `|y - y_csr| > 1e-12 * (1 + sum_j |a_ij * x_j|)`. The scale is the sum of the absolute products, not `|y|`: a blocked or unrolled kernel may round in a different order (FMA contraction), and rows that cancel to near zero would fail on rounding noise under a `|y|` scale.

## Dense matvec

`--dense N` times `y = Ax` for an N-by-N row-major matrix filled with ones, and the same `x = 1`. Each entry is one multiply and one add, so flops are `2 N^2`. The all-ones product is the vector of N's and is checked before timing.

Traffic for this kernel, in bytes:

```text
A    8 * N^2     read once, streamed
x    8 * N       read once; for N = 4096 this vector is 32 KiB and stays in cache
y    16 * N      write-allocate
```

The two CSR columns `bytes_x_reused` and `bytes_x_reloaded` are both set to that sum. Dense has one traffic model because `x` is scanned sequentially. Arithmetic intensity approaches 0.25 FLOP/byte as N grows. N is capped at 16384 so the matrix stays within 2 GiB.

## Single-thread roofs

`--machine` measures the roofs used on the serial roofline. Both kernels are single-threaded, matching serial SpMV.

`--machine --omp --threads T` runs the triad on `T` threads with `schedule(static)` and fills the arrays with the same split first, so each page is first touched by the thread that streams it. The FMA peak stays single-threaded. `stream_threads` records the thread count.

The same run also measures a read-only roof: the sum of one array of `stream_n` doubles, 8 bytes per element, with sixteen independent accumulators so add latency does not limit it. With `--omp`, thread `i` sums the block that `schedule(static)` gives it, matching the first touch. This is `read_gbps`.

Milestone 2 uses `read_gbps` as the bandwidth roof, not the triad. SpMV traffic is almost all reads (only `y` is written, `16 * nrows` bytes), and the triad both writes a third of its bytes and does not count the write-allocate, so it sits below what a read-mostly kernel can pull. In the first M2 run several DRAM-sized matrices exceeded the triad roof, which is why it was replaced.

The roof for `T` threads is the maximum measured over all thread counts up to `T`. More threads cannot lower the memory system's capacity; a dip at large `T` (seen at 12 threads under WSL) is contention or preemption, and it belongs to the kernel's curve, not the ceiling.

- Compute roof: eight independent register FMAs, selected from AVX-512, AVX2 FMA, or scalar by the compiler's `-march=native` macros. An FMA counts as two flops. This is a measured rate, not a vendor peak.
- Bandwidth roof: a triad `a[i] = b[i] + scalar * c[i]`. Each array is at least four times the total last-level cache (all L3 instances, so all slices of a multi-chiplet CPU count) and at most 1 GiB. `llc_bytes` is that total. Before this change only cpu0's slice was counted, which on a 2-socket AMD EPYC 7513 (8 slices of 32 MiB) left the arrays inside the aggregate L3 at 24 or more threads. The PACE roofs in `results/machine_pace_roof.csv` and `results/machine_m2_pace_roof.csv` were measured after the change, on the same node as M1 to M4; `machine_pace.csv` and `machine_m2_pace.csv` come from the M1 to M4 job and predate it. Bytes follow the STREAM convention, `24 * n` (two reads and one write), not the write-allocate count used for SpMV's `y`.

The roofline y-axis is measured GFLOP/s. The x-axis for CSR is the segment from `ai_x_reloaded` to `ai_x_reused`. A point above the STREAM line means the compulsory bytes were served from cache faster than DRAM, which is expected when the working set fits in the last-level cache.

Machine CSV header:

```text
cpu,llc_bytes,peak_isa,peak_gflops,stream_gbps,stream_n,stream_bytes,peak_median_s,stream_median_s,stream_threads,read_gbps,read_median_s
```

## MPI (M4)

`spmv_mpi` runs one scheme under `mpirun`, one thread per rank. Every rank reads the matrix file and keeps its block (`extract_block`). Vector pieces follow `block_range`, the same split as `schedule(static)`; the ownership table is in `include/mpi_spmv.hpp`. Before timing, the gathered `y` is checked against `csr_spmv` with the BCSR tolerance.

A sample is a batch of steps between two barriers. `time_s` is the batch wall time over the batch size, maximum over ranks. `compute_s` and `comm_s` are the per-step sums of the `timed()` sections, each the maximum over ranks, so they need not add up to `time_s`. `comm_s` includes waiting in a collective for slower ranks. The reported sample is the median by `time_s`. `local_nnz_imbalance` is max local nnz / (nnz / ranks).

CSV columns: `matrix,nrows,ncols,nnz,scheme,ranks,grid,iters,samples,time_s,compute_s,comm_s,gflops,max_local_nnz,local_nnz_imbalance`.

## Reordering (M5)

`--reorder` in `spmv_mpi` permutes rows and columns the same way (`B[i][j] = A[order[i]][order[j]]`) before the split: `none`, `rcm` (reverse Cuthill-McKee on the symmetrized pattern), `random` (a fixed shuffle, seed 12345), `random_rcm` (shuffle, then RCM), `degree` (decreasing degree), `gp` (METIS k-way partition into `--parts` parts, default the rank count; needs a build with METIS), or `gray` (rows sorted by the inverse Gray code of a 64-segment column signature). Rank 0 computes the order and broadcasts it; every rank applies it. With 1 rank there is no communication, so `compute_s` measures the effect of the order on `x` reuse alone. The `row_halo` scheme is the 1D row split, but it receives only the `x` entries its rows use (`MPI_Alltoallv`) instead of all of `x`.

Locality columns appended to the M4 CSV, computed from the reordered matrix for the run's rank count:

```
reorder              none, rcm, random, random_rcm, degree, gp, gray
bandwidth            max |i - j| over stored entries
off_block_fraction   share of nonzeros whose row and column fall in different block_range blocks
max_halo, total_halo distinct off-rank columns per rank's rows (max and sum over ranks):
                     the x entries row_halo receives
parts                parts given to gp (the rank count unless --parts; unused by other orders)
reorder_s            rank 0's wall time to compute the order (including the graph build)
                     and permute the matrix; about 0 for none
```

`plot_m5.py` reports `breakeven_spmvs = reorder_s / (time_s of none - time_s of this order)` at the same rank count (`row_halo` if run, else `row`): the number of SpMVs after which the reordering has paid for itself. It is empty when the order is not faster.

The M5 header differs from the M4 one, so M5 writes `results/m5.csv`; do not append M5 rows to `results/m4.csv`.
