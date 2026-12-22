# Sparse Matrix-Vector Multiplication

This project studies the performance of sparse matrix-vector multiplication (SpMV), `y = Ax`. It starts from a serial CSR kernel, extends it to distributed-memory SpMV with MPI, and then applies matrix reordering.

## Background

### 1. Serial SpMV and the roofline model

In CSR format, each nonzero costs one multiply and one add. The kernel reads an 8-byte value and a 4-byte column index for these two flops, so its arithmetic intensity is at most 2/12 ≈ 0.17 flop/byte. The roofline model [1] predicts that a kernel with such low intensity is memory-bound. The first step measures peak flop/s, memory bandwidth, and serial SpMV on the same machine to test this prediction.

### 2. Shared-memory parallelism with OpenMP

Rows are distributed across threads. There are two effects can limit speedup. One is saturation of memory bandwidth, and the other is load imbalance caused by rows with very different lengths. The experiments compare static and dynamic scheduling, several chunk sizes, and a partition that gives each thread about the same number of nonzeros.

### 3. Register blocking

Once memory bandwidth is saturated, the remaining option is to reduce memory traffic. Block CSR (BCSR) stores small dense blocks with one column index per block. Explicit zeros fill the empty positions, and the amount of fill determines whether a matrix benefits.

### 4. Distributed-memory SpMV with MPI

The matrix is partitioned by rows (1D), by columns (1D), or in a 2D grid. Each scheme uses different collectives including allgather, reduce-scatter, or broadcast and reduce on the rows and columns of the grid. Run time is split into computation and communication.

### 5. Matrix reordering

The amount of communication depends on where the nonzeros are. If most of them lie in the diagonal blocks, each process already owns most of the entries of `x` that it needs. This suggests two changes to the 1D row scheme:

- exchange only the necessary entries of `x` with `MPI_Alltoallv` 
- reorder the rows and columns to move nonzeros into the diagonal blocks

Reordering also affects a single process, because it changes the order in which `x` is accessed and therefore its cache locality.

### 6. Reordering methods

The reordering methods and the evaluation approach follow Islam et al. [2]. Their study covers sparse matrix-matrix multiplication (SpGEMM), where better locality means reusing rows of the second matrix. In SpMV, it means reusing entries of the vector `x`. The experiments measure, for each method:

1. how much it reduces communication and improves the performance of one process
2. how many SpMV runs are needed to amortize the reordering time

| Method | Description |
| --- | --- |
| Original, random | Input order and a random shuffle, used as baselines |
| RCM | Breadth-first search that reduces matrix bandwidth |
| Degree | Rows sorted by decreasing number of nonzeros |
| Graph partitioning | METIS k-way partitioning that minimizes edge cut |
| Gray | Rows sorted by the Gray code of their nonzero pattern (simplified version) |

Hierarchical clustering from [2], which groups rows with similar nonzero patterns and processes each group together, will be added next.

## Results

All results come from one node of Georgia Tech's PACE ICE cluster: two AMD EPYC 7513 processors with 64 cores in total, 8 NUMA domains, and 256 MiB of L3 cache split into eight 32 MiB slices. Each configuration ran 3 times, and the repeats differ by less than 1%. The CSV files are in `results/` (names containing `pace`) and the figures in `plots/`.

### 1. Serial SpMV

The arithmetic intensity of the test matrices is between 0.08 and 0.16 flop/byte. One core reaches 55 Gflop/s on a compute-bound loop and reads from memory at 16 GB/s. SpMV reaches 1.8 Gflop/s on the matrices larger than one 32 MiB L3 slice (pdb1HYS, consph, cant) and about 3.5 Gflop/s on those that fit in it (bcsstk17, mac_econ_fwd500, cage12). scircuit also fits but reaches only 1.8 Gflop/s.

![Serial SpMV on the roofline](plots/readme_roofline.png)

### 2. OpenMP

On the finite-element matrices (pdb1HYS, consph, cant), static scheduling runs about 3 times faster than dynamic scheduling at 16 threads, and `dynamic,1` is the slowest. With static scheduling each thread works on the same rows in every SpMV. On matrices with uneven row lengths, the partition with equal nonzeros per thread helps: cage12 runs 1.4 times faster than with static scheduling at 64 threads.

The figure compares SpMV with the memory bandwidth measured on the same cores. The SpMV curve is the minimum traffic of the kernel (matrix, `x` read once, `y`) divided by its run time. Up to 4 threads, all on one NUMA domain, it reaches 84–95% of the measured bandwidth, so the kernel is memory-bound. From 8 threads on it exceeds the bandwidth, which is possible only if part of the data comes from cache: each thread's share of the matrix shrinks until it fits in the L3 slices of the cores in use. This is also why the speedup at 64 threads exceeds the thread count (76× for consph).

![OpenMP SpMV against memory bandwidth](plots/readme_openmp.png)

### 3. Register blocking

With the unrolled kernel and 3×3 blocks, pdb1HYS and cant run 1.5 to 1.9 times faster than CSR. Their fill is close to 1 (1.00 and 1.08), so the blocked format stores almost no explicit zeros. Matrices without small dense blocks (cage12, mac_econ_fwd500) run slower in every blocked format.

### 4. MPI

For the banded finite-element matrices, the 1D row partition is the fastest. Among them, cant runs in 0.57 ms on 16 processes, 8 times faster than on 1 process. The 2D partition is slow on these matrices at 4 processes, because the nonzeros lie near the diagonal and the non-diagonal blocks are almost empty, where the busiest process holds about twice the average number of nonzeros. On scircuit, mac_econ_fwd500, and cage12, the 2D partition becomes the fastest at 8 and 16 processes.

![Time per SpMV for each MPI partition](plots/readme_mpi.png)

### 5. Matrix reordering

**Matrices from the earlier steps.** On one process, no reordering makes SpMV more than 10% faster, except degree ordering on scircuit (1.47 times faster). A random order slows some of them down by up to 2.2 times (mac_econ_fwd500), so their original order already has good locality. Graph partitioning reduces the number of entries of `x` that 16 processes receive, for example from 161,178 to 5,991 on scircuit, but only scircuit shows a clear drop in time (0.131 ms to 0.084 ms).

**Large matrices.** M6, NLR, and AS365 have 3.5 to 4.2 million rows. Their original order performs about as badly as a random order.

| Order | Speedup on 1 process | Time on 16 processes | Entries of `x` received (16 processes) | SpMV runs to amortize the reordering (1 / 16 processes) |
| --- | --- | --- | --- | --- |
| Original | 1.0× | 35–41 ms | 12–14 million | |
| RCM | 2.4–2.6× | 4.7–5.7 ms | 93,000–161,000 | 37–40 / 56–59 |
| Graph partitioning | 1.9–2.1× | 4.7–5.7 ms | 41,000–44,000 | 66–73 / 84–89 |
| Gray | 1.1–1.25× | 32–37 ms | 10–12 million | 91–210 / 404–477 |
| Degree | 1.1–1.2× | 43–51 ms | 15–18 million | 100–150 / never |

The reordering time includes building the graph and permuting the matrix, measured on one process.

![Speedup of each reordering on the large matrices](plots/readme_reorder.png)

## Build

Requirements: CMake 3.16, a C++20 compiler with OpenMP, and optionally MPI and METIS.

```bash
sudo apt install openmpi-bin libopenmpi-dev libmetis-dev  # optional
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Without MPI, `spmv_mpi` and its tests are skipped. Without METIS, graph partitioning (`--reorder gp`) is unavailable. All measurements use the Release build (`-O3 -march=native`).

## Run

```bash
bash scripts/download_matrices.sh  # SuiteSparse matrices into data/
./build/spmv --machine  # peak flop/s and memory bandwidth
./build/spmv data/cant.mtx --check  # serial CSR, checked against a reference
./build/spmv data/cant.mtx --omp --threads 4
./build/spmv data/cant.mtx --bcsr 2x2 --unrolled
mpirun -np 4 ./build/spmv_mpi data/cant.mtx --scheme row_halo --reorder rcm
```

Each script below runs one set of experiments and writes CSV files to `results/` and figures to `plots/`. The figures need matplotlib.

| Script | Experiment |
| --- | --- |
| `scripts/run_m1.sh` | serial CSR and roofline |
| `scripts/run_m2.sh` | OpenMP scaling and scheduling |
| `scripts/run_m3.sh` | register blocking |
| `scripts/run_m4.sh` | MPI partitioning schemes |
| `scripts/run_m5.sh` | matrix reordering |
| `scripts/plot_readme.py` | the figures in this README, from the PACE results |

To run them on PACE with Slurm, see [docs/pace.md](docs/pace.md) (in Chinese). The measurement method and the CSV columns are described in [docs/methodology.md](docs/methodology.md).

## Matrices

`scripts/matrices.txt` lists eight SuiteSparse matrices from different applications, including structural, protein, circuit, and economics problems. `scripts/matrices_large.txt` adds M6, NLR, and AS365, three matrices with more than 20 million nonzeros that are also used in [2]. Symmetric matrices are expanded to full CSR.

## Layout

```text
include/, src/   kernels, matrix loader, MPI schemes, reordering, benchmark
tests/           correctness tests
benchmarks/      small matrices for the tests
scripts/         matrix download, experiments, plots
docs/            measurement method, PACE instructions
```

## References

1. S. Williams, A. Waterman, and D. Patterson. "Roofline: An Insightful Visual Performance Model for Multicore Architectures." *Communications of the ACM* 52(4), 2009.
2. A. A. R. Islam, H. Xu, D. Dai, and A. Buluç. "Improving SpGEMM Performance Through Matrix Reordering and Cluster-wise Computation." *SC '25*. [arXiv:2507.21253](https://arxiv.org/abs/2507.21253)
