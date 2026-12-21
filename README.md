# Sparse Matrix-Vector Multiplication: From Roofline to Matrix Reordering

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

The experiments are running on Georgia Tech's PACE cluster. Results will be added here.

## Build

Requirements: CMake 3.16, a C++20 compiler with OpenMP, and optionally MPI and METIS.

```bash
sudo apt install openmpi-bin libopenmpi-dev libmetis-dev   # optional
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Without MPI, `spmv_mpi` and its tests are skipped. Without METIS, graph partitioning (`--reorder gp`) is unavailable. All measurements use the Release build (`-O3 -march=native`).

## Run

```bash
bash scripts/download_matrices.sh          # SuiteSparse matrices into data/
./build/spmv --machine                     # peak flop/s and memory bandwidth
./build/spmv data/cant.mtx --check         # serial CSR, checked against a reference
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
