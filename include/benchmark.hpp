#pragma once

#include "csr_matrix.hpp"

#include <cstdint>
#include <string>

namespace spmv {

enum class Kernel { serial, omp, omp_nnz, bcsr, bcsr_unrolled };

const char* to_string(Kernel kernel);

struct BenchConfig {
  Kernel kernel = Kernel::serial;
  // Block size for the bcsr kernels; ignored by the others.
  int block_r = 1;
  int block_c = 1;
  int warmup_batches = 2;
  int min_samples = 7;
  int max_samples = 100;
  double min_seconds = 1.0;
  double target_sample_seconds = 0.01;
};

struct BenchResult {
  double median_s = 0;
  double min_s = 0;
  double max_s = 0;
  int samples = 0;
  int batch = 0;
  double gflops = 0;
  double bytes_x_reused = 0;
  double bytes_x_reloaded = 0;
  double gbps_x_reused = 0;
  double gbps_x_reloaded = 0;
  double ai_x_reused = 0;
  double ai_x_reloaded = 0;
  int64_t unique_cols = 0;
  double fill_ratio = 1.0;  // bcsr kernels: stored cells / nnz; 1 for CSR
};

// Times y = A*x with x = 1. Reports the median per-call time.
// The bcsr kernels convert A first (not timed), check the result against
// csr_spmv (throws runtime_error on a mismatch), then time on padded vectors.
// GFLOP/s always counts 2 * nnz: the multiplies by fill zeros are not useful work.
// Bandwidth and arithmetic intensity use estimate_traffic; they are not
// hardware-counter measurements.
BenchResult run_benchmark(const CsrMatrix& A, const BenchConfig& config = {});

// Times dense y = A*x, A filled with ones. Both byte-model columns describe
// the same traffic: A streams once and x is read once.
BenchResult run_dense_benchmark(int64_t n, const BenchConfig& config = {});

// Threads an OpenMP parallel region would use now (omp_get_max_threads).
int omp_threads();

// The schedule(runtime) setting now, e.g. "static", "dynamic,64".
// A chunk of 0 or less means the implementation default and is not printed.
std::string omp_schedule();

const char* build_flags();
const char* compiler_id();

}  // namespace spmv
