#include "benchmark.hpp"

#include "bcsr.hpp"
#include "dense.hpp"
#include "spmv.hpp"
#include "timed_loop.hpp"
#include "traffic.hpp"

#include <algorithm>
#include <cmath>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace spmv {
namespace {

// Observed by the timed loop so a compiler cannot delete the kernel as a dead store.
// Link-time optimization stays off (see CMakeLists.txt).
volatile double g_observed = 0;

void fill_result(BenchResult& result, const timed::Samples& samples, double flops, double bytes_reused,
                 double bytes_reloaded, int64_t unique_cols) {
  result.median_s = samples.median_s;
  result.min_s = samples.min_s;
  result.max_s = samples.max_s;
  result.samples = samples.samples;
  result.batch = samples.batch;
  result.bytes_x_reused = bytes_reused;
  result.bytes_x_reloaded = bytes_reloaded;
  result.unique_cols = unique_cols;
  if (samples.median_s > 0.0) {
    result.gflops = flops / samples.median_s / 1e9;
    result.gbps_x_reused = bytes_reused / samples.median_s / 1e9;
    result.gbps_x_reloaded = bytes_reloaded / samples.median_s / 1e9;
  }
  if (bytes_reused > 0.0) {
    result.ai_x_reused = flops / bytes_reused;
  }
  if (bytes_reloaded > 0.0) {
    result.ai_x_reloaded = flops / bytes_reloaded;
  }
}

}  // namespace

const char* to_string(Kernel kernel) {
  switch (kernel) {
    case Kernel::serial:
      return "serial";
    case Kernel::omp:
      return "omp";
    case Kernel::omp_nnz:
      return "omp_nnz";
    case Kernel::bcsr:
      return "bcsr";
    case Kernel::bcsr_unrolled:
      return "bcsr_unrolled";
  }
  return "unknown";
}

int omp_threads() {
  return omp_get_max_threads();
}

std::string omp_schedule() {
  omp_sched_t kind{};
  int chunk = 0;
  omp_get_schedule(&kind, &chunk);
  // Drop the monotonic modifier bit; only the base kind matters here.
  const unsigned base = static_cast<unsigned>(kind) & ~static_cast<unsigned>(omp_sched_monotonic);
  std::string name;
  switch (base) {
    case omp_sched_static:
      name = "static";
      break;
    case omp_sched_dynamic:
      name = "dynamic";
      break;
    case omp_sched_guided:
      name = "guided";
      break;
    case omp_sched_auto:
      name = "auto";
      break;
    default:
      name = "unknown";
      break;
  }
  if (chunk > 0) {
    name += "," + std::to_string(chunk);
  }
  return name;
}

const char* build_flags() {
#ifdef NDEBUG
  return "-O3 -march=native";
#else
  return "-O0 -g";
#endif
}

const char* compiler_id() {
#if defined(__clang__)
  return "clang " __clang_version__;
#elif defined(__GNUC__)
  return "gcc " __VERSION__;
#else
  return "unknown";
#endif
}

namespace {

using BcsrKernel = void (*)(const BcsrMatrix&, std::span<const double>, std::span<double>);

// Converts A, checks the chosen BCSR kernel against csr_spmv, then times it.
BenchResult run_bcsr_benchmark(const CsrMatrix& A, const BenchConfig& config) {
  const BcsrMatrix B = csr_to_bcsr(A, config.block_r, config.block_c);
  const BlockStats stats = block_stats(A, config.block_r, config.block_c);
  if (B.nblocks != stats.nblocks || B.r != config.block_r || B.c != config.block_c || B.nrows != A.nrows ||
      B.ncols != A.ncols) {
    throw std::runtime_error("csr_to_bcsr: shape or block count does not match block_stats");
  }
  const BcsrKernel kernel = config.kernel == Kernel::bcsr_unrolled ? bcsr_spmv_unrolled : bcsr_spmv;

  // Check with an x that tells columns apart; padding entries are nonzero on
  // purpose: fill cells hold 0, so they must not change y.
  std::vector<double> x(static_cast<std::size_t>(padded_x_size(B)), 7.0);
  std::vector<double> y(static_cast<std::size_t>(padded_y_size(B)), -1.0);
  std::vector<double> want(static_cast<std::size_t>(A.nrows), 0.0);
  for (int64_t j = 0; j < A.ncols; ++j) {
    x[static_cast<std::size_t>(j)] = 1.0 + 0.25 * static_cast<double>(j % 17);
  }
  csr_spmv(A, std::span<const double>(x.data(), static_cast<std::size_t>(A.ncols)), want);
  kernel(B, x, y);
  // Tolerance scales with sum |a_ij * x_j|, not |y_i|: a kernel may round in a
  // different order (FMA contraction, unrolling), and rows that cancel to
  // near zero would otherwise fail on rounding noise.
  for (int64_t i = 0; i < A.nrows; ++i) {
    const auto k = static_cast<std::size_t>(i);
    double scale = 1.0;
    for (int64_t e = A.row_ptr[i]; e < A.row_ptr[i + 1]; ++e) {
      scale += std::abs(A.values[e] * x[static_cast<std::size_t>(A.col_idx[e])]);
    }
    if (!(std::abs(y[k] - want[k]) <= 1e-12 * scale)) {
      throw std::runtime_error("BCSR result differs from csr_spmv at row " + std::to_string(i));
    }
  }

  // Timed run: x = 1 on the real columns, as for CSR.
  std::fill(x.begin(), x.end(), 0.0);
  std::fill(x.begin(), x.begin() + A.ncols, 1.0);
  const std::span<const double> x_span(x);
  const std::span<double> y_span(y);
  const timed::Samples samples = timed::run(config, [&] {
    kernel(B, x_span, y_span);
    if (!y.empty()) {
      g_observed = y[0];
    }
  });

  const TrafficEstimate traffic = estimate_traffic_bcsr(A, config.block_r, config.block_c);
  BenchResult result;
  fill_result(result, samples, 2.0 * static_cast<double>(A.nnz), traffic.bytes_x_reused,
              traffic.bytes_x_reloaded, traffic.unique_cols);
  result.fill_ratio = stats.fill_ratio;
  return result;
}

}  // namespace

BenchResult run_benchmark(const CsrMatrix& A, const BenchConfig& config) {
  if (config.kernel == Kernel::bcsr || config.kernel == Kernel::bcsr_unrolled) {
    return run_bcsr_benchmark(A, config);
  }
  std::vector<double> x(static_cast<std::size_t>(A.ncols), 1.0);
  std::vector<double> y(static_cast<std::size_t>(A.nrows), 0.0);
  const std::span<const double> x_span(x);
  const std::span<double> y_span(y);

  const auto kernel = config.kernel == Kernel::omp       ? csr_spmv_omp
                      : config.kernel == Kernel::omp_nnz ? csr_spmv_omp_nnz
                                                         : csr_spmv;
  const timed::Samples samples = timed::run(config, [&] {
    kernel(A, x_span, y_span);
    if (!y.empty()) {
      g_observed = y[0];
    }
  });

  const TrafficEstimate traffic = estimate_traffic(A);
  BenchResult result;
  fill_result(result, samples, 2.0 * static_cast<double>(A.nnz), traffic.bytes_x_reused,
              traffic.bytes_x_reloaded, traffic.unique_cols);
  return result;
}

BenchResult run_dense_benchmark(int64_t n, const BenchConfig& config) {
  const DenseMatrix matrix = make_dense_ones(n);
  std::vector<double> x(static_cast<std::size_t>(n), 1.0);
  std::vector<double> y(static_cast<std::size_t>(n), 0.0);

  dense_matvec(matrix.a.data(), x.data(), y.data(), n);
  double max_abs = 0.0;
  for (double value : y) {
    max_abs = std::max(max_abs, std::abs(value - static_cast<double>(n)));
  }
  if (max_abs != 0.0) {
    throw std::runtime_error("dense matvec failed the all-ones check");
  }

  const timed::Samples samples = timed::run(config, [&] {
    dense_matvec(matrix.a.data(), x.data(), y.data(), n);
    g_observed = y[0];
  });

  const DenseCost cost = dense_cost(n);
  BenchResult result;
  fill_result(result, samples, cost.flops, cost.bytes, cost.bytes, n);
  return result;
}

}  // namespace spmv
