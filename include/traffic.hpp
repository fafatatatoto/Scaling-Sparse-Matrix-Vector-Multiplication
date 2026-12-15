#pragma once

#include "csr_matrix.hpp"

#include <cstdint>

namespace spmv {

// Model traffic for one SpMV. See docs/methodology.md.
// bytes_x_reused: each distinct column index loads x once.
// bytes_x_reloaded: every nonzero reloads x.
struct TrafficEstimate {
  double bytes_x_reused = 0;
  double bytes_x_reloaded = 0;
  int64_t unique_cols = 0;
};

TrafficEstimate estimate_traffic(const CsrMatrix& A);

// Work imbalance of schedule(static) with no chunk over `threads` threads.
// Rows are cut into contiguous blocks the way libgomp does it: with
// q = nrows / threads and r = nrows % threads, the first r threads get q + 1
// rows and the rest get q. Returns max block nnz / (nnz / threads).
// 1 is perfect balance; static speedup cannot exceed threads / imbalance.
double static_imbalance(const CsrMatrix& A, int threads);

}  // namespace spmv
