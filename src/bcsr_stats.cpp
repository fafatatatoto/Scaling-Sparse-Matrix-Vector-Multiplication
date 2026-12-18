// BCSR plumbing: size checks, the unrolled-size list, fill statistics and the
// traffic model. Your exercise code is in src/bcsr.cpp.
#include "bcsr.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace spmv {

void require_bcsr_sizes(const BcsrMatrix& A, std::span<const double> x, std::span<double> y,
                        const char* name) {
  if (x.size() != static_cast<std::size_t>(padded_x_size(A)) ||
      y.size() != static_cast<std::size_t>(padded_y_size(A))) {
    throw std::invalid_argument(std::string(name) +
                                ": x and y must have the padded sizes nb_cols*c and nb_rows*r");
  }
}

const std::vector<BlockSize>& unrolled_block_sizes() {
  static const std::vector<BlockSize> sizes = {{1, 1}, {1, 2}, {2, 1}, {2, 2}, {3, 3}, {4, 4}};
  return sizes;
}

BlockStats block_stats(const CsrMatrix& A, int r, int c) {
  if (r < 1 || c < 1) {
    throw std::invalid_argument("block_stats: r and c must be >= 1");
  }
  const int64_t nb_rows = (A.nrows + r - 1) / r;
  const int64_t nb_cols = (A.ncols + c - 1) / c;

  // last_seen[bj] = the last block row that touched block column bj.
  // A block (bi, bj) is new the first time block row bi touches bj.
  std::vector<int64_t> last_seen(static_cast<std::size_t>(nb_cols), -1);
  std::vector<char> any_seen(static_cast<std::size_t>(nb_cols), 0);
  BlockStats stats;
  stats.r = r;
  stats.c = c;
  for (int64_t bi = 0; bi < nb_rows; ++bi) {
    const int64_t row_end = std::min<int64_t>(A.nrows, (bi + 1) * r);
    for (int64_t row = bi * r; row < row_end; ++row) {
      for (int64_t k = A.row_ptr[row]; k < A.row_ptr[row + 1]; ++k) {
        const auto bj = static_cast<std::size_t>(A.col_idx[k] / c);
        if (last_seen[bj] != bi) {
          last_seen[bj] = bi;
          ++stats.nblocks;
        }
        if (any_seen[bj] == 0) {
          any_seen[bj] = 1;
          ++stats.unique_block_cols;
        }
      }
    }
  }
  if (A.nnz > 0) {
    stats.fill_ratio = static_cast<double>(stats.nblocks) * r * c / static_cast<double>(A.nnz);
  }
  return stats;
}

TrafficEstimate estimate_traffic_bcsr(const CsrMatrix& A, int r, int c) {
  const BlockStats stats = block_stats(A, r, c);
  const int64_t nb_rows = (A.nrows + r - 1) / r;
  const double nblocks = static_cast<double>(stats.nblocks);

  const double values_bytes = 8.0 * nblocks * r * c;
  const double col_bytes = 4.0 * nblocks;
  const double row_ptr_bytes = 8.0 * static_cast<double>(nb_rows + 1);
  const double y_bytes = 16.0 * static_cast<double>(nb_rows * r);
  const double matrix_and_y = values_bytes + col_bytes + row_ptr_bytes + y_bytes;

  TrafficEstimate estimate;
  estimate.unique_cols = stats.unique_block_cols * c;
  estimate.bytes_x_reused = matrix_and_y + 8.0 * static_cast<double>(estimate.unique_cols);
  estimate.bytes_x_reloaded = matrix_and_y + 8.0 * nblocks * c;
  return estimate;
}

}  // namespace spmv
