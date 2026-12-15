#include "traffic.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace spmv {

TrafficEstimate estimate_traffic(const CsrMatrix& A) {
  static_assert(sizeof(double) == 8, "traffic model assumes 8-byte doubles");
  static_assert(sizeof(int32_t) == 4, "traffic model assumes 4-byte column indices");
  static_assert(sizeof(int64_t) == 8, "traffic model assumes 8-byte row pointers");

  std::vector<int32_t> columns = A.col_idx;
  std::sort(columns.begin(), columns.end());
  const auto unique_end = std::unique(columns.begin(), columns.end());
  const int64_t unique_cols = static_cast<int64_t>(std::distance(columns.begin(), unique_end));

  const double values_bytes = 8.0 * static_cast<double>(A.nnz);
  const double col_bytes = 4.0 * static_cast<double>(A.nnz);
  const double row_ptr_bytes = 8.0 * static_cast<double>(A.nrows + 1);
  const double y_bytes = 16.0 * static_cast<double>(A.nrows);
  const double matrix_and_y = values_bytes + col_bytes + row_ptr_bytes + y_bytes;

  TrafficEstimate estimate;
  estimate.unique_cols = unique_cols;
  estimate.bytes_x_reused = matrix_and_y + 8.0 * static_cast<double>(unique_cols);
  estimate.bytes_x_reloaded = matrix_and_y + 8.0 * static_cast<double>(A.nnz);
  return estimate;
}

double static_imbalance(const CsrMatrix& A, int threads) {
  if (threads < 1) {
    throw std::invalid_argument("static_imbalance: threads must be >= 1");
  }
  if (A.nnz == 0 || A.nrows == 0) {
    return 1.0;
  }
  const int64_t t = threads;
  const int64_t q = A.nrows / t;
  const int64_t r = A.nrows % t;
  int64_t begin = 0;
  int64_t max_block = 0;
  for (int64_t i = 0; i < t; ++i) {
    const int64_t end = begin + q + (i < r ? 1 : 0);
    max_block = std::max(max_block, A.row_ptr[end] - A.row_ptr[begin]);
    begin = end;
  }
  const double mean_block = static_cast<double>(A.nnz) / static_cast<double>(t);
  return static_cast<double>(max_block) / mean_block;
}

}  // namespace spmv
