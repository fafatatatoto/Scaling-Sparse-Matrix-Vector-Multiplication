#include "dist.hpp"

#include <stdexcept>

namespace spmv {

Range block_range(int64_t n, int parts, int index) {
  if (parts < 1 || index < 0 || index >= parts || n < 0) {
    throw std::invalid_argument("block_range: need n >= 0 and 0 <= index < parts");
  }
  const int64_t q = n / parts;
  const int64_t r = n % parts;
  const int64_t begin = index * q + (index < r ? index : r);
  return {begin, begin + q + (index < r ? 1 : 0)};
}

CsrMatrix extract_block(const CsrMatrix& A, Range rows, Range cols) {
  if (rows.begin < 0 || rows.end > A.nrows || rows.begin > rows.end || cols.begin < 0 || cols.end > A.ncols ||
      cols.begin > cols.end) {
    throw std::invalid_argument("extract_block: range outside the matrix");
  }
  CsrMatrix B;
  B.nrows = rows.size();
  B.ncols = cols.size();
  B.row_ptr.reserve(static_cast<std::size_t>(B.nrows + 1));
  B.row_ptr.push_back(0);
  for (int64_t i = rows.begin; i < rows.end; ++i) {
    for (int64_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
      const int64_t j = A.col_idx[k];
      if (j >= cols.begin && j < cols.end) {
        B.col_idx.push_back(static_cast<int32_t>(j - cols.begin));
        B.values.push_back(A.values[k]);
      }
    }
    B.row_ptr.push_back(static_cast<int64_t>(B.col_idx.size()));
  }
  B.nnz = static_cast<int64_t>(B.col_idx.size());
  return B;
}

int owner_of(int64_t j, int64_t n, int parts) {
  if (j < 0 || j >= n || parts < 1) {
    throw std::invalid_argument("owner_of: need 0 <= j < n and parts >= 1");
  }
  // The first r pieces have q + 1 items, the rest q.
  const int64_t q = n / parts;
  const int64_t r = n % parts;
  const int64_t big = r * (q + 1);
  if (j < big) {
    return static_cast<int>(j / (q + 1));
  }
  return static_cast<int>(r + (j - big) / q);
}

Grid grid_shape(int p) {
  if (p < 1) {
    throw std::invalid_argument("grid_shape: p must be >= 1");
  }
  int pr = 1;
  for (int d = 1; d * d <= p; ++d) {
    if (p % d == 0) {
      pr = d;
    }
  }
  return {pr, p / pr};
}

}  // namespace spmv
