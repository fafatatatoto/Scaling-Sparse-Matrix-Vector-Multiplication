// M3 exercises: CSR -> BCSR conversion and the BCSR kernels.
// The layout is documented in include/bcsr.hpp; the task cards are in
// docs/m3_exercises.md. Each function throws "not implemented" until you
// write it; the tests print SKIP for it until then.
#include "bcsr.hpp"
#include <algorithm>
#include <stdexcept>

namespace spmv {

BcsrMatrix csr_to_bcsr(const CsrMatrix& A, int r, int c) {
  if (r < 1 || c < 1) {
    throw std::invalid_argument("csr_to_bcsr: r and c must be >= 1");
  }
  // TODO(M3 exercise A): build the BCSR matrix.
  BcsrMatrix BM;
  BM.r = r;
  BM.c = c;
  BM.nrows = A.nrows;
  BM.ncols = A.ncols;
  BM.nnz = A.nnz;
  BM.nb_rows = (A.nrows + r - 1) / r;
  BM.nb_cols = (A.ncols + c - 1) / c;
  std::vector<int64_t> block_row_ptr;
  std::vector<int32_t> block_col;
  std::vector<double> values;
  block_row_ptr.push_back(0);
  std::vector<int32_t> tmp;
  for (int bi = 0; bi < BM.nb_rows; bi++) {
    tmp.clear();
    int64_t begin_row = bi*r;
    int64_t end_row = std::min<int64_t>(A.nrows, bi*r+r);
    for (int i = begin_row; i < end_row; i++) {
      for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; k++) {
        tmp.push_back(A.col_idx[k] / c);
      }
    }
    std::sort(tmp.begin(), tmp.end());
    tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());

    const int64_t base = static_cast<int64_t>(block_col.size());
    block_col.insert(block_col.end(), tmp.begin(), tmp.end());
    values.resize(block_col.size() * r * c, 0.0); 
    block_row_ptr.push_back(static_cast<int64_t>(block_col.size()));

    for (int64_t i = begin_row; i < end_row; i++) {
      for (int64_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; k++) {
        const int32_t j = A.col_idx[k];
        const int32_t bj = j / c;
        const int64_t pos = std::lower_bound(tmp.begin(), tmp.end(), bj) - tmp.begin();
        const int64_t box = base + pos;
        values[box * r * c + (i % r) * c + (j % c)] = A.values[k];
      }
    }
  }

  BM.nblocks = static_cast<int64_t>(block_col.size());
  BM.block_row_ptr = std::move(block_row_ptr);
  BM.block_col = std::move(block_col);
  BM.values = std::move(values);

  return BM;
}


void bcsr_spmv(const BcsrMatrix& A, std::span<const double> x, std::span<double> y) {
  require_bcsr_sizes(A, x, y, "bcsr_spmv");
  const int r = A.r;
  const int c = A.c;

  #pragma omp parallel for schedule(runtime)
  for (int64_t bi = 0; bi < A.nb_rows; bi++) {
    double sum[8] = {};
    
    for (int i = 0; i < r; i++) y[bi * r + i] = 0;

    for (int64_t k = A.block_row_ptr[bi]; k < A.block_row_ptr[bi + 1]; k++) {
      const int64_t bj = A.block_col[k];
      const double* box = &A.values[k * r * c];
      for (int i = 0; i < r; i++) {
        for (int j = 0; j < c; j++) {
          sum[i] += box[i * c + j] * x[bj * c + j];
        }
        y[bi * r + i] = sum[i];
      }
    } 

    for (int i = 0; i < r; i++) y[bi * r + i] = sum[i];
  }
}

namespace {

// TODO(M3 exercise C): the same kernel with R and C known at compile time.
// x and y are the padded vectors' data; sizes were checked by the caller.
template <int R, int C>
void bcsr_spmv_fixed(const BcsrMatrix& A, const double* x, double* y) {

  #pragma omp parallel for schedule(runtime)
  for (int64_t bi = 0; bi < A.nb_rows; bi++) {
    double sum[8] = {};
    
    for (int i = 0; i < R; i++) y[bi * R + i] = 0;

    for (int64_t k = A.block_row_ptr[bi]; k < A.block_row_ptr[bi + 1]; k++) {
      const int64_t bj = A.block_col[k];
      const double* box = &A.values[k * R * C];
      for (int i = 0; i < R; i++) {
        for (int j = 0; j < C; j++) {
          sum[i] += box[i * C + j] * x[bj * C + j];
        }
        y[bi * R + i] = sum[i];
      }
    } 
  }
}

}  // namespace

// Plumbing: picks the template instance for A's block size.
// Keep this list in sync with unrolled_block_sizes() in src/bcsr_stats.cpp.
void bcsr_spmv_unrolled(const BcsrMatrix& A, std::span<const double> x, std::span<double> y) {
  require_bcsr_sizes(A, x, y, "bcsr_spmv_unrolled");
  const int key = (A.r < 10 && A.c < 10) ? A.r * 10 + A.c : 0;
  switch (key) {
    case 11:
      return bcsr_spmv_fixed<1, 1>(A, x.data(), y.data());
    case 12:
      return bcsr_spmv_fixed<1, 2>(A, x.data(), y.data());
    case 21:
      return bcsr_spmv_fixed<2, 1>(A, x.data(), y.data());
    case 22:
      return bcsr_spmv_fixed<2, 2>(A, x.data(), y.data());
    case 33:
      return bcsr_spmv_fixed<3, 3>(A, x.data(), y.data());
    case 44:
      return bcsr_spmv_fixed<4, 4>(A, x.data(), y.data());
    default:
      throw std::invalid_argument("bcsr_spmv_unrolled: no unrolled kernel for this block size");
  }
}

}  // namespace spmv
