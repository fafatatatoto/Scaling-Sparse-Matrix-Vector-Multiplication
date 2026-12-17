#include "spmv.hpp"

#include <stdexcept>
#include <omp.h>
#include <algorithm>

namespace spmv {

void csr_spmv(const CsrMatrix& A, std::span<const double> x, std::span<double> y) {
  if (x.size() != static_cast<std::size_t>(A.ncols) || y.size() != static_cast<std::size_t>(A.nrows)) {
    throw std::invalid_argument("csr_spmv: x and y dimensions do not match A");
  }

  const int64_t nrows = A.nrows;
  const int64_t* row_ptr = A.row_ptr.data();
  const int32_t* col_idx = A.col_idx.data();
  const double* values = A.values.data();
  const double* x_data = x.data();
  double* y_data = y.data();

  for (int64_t row = 0; row < nrows; ++row) {
    double sum = 0.0;
    const int64_t begin = row_ptr[row];
    const int64_t end = row_ptr[row + 1];
    for (int64_t k = begin; k < end; ++k) {
      sum += values[k] * x_data[col_idx[k]];
    }
    y_data[row] = sum;
  }
}

void csr_spmv_omp(const CsrMatrix& A, std::span<const double> x, std::span<double> y) {
  if (x.size() != static_cast<std::size_t>(A.ncols) || y.size() != static_cast<std::size_t>(A.nrows)) {
    throw std::invalid_argument("csr_spmv_omp: x and y dimensions do not match A");
  }

  const int64_t nrows = A.nrows;
  const int64_t* row_ptr = A.row_ptr.data();
  const int32_t* col_idx = A.col_idx.data();
  const double* values = A.values.data();
  const double* x_data = x.data();
  double* y_data = y.data();

  #pragma omp parallel for schedule(runtime)
  for (int64_t row = 0; row < nrows; ++row) {
    double sum = 0.0;
    const int64_t begin = row_ptr[row];
    const int64_t end = row_ptr[row + 1];
    for (int64_t k = begin; k < end; ++k) {
      sum += values[k] * x_data[col_idx[k]];
    }
    y_data[row] = sum;
  } 
  
}

void csr_spmv_omp_nnz(const CsrMatrix& A, std::span<const double> x, std::span<double> y) {
  if (x.size() != static_cast<std::size_t>(A.ncols) || y.size() != static_cast<std::size_t>(A.nrows)) {
    throw std::invalid_argument("csr_spmv_omp_nnz: x and y dimensions do not match A");
  }

  // TODO(M2 exercise C): replace this throw with the nnz-balanced kernel.
  // See docs/m2_exercises.md. The test suite skips this kernel until then.
  const int32_t* col_idx = A.col_idx.data();
  const double* values = A.values.data();
  const double* x_data = x.data();
  double* y_data = y.data();

  
  int64_t nnz = A.row_ptr.back();
  #pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    const int T = omp_get_num_threads();  

    auto it = std::lower_bound(A.row_ptr.begin(), A.row_ptr.end(), nnz * tid / T);
    int64_t begin_row = it - A.row_ptr.begin();
    it = std::lower_bound(A.row_ptr.begin(), A.row_ptr.end(), nnz * (tid + 1) / T);
    int64_t end_row = it - A.row_ptr.begin();
    for (int64_t row = begin_row; row < end_row; row++) {
      double sum = 0.0;
      const int64_t begin = A.row_ptr[row];
      const int64_t end = A.row_ptr[row + 1];
      for (int64_t k = begin; k < end; ++k) {
        sum += values[k] * x_data[col_idx[k]];
      }
      y_data[row] = sum;
    }
  }
}

}  // namespace spmv
