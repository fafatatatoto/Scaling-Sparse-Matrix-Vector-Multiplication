#pragma once

#include "csr_matrix.hpp"

#include <span>

namespace spmv {

// Serial CSR SpMV: y = A * x.
// Requires x.size() == A.ncols and y.size() == A.nrows.
// Overwrites y. This is not y += Ax.
void csr_spmv(const CsrMatrix& A, std::span<const double> x, std::span<double> y);

// OpenMP row-parallel CSR SpMV: same contract as csr_spmv.
// Thread count comes from OMP_NUM_THREADS or omp_set_num_threads.
// The schedule is schedule(runtime): set it with OMP_SCHEDULE or omp_set_schedule.
// Each row is summed in the same order as csr_spmv, so y matches it bit for bit.
void csr_spmv_omp(const CsrMatrix& A, std::span<const double> x, std::span<double> y);

}  // namespace spmv
