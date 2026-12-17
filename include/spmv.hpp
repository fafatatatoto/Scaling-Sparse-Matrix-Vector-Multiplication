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

// OpenMP CSR SpMV with an nnz-balanced partition: thread i of T gets one
// contiguous block of rows holding about nnz / T nonzeros, chosen from row_ptr,
// instead of about nrows / T rows. No OpenMP schedule is involved.
// Same contract as csr_spmv, and y must match it bit for bit.
// Milestone 2 exercise: the body is left to write (see docs/m2_exercises.md).
void csr_spmv_omp_nnz(const CsrMatrix& A, std::span<const double> x, std::span<double> y);

}  // namespace spmv
