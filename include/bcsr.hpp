#pragma once

#include "csr_matrix.hpp"
#include "traffic.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace spmv {

// Block CSR (BCSR) with fixed r-by-c blocks aligned to the grid:
// block (bi, bj) covers rows bi*r .. bi*r+r-1 and columns bj*c .. bj*c+c-1.
// A block is stored if it holds at least one CSR entry; its other cells are
// stored as explicit zeros (the "fill").
//
// Layout:
//   block_row_ptr  nb_rows + 1 entries. Block row bi owns blocks
//                  block_row_ptr[bi] .. block_row_ptr[bi+1]-1.
//   block_col      one entry per block: the block column bj (not the first
//                  column; that is bj * c). Strictly increasing within a block row.
//   values         r * c doubles per block, row-major inside the block:
//                  cell (i, j) of block k is values[k*r*c + i*c + j].
//
// Edges: nrows and ncols need not be multiples of r and c. The last block row
// and block column may hang over the edge; those cells are zero. SpMV kernels
// on BCSR take padded vectors (see padded_x_size / padded_y_size) so the
// kernel never needs an edge check.
struct BcsrMatrix {
  int r = 1;
  int c = 1;
  int64_t nrows = 0;    // of the original matrix
  int64_t ncols = 0;    // of the original matrix
  int64_t nnz = 0;      // CSR entries, without fill
  int64_t nb_rows = 0;  // ceil(nrows / r)
  int64_t nb_cols = 0;  // ceil(ncols / c)
  int64_t nblocks = 0;
  std::vector<int64_t> block_row_ptr;
  std::vector<int32_t> block_col;
  std::vector<double> values;
};

inline int64_t padded_x_size(const BcsrMatrix& A) {
  return A.nb_cols * A.c;
}

inline int64_t padded_y_size(const BcsrMatrix& A) {
  return A.nb_rows * A.r;
}

// Throws invalid_argument unless x.size() == padded_x_size(A) and
// y.size() == padded_y_size(A). `name` goes into the message.
void require_bcsr_sizes(const BcsrMatrix& A, std::span<const double> x, std::span<double> y,
                        const char* name);

// ---- Written by you (M3 exercises; see docs/m3_exercises.md) --------------

// Exercise A: convert CSR to r-by-c BCSR as described above.
// Requires r >= 1 and c >= 1. nblocks must equal block_stats(A, r, c).nblocks.
BcsrMatrix csr_to_bcsr(const CsrMatrix& A, int r, int c);

// Exercise B: y = A*x for any r and c, with loops over i < r and j < c.
// x and y are padded (require_bcsr_sizes). Overwrites all of y, padding rows included.
void bcsr_spmv(const BcsrMatrix& A, std::span<const double> x, std::span<double> y);

// Exercise C: same contract, but r and c are compile-time constants, so the
// compiler can fully unroll the block. Dispatches on (A.r, A.c) to
// bcsr_spmv_fixed<R, C>; throws invalid_argument for a size not in
// unrolled_block_sizes().
void bcsr_spmv_unrolled(const BcsrMatrix& A, std::span<const double> x, std::span<double> y);

// ---- Plumbing ---------------------------------------------------------------

struct BlockSize {
  int r = 1;
  int c = 1;
};

// The sizes bcsr_spmv_unrolled supports, which are also the default sweep.
const std::vector<BlockSize>& unrolled_block_sizes();

// Fill statistics computed straight from CSR, independent of csr_to_bcsr.
// fill_ratio = nblocks * r * c / nnz: stored cells per real nonzero, >= 1.
struct BlockStats {
  int r = 1;
  int c = 1;
  int64_t nblocks = 0;
  int64_t unique_block_cols = 0;  // distinct bj over the whole matrix
  double fill_ratio = 1.0;
};

BlockStats block_stats(const CsrMatrix& A, int r, int c);

// Model traffic for one BCSR SpMV, the BCSR version of estimate_traffic:
//   values         8 * nblocks * r * c   (fill included)
//   block_col      4 * nblocks
//   block_row_ptr  8 * (nb_rows + 1)
//   y              16 * nb_rows * r      (read for write-allocate, then written)
//   x reused       8 * c * unique_block_cols
//   x reloaded     8 * nblocks * c       (each block loads its c entries of x once
//                                         and uses them for all r rows)
// unique_cols in the result is c * unique_block_cols (x entries touched, padding included).
TrafficEstimate estimate_traffic_bcsr(const CsrMatrix& A, int r, int c);

}  // namespace spmv
