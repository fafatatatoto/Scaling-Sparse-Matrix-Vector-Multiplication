#pragma once

#include "csr_matrix.hpp"

#include <cstdint>

namespace spmv {

// Half-open index range [begin, end).
struct Range {
  int64_t begin = 0;
  int64_t end = 0;
  int64_t size() const { return end - begin; }
};

// Piece `index` of `n` items cut into `parts` contiguous pieces, the way
// libgomp's schedule(static) does it: q = n / parts, r = n % parts, the first
// r pieces get q + 1 items. A piece is empty when parts > n.
Range block_range(int64_t n, int parts, int index);

// The submatrix A[rows, cols] as its own CSR: row i of the result is row
// rows.begin + i of A, column j of the result is column cols.begin + j of A.
// nrows = rows.size(), ncols = cols.size().
CsrMatrix extract_block(const CsrMatrix& A, Range rows, Range cols);

// Process grid for the 2D scheme: pr x pc = p with pr <= pc and pr as close
// to sqrt(p) as possible. 1 -> 1x1, 2 -> 1x2, 4 -> 2x2, 6 -> 2x3, 8 -> 2x4, 9 -> 3x3.
struct Grid {
  int pr = 1;
  int pc = 1;
};

Grid grid_shape(int p);

// Which of `parts` block_range pieces index j falls in (the inverse of block_range).
int owner_of(int64_t j, int64_t n, int parts);

}  // namespace spmv
