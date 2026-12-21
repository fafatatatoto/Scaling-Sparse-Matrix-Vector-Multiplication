// M5 exercise E (optional): Gray order. See docs/m5_exercises.md.
#include "reorder.hpp"

#include <algorithm>
#include <numeric>

namespace spmv {

std::vector<int32_t> gray_order(const CsrMatrix& A) {
  const auto n = static_cast<std::size_t>(A.nrows);
  std::vector<uint64_t> key(n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    uint64_t sig = 0;
    for (int64_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
      const int64_t segment = static_cast<int64_t>(A.col_idx[static_cast<std::size_t>(k)]) * 64 / A.ncols;
      sig |= uint64_t{1} << segment;
    }
    // Inverse Gray code: bit b becomes the XOR of bits b and above, which is
    // the signature's position in the Gray-code sequence.
    for (int shift = 1; shift < 64; shift *= 2) {
      sig ^= sig >> shift;
    }
    key[i] = sig;
  }
  std::vector<int32_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    return key[static_cast<std::size_t>(a)] < key[static_cast<std::size_t>(b)];
  });
  return order;
}

}  // namespace spmv
