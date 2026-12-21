// M5 exercise C: degree order. See docs/m5_exercises.md.
#include "reorder.hpp"

#include <algorithm>
#include <numeric>

namespace spmv {

std::vector<int32_t> degree_order(const Graph& g) {
  std::vector<int32_t> order(static_cast<std::size_t>(g.n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return g.degree(a) > g.degree(b); });
  return order;
}

}  // namespace spmv
