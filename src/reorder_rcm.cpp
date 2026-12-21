// M5 exercise A: reverse Cuthill-McKee. See docs/m5_exercises.md.
// The graph type is in include/reorder.hpp: neighbors of v are
// g.adj[g.ptr[v] .. g.ptr[v+1]-1], and g.degree(v) is how many there are.
#include "reorder.hpp"

#include <algorithm>
#include <numeric>

namespace spmv {

std::vector<int32_t> rcm_order(const Graph& g) {
  const auto n = static_cast<std::size_t>(g.n);
  const auto by_degree = [&](int32_t a, int32_t b) { return g.degree(a) < g.degree(b); };

  // Start candidates: every vertex, lowest degree first (ties by index).
  std::vector<int32_t> starts(n);
  std::iota(starts.begin(), starts.end(), 0);
  std::stable_sort(starts.begin(), starts.end(), by_degree);

  std::vector<int32_t> order;
  order.reserve(n);
  std::vector<char> visited(n, 0);
  std::vector<int32_t> next;
  for (const int32_t s : starts) {
    if (visited[static_cast<std::size_t>(s)]) {
      continue;  // already reached from an earlier start: same component
    }
    // BFS of one component; `order` doubles as the queue.
    visited[static_cast<std::size_t>(s)] = 1;
    std::size_t head = order.size();
    order.push_back(s);
    while (head < order.size()) {
      const int32_t v = order[head++];
      next.clear();
      for (int64_t k = g.ptr[static_cast<std::size_t>(v)]; k < g.ptr[static_cast<std::size_t>(v) + 1]; ++k) {
        const int32_t u = g.adj[static_cast<std::size_t>(k)];
        if (!visited[static_cast<std::size_t>(u)]) {
          visited[static_cast<std::size_t>(u)] = 1;
          next.push_back(u);
        }
      }
      // Neighbor lists are sorted, so stable_sort breaks degree ties by index.
      std::stable_sort(next.begin(), next.end(), by_degree);
      order.insert(order.end(), next.begin(), next.end());
    }
  }
  std::reverse(order.begin(), order.end());
  return order;
}

}  // namespace spmv
