// M5 exercise D: graph partitioning with METIS. See docs/m5_exercises.md.
// Compiled with SPMV_HAVE_METIS only when CMake finds METIS
// (sudo apt install libmetis-dev, then re-run cmake).
#include "reorder.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#ifdef SPMV_HAVE_METIS
#include <metis.h>
#endif

namespace spmv {

#ifdef SPMV_HAVE_METIS

bool have_metis() { return true; }

std::vector<int32_t> gp_order(const Graph& g, int nparts) {
  if (nparts < 1) {
    throw std::invalid_argument("gp_order: nparts must be >= 1");
  }
  const auto n = static_cast<std::size_t>(g.n);
  std::vector<int32_t> order(n);
  // One part, or a graph with no edges: any order cuts nothing.
  if (nparts == 1 || g.adj.empty()) {
    for (std::size_t v = 0; v < n; ++v) {
      order[v] = static_cast<int32_t>(v);
    }
    return order;
  }

  idx_t nvtxs = static_cast<idx_t>(g.n);
  idx_t ncon = 1;
  idx_t parts = static_cast<idx_t>(std::min<int64_t>(nparts, g.n));
  idx_t edgecut = 0;
  std::vector<idx_t> xadj(g.ptr.begin(), g.ptr.end());
  std::vector<idx_t> adjncy(g.adj.begin(), g.adj.end());
  std::vector<idx_t> part(n, 0);
  idx_t options[METIS_NOPTIONS];
  METIS_SetDefaultOptions(options);
  options[METIS_OPTION_NUMBERING] = 0;
  options[METIS_OPTION_SEED] = 1;  // same partition every run
  const int status = METIS_PartGraphKway(&nvtxs, &ncon, xadj.data(), adjncy.data(), nullptr, nullptr, nullptr,
                                         &parts, nullptr, nullptr, options, &edgecut, part.data());
  if (status != METIS_OK) {
    throw std::runtime_error("gp_order: METIS_PartGraphKway failed with status " + std::to_string(status));
  }

  // Counting sort by part: part 0's vertices first, original order inside a part.
  std::vector<int64_t> start(static_cast<std::size_t>(parts) + 1, 0);
  for (const idx_t p : part) {
    ++start[static_cast<std::size_t>(p) + 1];
  }
  for (std::size_t p = 0; p < static_cast<std::size_t>(parts); ++p) {
    start[p + 1] += start[p];
  }
  for (std::size_t v = 0; v < n; ++v) {
    order[static_cast<std::size_t>(start[static_cast<std::size_t>(part[v])]++)] = static_cast<int32_t>(v);
  }
  return order;
}

#else

bool have_metis() { return false; }

std::vector<int32_t> gp_order(const Graph&, int) {
  throw std::runtime_error("gp_order: built without METIS (sudo apt install libmetis-dev, then re-run cmake)");
}

#endif

}  // namespace spmv
