// M5 plumbing: graphs, permutations and locality metrics. rcm_order is yours,
// in src/reorder_rcm.cpp.
#include "reorder.hpp"

#include "dist.hpp"

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <stdexcept>

namespace spmv {

Graph symmetric_graph(const CsrMatrix& A) {
  if (A.nrows != A.ncols) {
    throw std::invalid_argument("symmetric_graph: matrix must be square");
  }
  const int64_t n = A.nrows;
  // Count each off-diagonal entry in both directions, then sort and dedupe.
  std::vector<int64_t> count(static_cast<std::size_t>(n + 1), 0);
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
      const int64_t j = A.col_idx[k];
      if (j != i) {
        ++count[static_cast<std::size_t>(i + 1)];
        ++count[static_cast<std::size_t>(j + 1)];
      }
    }
  }
  std::partial_sum(count.begin(), count.end(), count.begin());
  std::vector<int32_t> raw(static_cast<std::size_t>(count.back()));
  std::vector<int64_t> fill(count.begin(), count.end() - 1);
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
      const int64_t j = A.col_idx[k];
      if (j != i) {
        raw[static_cast<std::size_t>(fill[static_cast<std::size_t>(i)]++)] = static_cast<int32_t>(j);
        raw[static_cast<std::size_t>(fill[static_cast<std::size_t>(j)]++)] = static_cast<int32_t>(i);
      }
    }
  }
  Graph g;
  g.n = n;
  g.ptr.push_back(0);
  for (int64_t v = 0; v < n; ++v) {
    auto begin = raw.begin() + count[static_cast<std::size_t>(v)];
    auto end = raw.begin() + count[static_cast<std::size_t>(v + 1)];
    std::sort(begin, end);
    end = std::unique(begin, end);
    g.adj.insert(g.adj.end(), begin, end);
    g.ptr.push_back(static_cast<int64_t>(g.adj.size()));
  }
  return g;
}

bool is_permutation(const std::vector<int32_t>& order, int64_t n) {
  if (static_cast<int64_t>(order.size()) != n) {
    return false;
  }
  std::vector<char> seen(static_cast<std::size_t>(n), 0);
  for (int32_t v : order) {
    if (v < 0 || v >= n || seen[static_cast<std::size_t>(v)] != 0) {
      return false;
    }
    seen[static_cast<std::size_t>(v)] = 1;
  }
  return true;
}

CsrMatrix permute_symmetric(const CsrMatrix& A, const std::vector<int32_t>& order) {
  if (A.nrows != A.ncols || !is_permutation(order, A.nrows)) {
    throw std::invalid_argument("permute_symmetric: need a square matrix and a permutation of its size");
  }
  const int64_t n = A.nrows;
  std::vector<int32_t> new_of_old(static_cast<std::size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    new_of_old[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] = static_cast<int32_t>(i);
  }
  CsrMatrix B;
  B.nrows = n;
  B.ncols = n;
  B.nnz = A.nnz;
  B.row_ptr.reserve(static_cast<std::size_t>(n + 1));
  B.col_idx.reserve(static_cast<std::size_t>(A.nnz));
  B.values.reserve(static_cast<std::size_t>(A.nnz));
  B.row_ptr.push_back(0);
  std::vector<std::pair<int32_t, double>> row;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t old = order[static_cast<std::size_t>(i)];
    row.clear();
    for (int64_t k = A.row_ptr[old]; k < A.row_ptr[old + 1]; ++k) {
      row.emplace_back(new_of_old[static_cast<std::size_t>(A.col_idx[k])], A.values[k]);
    }
    std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [j, v] : row) {
      B.col_idx.push_back(j);
      B.values.push_back(v);
    }
    B.row_ptr.push_back(static_cast<int64_t>(B.col_idx.size()));
  }
  return B;
}

std::vector<int32_t> random_order(int64_t n, uint64_t seed) {
  std::vector<int32_t> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  uint64_t state = seed;
  for (int64_t i = n - 1; i > 0; --i) {  // Fisher-Yates with a fixed LCG: same result everywhere
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const auto j = static_cast<int64_t>((state >> 33) % static_cast<uint64_t>(i + 1));
    std::swap(order[static_cast<std::size_t>(i)], order[static_cast<std::size_t>(j)]);
  }
  return order;
}

int64_t bandwidth(const CsrMatrix& A) {
  int64_t band = 0;
  for (int64_t i = 0; i < A.nrows; ++i) {
    for (int64_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
      band = std::max(band, std::abs(i - static_cast<int64_t>(A.col_idx[k])));
    }
  }
  return band;
}

namespace {

// owner[j] = which of p blocks index j falls in.
std::vector<int32_t> block_owner(int64_t n, int p) {
  std::vector<int32_t> owner(static_cast<std::size_t>(n));
  for (int r = 0; r < p; ++r) {
    const Range range = block_range(n, p, r);
    std::fill(owner.begin() + range.begin, owner.begin() + range.end, r);
  }
  return owner;
}

}  // namespace

double off_block_fraction(const CsrMatrix& A, int p) {
  if (A.nnz == 0) {
    return 0.0;
  }
  const std::vector<int32_t> row_owner = block_owner(A.nrows, p);
  const std::vector<int32_t> col_owner = block_owner(A.ncols, p);
  int64_t off = 0;
  for (int64_t i = 0; i < A.nrows; ++i) {
    for (int64_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
      off += row_owner[static_cast<std::size_t>(i)] != col_owner[static_cast<std::size_t>(A.col_idx[k])] ? 1 : 0;
    }
  }
  return static_cast<double>(off) / static_cast<double>(A.nnz);
}

std::vector<int64_t> halo_counts(const CsrMatrix& A, int p) {
  std::vector<int64_t> counts(static_cast<std::size_t>(p), 0);
  std::vector<int32_t> last_rank(static_cast<std::size_t>(A.ncols), -1);
  for (int r = 0; r < p; ++r) {
    const Range rows = block_range(A.nrows, p, r);
    const Range own = block_range(A.ncols, p, r);
    for (int64_t i = rows.begin; i < rows.end; ++i) {
      for (int64_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
        const int64_t j = A.col_idx[k];
        if ((j < own.begin || j >= own.end) && last_rank[static_cast<std::size_t>(j)] != r) {
          last_rank[static_cast<std::size_t>(j)] = r;
          ++counts[static_cast<std::size_t>(r)];
        }
      }
    }
  }
  return counts;
}

}  // namespace spmv
