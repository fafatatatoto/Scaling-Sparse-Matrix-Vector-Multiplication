#pragma once

// M5: reorder a square matrix so nonzeros gather near the diagonal (fewer
// off-block nonzeros, less communication) or so similar rows sit together
// (better x reuse on one node).
// An order is a list `order` of length n: new index i holds old index order[i].
// Rows and columns are permuted the same way: B[i][j] = A[order[i]][order[j]].

#include "csr_matrix.hpp"

#include <cstdint>
#include <vector>

namespace spmv {

// Undirected graph of a square matrix: i and j are neighbors if A[i][j] or
// A[j][i] is stored, i != j. Neighbor lists are sorted, without duplicates.
struct Graph {
  int64_t n = 0;
  std::vector<int64_t> ptr;  // n + 1 entries; neighbors of v are adj[ptr[v] .. ptr[v+1]-1]
  std::vector<int32_t> adj;
  int64_t degree(int64_t v) const { return ptr[v + 1] - ptr[v]; }
};

Graph symmetric_graph(const CsrMatrix& A);

// ---- Written by you (M5 exercises A, C, D, E; see docs/m5_exercises.md) -----

// Reverse Cuthill-McKee: BFS from a low-degree vertex, visiting each vertex's
// unvisited neighbors in increasing degree; restart from a low-degree
// unvisited vertex for every connected component; reverse the result.
// Returns an order (see top of file).
std::vector<int32_t> rcm_order(const Graph& g);

// Degree order (M5 exercise C): vertices by decreasing degree; equal degrees
// keep their original relative order (smaller index first).
std::vector<int32_t> degree_order(const Graph& g);

// Graph partitioning (M5 exercise D, needs METIS): split g into nparts parts
// with METIS_PartGraphKway (edge-cut objective), then list part 0's vertices,
// then part 1's, ... keeping original relative order inside a part.
// nparts == 1 returns the identity. Throws std::runtime_error if this build
// has no METIS (see have_metis).
std::vector<int32_t> gp_order(const Graph& g, int nparts);

// Gray order (M5 exercise E, optional). Split the columns into 64 segments,
// segment(j) = j * 64 / ncols. Row i's signature has bit s set when row i
// stores an entry in segment s. Rows are sorted by the position of their
// signature in the Gray-code sequence (inverse Gray code of the signature),
// ties by original index. Rows and columns are permuted by the same order.
std::vector<int32_t> gray_order(const CsrMatrix& A);

// ---- Plumbing -----------------------------------------------------------------

// True if this build found METIS (CMake), so gp_order can work.
bool have_metis();

// True if order holds each of 0 .. n-1 exactly once.
bool is_permutation(const std::vector<int32_t>& order, int64_t n);

// B[i][j] = A[order[i]][order[j]], columns sorted in each row. A must be square.
CsrMatrix permute_symmetric(const CsrMatrix& A, const std::vector<int32_t>& order);

// A shuffled order (deterministic for a seed): destroys any locality the file had.
std::vector<int32_t> random_order(int64_t n, uint64_t seed);

// max |i - j| over stored entries.
int64_t bandwidth(const CsrMatrix& A);

// Off-block nonzeros for p contiguous blocks (block_range): the fraction of
// entries whose row and column fall in different blocks. With the 1D row
// scheme these are the entries that need an x owned by another rank.
double off_block_fraction(const CsrMatrix& A, int p);

// Halo volume of the 1D row scheme with p ranks: for rank r, the number of
// distinct columns its rows use that lie outside its own x block. These are
// the x entries a halo exchange must receive.
std::vector<int64_t> halo_counts(const CsrMatrix& A, int p);

}  // namespace spmv
