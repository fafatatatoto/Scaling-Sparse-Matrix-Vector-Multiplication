#pragma once

// Distributed CSR SpMV over MPI: three ways to cut the matrix (M4).
// The harness (src/mpi_main.cpp) and the tests call setup() once, then step()
// many times. Your code is in src/mpi_spmv.cpp; see docs/m4_exercises.md.

#include "csr_matrix.hpp"
#include "dist.hpp"

#include <mpi.h>

#include <span>
#include <vector>

namespace spmv {

enum class Scheme { row, col, grid2d, row_halo };

const char* to_string(Scheme scheme);

// Time spent in each kind of work, summed over calls. Wrap each part of your
// step in timed(): communication (MPI calls) in t.comm_s, local SpMV in t.compute_s.
struct Timers {
  double compute_s = 0;
  double comm_s = 0;
};

template <class F>
void timed(double& total, F&& work) {
  const double t0 = MPI_Wtime();
  work();
  total += MPI_Wtime() - t0;
}

// One rank's share of a distributed y = A*x, with n = nrows, m = ncols, p ranks.
//
// Where x starts and where y must end up (setup() fills these; do not change them):
//
//   scheme   this rank's block of A                 x_owned (input)          y_owned (output)
//   row      rows block_range(n,p,rank), all cols   block_range(m,p,rank)    block_range(n,p,rank)
//   col      all rows, cols block_range(m,p,rank)   block_range(m,p,rank)    block_range(n,p,rank)
//   row_halo same as row (M5: receives only the x entries its rows use)
//   grid2d   rows block_range(n,pr,my_row),         grid row 0 only:         grid col 0 only:
//            cols block_range(m,pc,my_col)          block_range(m,pc,my_col) block_range(n,pr,my_row)
//
// In grid2d, rank = my_row * pc + my_col. Ranks outside grid row 0 hold no x,
// ranks outside grid col 0 return no y (their x_owned / y_owned are empty).
struct DistSpmv {
  Scheme scheme = Scheme::row;
  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0;
  int size = 1;
  int64_t nrows = 0;  // of the whole matrix
  int64_t ncols = 0;

  // grid2d: grid shape (grid_shape(size)) and this rank's position. 1D: 1 x size.
  int pr = 1;
  int pc = 1;
  int my_row = 0;
  int my_col = 0;

  Range x_owned;
  Range y_owned;

  // ---- Filled by your setup_* ----
  // This rank's block of A, as extract_block returns it (local column indices).
  CsrMatrix local;
  // grid2d: communicators of the ranks in my grid row / grid column
  // (MPI_Comm_split). setup() frees them in free_dist().
  MPI_Comm row_comm = MPI_COMM_NULL;
  MPI_Comm col_comm = MPI_COMM_NULL;
  // Scratch space for step_*, sized in setup so step allocates nothing.
  std::vector<double> x_work;
  std::vector<double> y_work;
  std::vector<int> counts;
  std::vector<int> displs;

  // row_halo (M5): the halo exchange plan, built once in setup_row_halo.
  // Indexed by rank q; counts and displs are what MPI_Alltoallv takes.
  std::vector<int> send_counts;   // how many of my x entries rank q needs
  std::vector<int> send_displs;   // where q's part starts in send_idx / send_buf
  std::vector<int32_t> send_idx;  // which entries: positions inside my x (0 = x_owned.begin)
  std::vector<int> recv_counts;   // how many x entries I need from rank q
  std::vector<int> recv_displs;
  std::vector<int32_t> recv_idx;  // which entries: global column index, where it goes in x_work
  std::vector<double> send_buf;
  std::vector<double> recv_buf;
};

// Fills the fields above the "your setup" line, then calls setup_row,
// setup_col or setup_grid2d. Every rank passes the whole matrix A.
DistSpmv setup(const CsrMatrix& A, Scheme scheme, MPI_Comm comm);

// One SpMV: x holds x[x_owned], y receives y[y_owned]. Calls step_row,
// step_col or step_grid2d and adds their time to t.
void step(DistSpmv& d, std::span<const double> x, std::span<double> y, Timers& t);

// Frees row_comm and col_comm if set.
void free_dist(DistSpmv& d);

// ---- Written by you (src/mpi_spmv.cpp) --------------------------------------
void setup_row(const CsrMatrix& A, DistSpmv& d);
void step_row(DistSpmv& d, std::span<const double> x, std::span<double> y, Timers& t);
void setup_col(const CsrMatrix& A, DistSpmv& d);
void step_col(DistSpmv& d, std::span<const double> x, std::span<double> y, Timers& t);
void setup_grid2d(const CsrMatrix& A, DistSpmv& d);
void step_grid2d(DistSpmv& d, std::span<const double> x, std::span<double> y, Timers& t);
// M5 exercise B: 1D row with a halo exchange instead of Allgatherv.
void setup_row_halo(const CsrMatrix& A, DistSpmv& d);
void step_row_halo(DistSpmv& d, std::span<const double> x, std::span<double> y, Timers& t);

}  // namespace spmv
