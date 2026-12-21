// M4 exercises: the three ways to cut y = A*x across MPI ranks.
// What each rank owns is in include/mpi_spmv.hpp (the table above DistSpmv);
// the task cards are in docs/m4_exercises.md. Each function throws
// "not implemented" until you write it; the tests print SKIP until then.
//
// Tools you have:
//   extract_block(A, rows, cols)   this rank's piece of A (include/dist.hpp)
//   block_range(n, parts, index)   who owns which piece of a vector
//   csr_spmv(local, x, y)          the serial kernel from M1 (include/spmv.hpp)
//   timed(t.comm_s, [&] { ... })   adds the time of { ... } to a timer
#include "mpi_spmv.hpp"
#include "spmv.hpp"

#include <stdexcept>
#include <algorithm>
namespace spmv {

// ---- Exercise A: 1D row ------------------------------------------------------

void setup_row(const CsrMatrix& A, DistSpmv& d) {
  d.local = extract_block(A, d.y_owned, {0, A.ncols});
  d.x_work.resize(A.ncols);
  d.counts.resize(d.size);
  d.displs.resize(d.size);
  for (int i = 0; i < d.size; i++) {
    Range r = block_range(A.ncols, d.size, i);
    d.counts[i] = r.size();
    d.displs[i] = r.begin;
  } 

}

void step_row(DistSpmv& d, std::span<const double> x, std::span<double> y, Timers& t) {
  // TODO(M4 exercise A)
  timed(t.comm_s, [&]{
      MPI_Allgatherv(x.data(), (int)x.size(), MPI_DOUBLE, d.x_work.data(), d.counts.data(), d.displs.data(), MPI_DOUBLE, d.comm);
  });
  timed(t.compute_s, [&]{
      csr_spmv(d.local, d.x_work, y);
  });
}

// ---- Exercise B: 1D column ---------------------------------------------------

void setup_col(const CsrMatrix& A, DistSpmv& d) {
  // TODO(M4 exercise B)
  d.local = extract_block(A, {0, A.nrows}, d.x_owned);
  d.y_work.resize(A.nrows);
  d.counts.resize(d.size);
  d.displs.resize(d.size);
  for (int i = 0; i < d.size; i++) {
    Range r = block_range(A.nrows, d.size, i);
    d.counts[i] = r.size();
    d.displs[i] = r.begin;
  }
}

void step_col(DistSpmv& d, std::span<const double> x, std::span<double> y, Timers& t) {
  timed(
    t.compute_s, [&]{
      csr_spmv(d.local, x, d.y_work);
  });
  timed(
    t.comm_s, [&]{
      MPI_Reduce_scatter(d.y_work.data(), y.data(), d.counts.data(), MPI_DOUBLE, MPI_SUM, d.comm);
  });
  
}

// ---- Exercise C: 2D grid -----------------------------------------------------

void setup_grid2d(const CsrMatrix& A, DistSpmv& d) {
  MPI_Comm_split(d.comm, d.my_row, d.my_col, &d.row_comm);   // 同 my_row 的一組
  MPI_Comm_split(d.comm, d.my_col, d.my_row, &d.col_comm);
  Range rows = block_range(A.nrows, d.pr, d.my_row);
  Range cols = block_range(A.ncols, d.pc, d.my_col);
  d.local = extract_block(A, rows, cols);

  d.x_work.resize(cols.size());
  d.y_work.resize(rows.size());
}

void step_grid2d(DistSpmv& d, std::span<const double> x, std::span<double> y, Timers& t) {
  timed(t.comm_s, [&]{
    if (d.my_row == 0) {
      std::copy(x.begin(), x.end(), d.x_work.begin());
    }
    MPI_Bcast(d.x_work.data(), (int)d.x_work.size(), MPI_DOUBLE, 0, d.col_comm);
  });

  timed(t.compute_s, [&]{
    csr_spmv(d.local, d.x_work, d.y_work);
  }); 

  timed(t.comm_s, [&]{
    MPI_Reduce(d.y_work.data(), d.my_col == 0 ? y.data() : nullptr, (int)d.y_work.size(), MPI_DOUBLE, MPI_SUM, 0, d.row_comm);
  });
}

}  // namespace spmv
