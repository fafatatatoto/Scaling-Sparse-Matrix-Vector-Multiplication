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

// ---- M5 exercise B: 1D row with a halo exchange -----------------------------
// See docs/m5_exercises.md. The plan fields (send_* / recv_*) are described in
// include/mpi_spmv.hpp; owner_of(j, n, p) tells which rank owns x[j].

void setup_row_halo(const CsrMatrix& A, DistSpmv& d) {
  d.local = extract_block(A, d.y_owned, {0, A.ncols});
  d.x_work.assign(static_cast<std::size_t>(A.ncols), 0.0);

  // Columns my rows use that another rank owns, sorted and unique. Owners are
  // increasing in j, so this list is already grouped by owner.
  d.recv_idx.clear();
  for (const int32_t j : d.local.col_idx) {
    if (j < d.x_owned.begin || j >= d.x_owned.end) {
      d.recv_idx.push_back(j);
    }
  }
  std::sort(d.recv_idx.begin(), d.recv_idx.end());
  d.recv_idx.erase(std::unique(d.recv_idx.begin(), d.recv_idx.end()), d.recv_idx.end());

  d.recv_counts.assign(static_cast<std::size_t>(d.size), 0);
  for (const int32_t j : d.recv_idx) {
    ++d.recv_counts[static_cast<std::size_t>(owner_of(j, A.ncols, d.size))];
  }
  d.recv_displs.assign(static_cast<std::size_t>(d.size), 0);
  for (int q = 1; q < d.size; ++q) {
    d.recv_displs[q] = d.recv_displs[q - 1] + d.recv_counts[q - 1];
  }

  // Tell each owner which of its entries I need: first how many, then which.
  d.send_counts.assign(static_cast<std::size_t>(d.size), 0);
  MPI_Alltoall(d.recv_counts.data(), 1, MPI_INT, d.send_counts.data(), 1, MPI_INT, d.comm);
  d.send_displs.assign(static_cast<std::size_t>(d.size), 0);
  for (int q = 1; q < d.size; ++q) {
    d.send_displs[q] = d.send_displs[q - 1] + d.send_counts[q - 1];
  }
  const int nsend = d.size > 0 ? d.send_displs[d.size - 1] + d.send_counts[d.size - 1] : 0;
  d.send_idx.assign(static_cast<std::size_t>(nsend), 0);
  MPI_Alltoallv(d.recv_idx.data(), d.recv_counts.data(), d.recv_displs.data(), MPI_INT32_T, d.send_idx.data(),
                d.send_counts.data(), d.send_displs.data(), MPI_INT32_T, d.comm);
  for (int32_t& j : d.send_idx) {
    j -= static_cast<int32_t>(d.x_owned.begin);  // global column -> position in my x
  }

  d.send_buf.assign(d.send_idx.size(), 0.0);
  d.recv_buf.assign(d.recv_idx.size(), 0.0);
}

void step_row_halo(DistSpmv& d, std::span<const double> x, std::span<double> y, Timers& t) {
  timed(t.comm_s, [&] {
    for (std::size_t k = 0; k < d.send_idx.size(); ++k) {
      d.send_buf[k] = x[static_cast<std::size_t>(d.send_idx[k])];
    }
    MPI_Alltoallv(d.send_buf.data(), d.send_counts.data(), d.send_displs.data(), MPI_DOUBLE, d.recv_buf.data(),
                  d.recv_counts.data(), d.recv_displs.data(), MPI_DOUBLE, d.comm);
    for (std::size_t k = 0; k < d.recv_idx.size(); ++k) {
      d.x_work[static_cast<std::size_t>(d.recv_idx[k])] = d.recv_buf[k];
    }
    std::copy(x.begin(), x.end(), d.x_work.begin() + d.x_owned.begin);
  });
  timed(t.compute_s, [&] { csr_spmv(d.local, d.x_work, y); });
}

}  // namespace spmv
