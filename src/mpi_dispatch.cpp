// Fills the grid and ownership fields and dispatches to the scheme's setup_* / step_*.
#include "mpi_spmv.hpp"

#include <stdexcept>

namespace spmv {

const char* to_string(Scheme scheme) {
  switch (scheme) {
    case Scheme::row:
      return "row";
    case Scheme::col:
      return "col";
    case Scheme::grid2d:
      return "2d";
    case Scheme::row_halo:
      return "row_halo";
  }
  return "unknown";
}

DistSpmv setup(const CsrMatrix& A, Scheme scheme, MPI_Comm comm) {
  DistSpmv d;
  d.scheme = scheme;
  d.comm = comm;
  MPI_Comm_rank(comm, &d.rank);
  MPI_Comm_size(comm, &d.size);
  d.nrows = A.nrows;
  d.ncols = A.ncols;

  switch (scheme) {
    case Scheme::row:
      d.pr = 1;
      d.pc = d.size;
      d.x_owned = block_range(A.ncols, d.size, d.rank);
      d.y_owned = block_range(A.nrows, d.size, d.rank);
      setup_row(A, d);
      break;
    case Scheme::row_halo:
      d.pr = 1;
      d.pc = d.size;
      d.x_owned = block_range(A.ncols, d.size, d.rank);
      d.y_owned = block_range(A.nrows, d.size, d.rank);
      setup_row_halo(A, d);
      break;
    case Scheme::col:
      d.pr = 1;
      d.pc = d.size;
      d.x_owned = block_range(A.ncols, d.size, d.rank);
      d.y_owned = block_range(A.nrows, d.size, d.rank);
      setup_col(A, d);
      break;
    case Scheme::grid2d: {
      const Grid g = grid_shape(d.size);
      d.pr = g.pr;
      d.pc = g.pc;
      d.my_row = d.rank / d.pc;
      d.my_col = d.rank % d.pc;
      const Range xr = block_range(A.ncols, d.pc, d.my_col);
      const Range yr = block_range(A.nrows, d.pr, d.my_row);
      d.x_owned = d.my_row == 0 ? xr : Range{xr.begin, xr.begin};
      d.y_owned = d.my_col == 0 ? yr : Range{yr.begin, yr.begin};
      setup_grid2d(A, d);
      break;
    }
  }
  return d;
}

void step(DistSpmv& d, std::span<const double> x, std::span<double> y, Timers& t) {
  if (x.size() != static_cast<std::size_t>(d.x_owned.size()) ||
      y.size() != static_cast<std::size_t>(d.y_owned.size())) {
    throw std::invalid_argument("step: x and y must have the sizes of x_owned and y_owned");
  }
  switch (d.scheme) {
    case Scheme::row:
      return step_row(d, x, y, t);
    case Scheme::col:
      return step_col(d, x, y, t);
    case Scheme::grid2d:
      return step_grid2d(d, x, y, t);
    case Scheme::row_halo:
      return step_row_halo(d, x, y, t);
  }
}

void free_dist(DistSpmv& d) {
  if (d.row_comm != MPI_COMM_NULL) {
    MPI_Comm_free(&d.row_comm);
  }
  if (d.col_comm != MPI_COMM_NULL) {
    MPI_Comm_free(&d.col_comm);
  }
}

}  // namespace spmv
