// M4 tests. ctest runs this under mpirun with 1, 2, 3 and 4 ranks.
// Each scheme prints SKIP until its setup and step are written.
#include "mm_io.hpp"
#include "mpi_spmv.hpp"
#include "reorder.hpp"
#include "source_dir.hpp"
#include "spmv.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failed = 0;
int g_rank = 0;

void fail(const std::string& message) {
  std::cerr << "rank " << g_rank << ": " << message << '\n';
  ++g_failed;
}

spmv::CsrMatrix random_csr(int64_t nrows, int64_t ncols, double density, uint64_t seed) {
  spmv::CsrMatrix A;
  A.nrows = nrows;
  A.ncols = ncols;
  A.row_ptr.push_back(0);
  uint64_t state = seed;
  const auto next = [&state] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) / 9007199254740992.0;
  };
  for (int64_t i = 0; i < nrows; ++i) {
    for (int64_t j = 0; j < ncols; ++j) {
      if (next() < density) {
        A.col_idx.push_back(static_cast<int32_t>(j));
        A.values.push_back(next() * 2.0 - 1.0);
      }
    }
    A.row_ptr.push_back(static_cast<int64_t>(A.col_idx.size()));
  }
  A.nnz = static_cast<int64_t>(A.col_idx.size());
  return A;
}

// Returns false (and prints SKIP on rank 0) if the scheme is not written yet.
bool test_scheme(spmv::Scheme scheme, const std::string& name, const spmv::CsrMatrix& A) {
  const std::string label = std::string(spmv::to_string(scheme)) + " on " + name;
  spmv::DistSpmv d;
  try {
    d = spmv::setup(A, scheme, MPI_COMM_WORLD);
  } catch (const std::logic_error& error) {
    if (std::string(error.what()).find("not implemented") == std::string::npos) {
      throw;
    }
    if (g_rank == 0) {
      std::cout << "SKIP " << error.what() << '\n';
    }
    return false;
  }

  // The local blocks must cover A exactly once.
  long long local_nnz = d.local.nnz;
  long long total_nnz = 0;
  MPI_Allreduce(&local_nnz, &total_nnz, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (g_rank == 0 && total_nnz != A.nnz) {
    fail(label + ": local nnz over all ranks is " + std::to_string(total_nnz) + ", A has " +
         std::to_string(A.nnz) + " (blocks overlap or miss entries)");
  }

  // row_halo: the receive plan must match the model's halo size for this rank.
  if (scheme == spmv::Scheme::row_halo) {
    long long planned = 0;
    for (int c : d.recv_counts) {
      planned += c;
    }
    const int64_t want = spmv::halo_counts(A, d.size)[static_cast<std::size_t>(d.rank)];
    if (planned != want || static_cast<long long>(d.recv_idx.size()) != want) {
      fail(label + ": plans to receive " + std::to_string(planned) + " x entries (recv_idx has " +
           std::to_string(d.recv_idx.size()) + "), but its rows use " + std::to_string(want) +
           " columns outside x_owned");
    }
  }

  std::vector<double> x(static_cast<std::size_t>(A.ncols));
  for (std::size_t j = 0; j < x.size(); ++j) {
    x[j] = 1.0 + 0.25 * static_cast<double>(j % 17);
  }
  std::vector<double> want(static_cast<std::size_t>(A.nrows));
  spmv::csr_spmv(A, x, want);
  const std::vector<double> x_local(x.begin() + d.x_owned.begin, x.begin() + d.x_owned.end);

  // Three calls: step must give the same answer when called again (scratch reused).
  for (int call = 0; call < 3; ++call) {
    std::vector<double> y_local(static_cast<std::size_t>(d.y_owned.size()), -1.0);
    spmv::Timers t;
    try {
      spmv::step(d, x_local, y_local, t);
    } catch (const std::logic_error& error) {
      if (std::string(error.what()).find("not implemented") == std::string::npos) {
        throw;
      }
      if (g_rank == 0 && call == 0) {
        std::cout << "SKIP " << error.what() << '\n';
      }
      spmv::free_dist(d);
      return false;
    }
    if (t.compute_s <= 0.0 && d.local.nnz > 0) {
      fail(label + ": compute_s is 0; wrap the local SpMV in timed(t.compute_s, ...)");
    }
    for (int64_t i = 0; i < d.y_owned.size(); ++i) {
      const int64_t row = d.y_owned.begin + i;
      double scale = 1.0;
      for (int64_t k = A.row_ptr[row]; k < A.row_ptr[row + 1]; ++k) {
        scale += std::abs(A.values[k] * x[static_cast<std::size_t>(A.col_idx[k])]);
      }
      const double got = y_local[static_cast<std::size_t>(i)];
      const double expected = want[static_cast<std::size_t>(row)];
      if (!(std::abs(got - expected) <= 1e-12 * scale)) {
        fail(label + " (call " + std::to_string(call + 1) + "): y[" + std::to_string(row) + "] = " +
             std::to_string(got) + ", want " + std::to_string(expected));
        break;
      }
    }
  }
  spmv::free_dist(d);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  std::vector<std::pair<std::string, spmv::CsrMatrix>> matrices;
  for (const char* name : {"tiny.mtx", "tiny_symmetric.mtx", "tiny_rectangular.mtx", "tiny_duplicates.mtx"}) {
    matrices.emplace_back(name, spmv::to_csr(spmv::read_matrix_market(std::string(SPMV_SOURCE_DIR) +
                                                                      "/benchmarks/" + name)));
  }
  matrices.emplace_back("random 37x29", random_csr(37, 29, 0.15, 1));
  matrices.emplace_back("random 64x64", random_csr(64, 64, 0.3, 2));
  matrices.emplace_back("random 1x9", random_csr(1, 9, 0.5, 3));  // fewer rows than ranks
  matrices.emplace_back("random 20x20 empty", random_csr(20, 20, 0.0, 4));
  matrices.emplace_back("random 40x40 sparse", random_csr(40, 40, 0.04, 5));  // some ranks need nothing

  try {
    for (spmv::Scheme scheme :
         {spmv::Scheme::row, spmv::Scheme::col, spmv::Scheme::grid2d, spmv::Scheme::row_halo}) {
      for (const auto& [name, A] : matrices) {
        if (!test_scheme(scheme, name, A)) {
          break;
        }
      }
    }
  } catch (const std::exception& ex) {
    std::cerr << "rank " << g_rank << ": " << ex.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  int failed = 0;
  MPI_Allreduce(&g_failed, &failed, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (g_rank == 0) {
    std::cout << (failed == 0 ? "ok" : "FAILED") << " (" << size << " ranks)\n";
  }
  MPI_Finalize();
  return failed == 0 ? 0 : 1;
}
