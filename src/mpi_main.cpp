// M4 harness: times one distributed SpMV scheme. Run under mpirun:
//   mpirun --use-hwthread-cpus -np 4 ./build/spmv_mpi data/cant.mtx --scheme row
// Every rank reads the matrix file; the scheme decides what each rank keeps.
#include "mm_io.hpp"
#include "mpi_spmv.hpp"
#include "reorder.hpp"
#include "spmv.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mpi.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using spmv::DistSpmv;
using spmv::Range;
using spmv::Timers;

void usage(std::ostream& out) {
  out << R"(Usage: mpirun -np P spmv_mpi <matrix.mtx> --scheme row|col|2d|row_halo [options]

Distributed CSR SpMV (M4). Checks the result against serial csr_spmv, then
times one SpMV and splits the time into compute and communication.

Options:
  --scheme S         row (1D row), col (1D column), 2d (2D grid), or
                     row_halo (1D row, receives only the x it uses; M5)
  --reorder R        applied before the split (M5): none (default), rcm, random,
                     random_rcm (shuffle, then rcm: can RCM undo a bad order?),
                     degree, gp (METIS, needs a build with METIS), or gray
  --parts K          parts for --reorder gp (default: the number of ranks)
  --csv              print a CSV header and one row (rank 0)
  --csv-out FILE     append one CSV row to FILE (rank 0)
  --min-samples N    timed samples (default 7)
  --min-seconds S    keep sampling until this much timed work (default 1)
  --sample-seconds S target length of one sample (default 0.02)
)";
}

const char* csv_header() {
  return "matrix,nrows,ncols,nnz,scheme,ranks,grid,iters,samples,time_s,compute_s,comm_s,gflops,"
         "max_local_nnz,local_nnz_imbalance,reorder,bandwidth,off_block_fraction,max_halo,total_halo,"
         "parts,reorder_s";
}

// The order --reorder R asks for (empty for none). parts is used by gp only.
std::vector<int32_t> compute_order(const spmv::CsrMatrix& A, const std::string& reorder, int parts) {
  if (reorder == "none") {
    return {};
  }
  if (reorder == "random") {
    return spmv::random_order(A.nrows, 12345);
  }
  if (reorder == "rcm") {
    return spmv::rcm_order(spmv::symmetric_graph(A));
  }
  if (reorder == "random_rcm") {
    // B = shuffled A; new i holds B's row rcm[i], which is A's row shuffle[rcm[i]].
    const std::vector<int32_t> shuffle = spmv::random_order(A.nrows, 12345);
    const std::vector<int32_t> rcm = spmv::rcm_order(spmv::symmetric_graph(spmv::permute_symmetric(A, shuffle)));
    std::vector<int32_t> order(rcm.size());
    for (std::size_t i = 0; i < rcm.size(); ++i) {
      order[i] = shuffle[static_cast<std::size_t>(rcm[i])];
    }
    return order;
  }
  if (reorder == "degree") {
    return spmv::degree_order(spmv::symmetric_graph(A));
  }
  if (reorder == "gp") {
    return spmv::gp_order(spmv::symmetric_graph(A), parts);
  }
  if (reorder == "gray") {
    return spmv::gray_order(A);
  }
  throw std::runtime_error("--reorder must be none, rcm, random, random_rcm, degree, gp or gray");
}

std::string csv_quote(const std::string& text) {
  std::string out = "\"";
  for (char ch : text) {
    if (ch == '"') {
      out.push_back('"');
    }
    out.push_back(ch);
  }
  return out + "\"";
}

double max_over_ranks(double value, MPI_Comm comm) {
  double out = 0;
  MPI_Allreduce(&value, &out, 1, MPI_DOUBLE, MPI_MAX, comm);
  return out;
}

// Gathers every rank's y[y_owned] into a full y on rank 0. Owned ranges are
// disjoint, so a sum of zero-padded vectors puts each piece in place.
std::vector<double> gather_y(const DistSpmv& d, const std::vector<double>& y_local) {
  std::vector<double> full(static_cast<std::size_t>(d.nrows), 0.0);
  std::copy(y_local.begin(), y_local.end(), full.begin() + d.y_owned.begin);
  std::vector<double> out(d.rank == 0 ? full.size() : 0);
  MPI_Reduce(full.data(), d.rank == 0 ? out.data() : nullptr, static_cast<int>(full.size()), MPI_DOUBLE,
             MPI_SUM, 0, d.comm);
  return out;
}

// Returns "" if every rank's y matches serial csr_spmv, otherwise a message (rank 0).
std::string check(DistSpmv& d, const spmv::CsrMatrix& A) {
  std::vector<double> x(static_cast<std::size_t>(A.ncols));
  for (std::size_t j = 0; j < x.size(); ++j) {
    x[j] = 1.0 + 0.25 * static_cast<double>(j % 17);
  }
  const std::vector<double> x_local(x.begin() + d.x_owned.begin, x.begin() + d.x_owned.end);
  std::vector<double> y_local(static_cast<std::size_t>(d.y_owned.size()), -1.0);
  Timers t;
  spmv::step(d, x_local, y_local, t);
  const std::vector<double> got = gather_y(d, y_local);
  if (d.rank != 0) {
    return "";
  }
  std::vector<double> want(static_cast<std::size_t>(A.nrows));
  spmv::csr_spmv(A, x, want);
  for (int64_t i = 0; i < A.nrows; ++i) {
    double scale = 1.0;
    for (int64_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
      scale += std::abs(A.values[k] * x[static_cast<std::size_t>(A.col_idx[k])]);
    }
    const auto u = static_cast<std::size_t>(i);
    if (!(std::abs(got[u] - want[u]) <= 1e-12 * scale)) {
      std::ostringstream msg;
      msg << "y[" << i << "] = " << got[u] << ", want " << want[u];
      return msg.str();
    }
  }
  return "";
}

struct Sample {
  double time_s = 0;
  double compute_s = 0;
  double comm_s = 0;
};

// Runs `iters` steps between barriers; returns per-step times, each the max over ranks.
Sample run_batch(DistSpmv& d, const std::vector<double>& x, std::vector<double>& y, int iters) {
  Timers t;
  MPI_Barrier(d.comm);
  const double t0 = MPI_Wtime();
  for (int it = 0; it < iters; ++it) {
    spmv::step(d, x, y, t);
  }
  const double wall = MPI_Wtime() - t0;
  return {max_over_ranks(wall, d.comm) / iters, max_over_ranks(t.compute_s, d.comm) / iters,
          max_over_ranks(t.comm_s, d.comm) / iters};
}

void write_csv_file(const std::string& path, const std::string& row) {
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path());
  }
  const bool header = !std::filesystem::exists(p) || std::filesystem::file_size(p) == 0;
  std::ofstream out(p, std::ios::app);
  if (!out) {
    throw std::runtime_error("could not open " + path);
  }
  if (header) {
    out << csv_header() << '\n';
  }
  out << row << '\n';
}

int run(int argc, char** argv, int rank) {
  std::string matrix_path;
  std::string scheme_name;
  std::string reorder = "none";
  int parts = 0;
  std::string csv_out;
  bool csv = false;
  int min_samples = 7;
  double min_seconds = 1.0;
  double sample_seconds = 0.02;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(arg + " needs a value");
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      if (rank == 0) {
        usage(std::cout);
        std::cout << "\nMETIS: " << (spmv::have_metis() ? "yes" : "no") << '\n';
      }
      return 0;
    } else if (arg == "--scheme") {
      scheme_name = value();
    } else if (arg == "--reorder") {
      reorder = value();
    } else if (arg == "--parts") {
      parts = std::stoi(value());
      if (parts < 1) {
        throw std::runtime_error("--parts must be >= 1");
      }
    } else if (arg == "--csv") {
      csv = true;
    } else if (arg == "--csv-out") {
      csv_out = value();
    } else if (arg == "--min-samples") {
      min_samples = std::stoi(value());
    } else if (arg == "--min-seconds") {
      min_seconds = std::stod(value());
    } else if (arg == "--sample-seconds") {
      sample_seconds = std::stod(value());
    } else if (!arg.empty() && arg[0] == '-') {
      throw std::runtime_error("unknown option " + arg);
    } else if (matrix_path.empty()) {
      matrix_path = arg;
    } else {
      throw std::runtime_error("unexpected argument " + arg);
    }
  }
  if (matrix_path.empty() || scheme_name.empty()) {
    if (rank == 0) {
      usage(std::cerr);
    }
    return 1;
  }
  spmv::Scheme scheme{};
  if (scheme_name == "row") {
    scheme = spmv::Scheme::row;
  } else if (scheme_name == "col") {
    scheme = spmv::Scheme::col;
  } else if (scheme_name == "2d") {
    scheme = spmv::Scheme::grid2d;
  } else if (scheme_name == "row_halo") {
    scheme = spmv::Scheme::row_halo;
  } else {
    throw std::runtime_error("--scheme must be row, col, 2d or row_halo");
  }

  int nranks = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
  if (parts == 0) {
    parts = nranks;
  }

  // Rank 0 computes the order and broadcasts it, so every rank permutes the
  // same way even if an ordering is not deterministic. reorder_s is rank 0's
  // time for the order plus its permute: the preprocessing a user would pay.
  spmv::CsrMatrix A = spmv::to_csr(spmv::read_matrix_market(matrix_path));
  std::vector<int32_t> order;
  int64_t order_n = 0;
  double reorder_s = 0;
  MPI_Barrier(MPI_COMM_WORLD);
  const double t_reorder = MPI_Wtime();
  if (rank == 0) {
    order = compute_order(A, reorder, parts);
    if (reorder != "none" && !spmv::is_permutation(order, A.nrows)) {
      throw std::runtime_error("--reorder " + reorder + ": result is not a permutation of 0 .. n-1");
    }
    order_n = static_cast<int64_t>(order.size());
  }
  MPI_Bcast(&order_n, 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
  order.resize(static_cast<std::size_t>(order_n));
  MPI_Bcast(order.data(), static_cast<int>(order_n), MPI_INT32_T, 0, MPI_COMM_WORLD);
  if (reorder != "none") {
    A = spmv::permute_symmetric(A, order);
  }
  reorder_s = MPI_Wtime() - t_reorder;
  MPI_Bcast(&reorder_s, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  DistSpmv d = spmv::setup(A, scheme, MPI_COMM_WORLD);

  const std::string problem = check(d, A);
  int bad = problem.empty() ? 0 : 1;
  MPI_Bcast(&bad, 1, MPI_INT, 0, d.comm);
  if (bad != 0) {
    if (rank == 0) {
      std::cerr << "error: distributed result differs from csr_spmv: " << problem << '\n';
    }
    spmv::free_dist(d);
    return 2;
  }

  // Timed runs use x = 1, as in the serial benchmark.
  const std::vector<double> x(static_cast<std::size_t>(d.x_owned.size()), 1.0);
  std::vector<double> y(static_cast<std::size_t>(d.y_owned.size()), 0.0);

  run_batch(d, x, y, 2);  // warm-up
  int iters = 1;
  while (iters < (1 << 24)) {
    const Sample s = run_batch(d, x, y, iters);
    if (s.time_s * iters >= sample_seconds) {
      break;
    }
    iters *= 2;
  }
  std::vector<Sample> samples;
  double total = 0;
  while (static_cast<int>(samples.size()) < min_samples || total < min_seconds) {
    samples.push_back(run_batch(d, x, y, iters));
    total += samples.back().time_s * iters;
    if (samples.size() >= 200) {
      break;
    }
  }
  std::sort(samples.begin(), samples.end(), [](const Sample& a, const Sample& b) { return a.time_s < b.time_s; });
  const Sample med = samples[samples.size() / 2];

  double local_nnz = static_cast<double>(d.local.nnz);
  const double max_local_nnz = max_over_ranks(local_nnz, d.comm);
  spmv::free_dist(d);

  if (rank != 0) {
    return 0;
  }
  const double gflops = 2.0 * static_cast<double>(A.nnz) / med.time_s / 1e9;
  const std::vector<int64_t> halo = spmv::halo_counts(A, d.size);
  const int64_t max_halo = *std::max_element(halo.begin(), halo.end());
  int64_t total_halo = 0;
  for (int64_t h : halo) {
    total_halo += h;
  }
  const int64_t band = spmv::bandwidth(A);
  const double off_block = spmv::off_block_fraction(A, d.size);
  const double imbalance = A.nnz > 0 ? max_local_nnz / (static_cast<double>(A.nnz) / d.size) : 1.0;
  const std::string grid = std::to_string(d.pr) + "x" + std::to_string(d.pc);
  std::ostringstream row;
  row << std::setprecision(16) << std::scientific << csv_quote(matrix_path) << ',' << A.nrows << ',' << A.ncols
      << ',' << A.nnz << ',' << spmv::to_string(scheme) << ',' << d.size << ',' << grid << ',' << iters << ','
      << samples.size() << ',' << med.time_s << ',' << med.compute_s << ',' << med.comm_s << ',' << gflops << ','
      << static_cast<long long>(max_local_nnz) << ',' << imbalance << ',' << reorder << ',' << band << ','
      << off_block << ',' << max_halo << ',' << total_halo << ',' << parts << ',' << reorder_s;
  if (csv) {
    std::cout << csv_header() << '\n' << row.str() << '\n';
  } else {
    std::cout << std::scientific << std::setprecision(4) << "matrix: " << matrix_path << '\n'
              << "scheme: " << spmv::to_string(scheme) << "  ranks: " << d.size << "  grid: " << grid << '\n'
              << "time_s: " << med.time_s << "  (max over ranks, one SpMV)\n"
              << "compute_s: " << med.compute_s << "\n"
              << "comm_s: " << med.comm_s << "\n"
              << "gflops: " << gflops << "\n"
              << "local_nnz_imbalance: " << imbalance << "  (max local nnz / (nnz / ranks))\n"
              << "reorder: " << reorder << "  bandwidth: " << band << "  reorder_s: " << reorder_s
              << (reorder == "gp" ? "  parts: " + std::to_string(parts) : std::string()) << '\n'
              << "off_block_fraction: " << off_block << "  (nnz outside the " << d.size << " diagonal blocks)\n"
              << "halo: max " << max_halo << ", total " << total_halo << "  (x entries row_halo must receive)\n";
  }
  if (!csv_out.empty()) {
    write_csv_file(csv_out, row.str());
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int code = 0;
  try {
    code = run(argc, argv, rank);
  } catch (const std::exception& ex) {
    // Abort rather than return: other ranks may be waiting in a collective.
    std::cerr << "error (rank " << rank << "): " << ex.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
  return code;
}
