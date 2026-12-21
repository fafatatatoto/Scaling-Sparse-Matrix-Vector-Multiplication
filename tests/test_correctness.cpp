#include "bcsr.hpp"
#include "benchmark.hpp"
#include "check.hpp"
#include "dense.hpp"
#include "dist.hpp"
#include "mm_io.hpp"
#include "reorder.hpp"
#include "source_dir.hpp"
#include "spmv.hpp"
#include "stream.hpp"
#include "traffic.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failed = 0;

void fail(const std::string& message) {
  std::cerr << message << '\n';
  ++g_failed;
}

void expect(bool condition, const char* expression, const char* file, int line) {
  if (!condition) {
    fail(std::string(file) + ":" + std::to_string(line) + " failed: " + expression);
  }
}

void expect_close(double got, double want, const char* file, int line) {
  const double scale = std::max(1.0, std::max(std::abs(got), std::abs(want)));
  if (std::abs(got - want) > 1e-9 * scale) {
    fail(std::string(file) + ":" + std::to_string(line) + " got " + std::to_string(got) + " want " +
         std::to_string(want));
  }
}

#define EXPECT(cond) expect((cond), #cond, __FILE__, __LINE__)
#define EXPECT_CLOSE(got, want) expect_close((got), (want), __FILE__, __LINE__)

std::string fixture(const char* name) {
  return std::string(SPMV_SOURCE_DIR) + "/benchmarks/" + name;
}

std::vector<double> multiply(const spmv::CsrMatrix& matrix, const std::vector<double>& x) {
  std::vector<double> y(static_cast<std::size_t>(matrix.nrows), 0.0);
  spmv::csr_spmv(matrix, x, y);
  return y;
}

spmv::CsrMatrix load_fixture(const char* name, spmv::MtxData* mtx = nullptr) {
  spmv::MtxData data = spmv::read_matrix_market(fixture(name));
  spmv::CsrMatrix matrix = spmv::to_csr(data);
  if (mtx != nullptr) {
    *mtx = std::move(data);
  }
  return matrix;
}

spmv::MtxData parse_text(const char* name, const std::string& text) {
  std::istringstream in(text);
  return spmv::read_matrix_market(in, name);
}

template <class F>
void expect_error(const char* label, F&& function) {
  try {
    function();
    fail(std::string(label) + ": expected MtxError");
  } catch (const spmv::MtxError&) {
  }
}

void test_tiny() {
  spmv::MtxData mtx;
  const spmv::CsrMatrix matrix = load_fixture("tiny.mtx", &mtx);
  EXPECT(matrix.nrows == 4);
  EXPECT(matrix.ncols == 4);
  EXPECT(mtx.stored_nnz == 6);
  EXPECT(mtx.row.size() == 6);
  EXPECT(matrix.nnz == 6);
  EXPECT(matrix.row_ptr.size() == 5);
  EXPECT(matrix.row_ptr[0] == 0);
  EXPECT(matrix.row_ptr[1] == 2);
  EXPECT(matrix.row_ptr[2] == 3);
  EXPECT(matrix.row_ptr[3] == 5);
  EXPECT(matrix.row_ptr[4] == 6);
  EXPECT(matrix.col_idx[0] == 0);
  EXPECT(matrix.col_idx[1] == 1);
  EXPECT(matrix.values[0] == 1.0);
  EXPECT(matrix.values[1] == 2.0);

  const std::vector<double> y = multiply(matrix, {1, 2, 3, 4});
  EXPECT_CLOSE(y[0], 5);
  EXPECT_CLOSE(y[1], 6);
  EXPECT_CLOSE(y[2], 24);
  EXPECT_CLOSE(y[3], 24);

  const spmv::TrafficEstimate traffic = spmv::estimate_traffic(matrix);
  EXPECT(traffic.unique_cols == 3);
  EXPECT(traffic.bytes_x_reused == 200);
  EXPECT(traffic.bytes_x_reloaded == 224);

  const spmv::SpmvCheck compared = spmv::check_csr_against_mtx(matrix, mtx);
  EXPECT(compared.max_rel_err < 1e-12);
}

void test_symmetric() {
  spmv::MtxData mtx;
  const spmv::CsrMatrix matrix = load_fixture("tiny_symmetric.mtx", &mtx);
  EXPECT(mtx.symmetry == spmv::MtxSymmetry::Symmetric);
  EXPECT(mtx.stored_nnz == 4);
  EXPECT(mtx.row.size() == 6);
  EXPECT(matrix.nnz == 6);
  const std::vector<double> y = multiply(matrix, {1, 2, 3});
  EXPECT_CLOSE(y[0], 5);
  EXPECT_CLOSE(y[1], 20);
  EXPECT_CLOSE(y[2], 8);
}

void test_upper_triangle() {
  const spmv::MtxData mtx = parse_text("upper",
                                       "%%MatrixMarket matrix coordinate real symmetric\n"
                                       "2 2 2\n"
                                       "1 1 1.0\n"
                                       "1 2 3.0\n");
  const spmv::CsrMatrix matrix = spmv::to_csr(mtx);
  EXPECT(matrix.nnz == 3);
  const std::vector<double> y = multiply(matrix, {1, 2});
  EXPECT_CLOSE(y[0], 7);
  EXPECT_CLOSE(y[1], 3);
}

void test_skew() {
  const spmv::CsrMatrix matrix = load_fixture("tiny_skew.mtx");
  EXPECT(matrix.nnz == 4);
  const std::vector<double> y = multiply(matrix, {1, 2, 3});
  EXPECT_CLOSE(y[0], 3);
  EXPECT_CLOSE(y[1], 1.5);
  EXPECT_CLOSE(y[2], -2);
}

void test_skew_zero_diagonal_is_dropped() {
  const spmv::MtxData mtx = parse_text("skew0",
                                       "%%MatrixMarket matrix coordinate real skew-symmetric\n"
                                       "2 2 2\n"
                                       "1 1 0.0\n"
                                       "2 1 4.0\n");
  const spmv::CsrMatrix matrix = spmv::to_csr(mtx);
  EXPECT(mtx.stored_nnz == 2);
  EXPECT(matrix.nnz == 2);
  const std::vector<double> y = multiply(matrix, {1, 2});
  EXPECT_CLOSE(y[0], -8);
  EXPECT_CLOSE(y[1], 4);
}

void test_pattern() {
  const spmv::CsrMatrix matrix = load_fixture("tiny_pattern.mtx");
  EXPECT(matrix.nnz == 2);
  EXPECT(matrix.values[0] == 1.0);
  EXPECT(matrix.values[1] == 1.0);
  const std::vector<double> y = multiply(matrix, {1, 2});
  EXPECT_CLOSE(y[0], 2);
  EXPECT_CLOSE(y[1], 1);
}

void test_duplicates() {
  spmv::MtxData mtx;
  const spmv::CsrMatrix matrix = load_fixture("tiny_duplicates.mtx", &mtx);
  EXPECT(mtx.row.size() == 4);
  EXPECT(matrix.nnz == 3);
  const std::vector<double> y = multiply(matrix, {1, 2});
  EXPECT_CLOSE(y[0], 11);
  EXPECT_CLOSE(y[1], 3);
  const spmv::SpmvCheck compared = spmv::check_csr_against_mtx(matrix, mtx);
  EXPECT(compared.max_rel_err < 1e-12);
}

void test_rectangular() {
  const spmv::CsrMatrix matrix = load_fixture("tiny_rectangular.mtx");
  EXPECT(matrix.nrows == 2);
  EXPECT(matrix.ncols == 3);
  const std::vector<double> y = multiply(matrix, {1, 2, 3});
  EXPECT_CLOSE(y[0], 7);
  EXPECT_CLOSE(y[1], 10);
}

void test_integer_and_fortran_exponent() {
  const spmv::CsrMatrix matrix = load_fixture("tiny_integer.mtx");
  const std::vector<double> y = multiply(matrix, {1, 2});
  EXPECT_CLOSE(y[0], 6);
  EXPECT_CLOSE(y[1], -4);

  const spmv::MtxData mtx = parse_text("fortran",
                                       "%%MatrixMarket matrix coordinate real general\n"
                                       "1 1 1\n"
                                       "1 1 2.5D+01\n");
  const spmv::CsrMatrix fortran = spmv::to_csr(mtx);
  const std::vector<double> y_fortran = multiply(fortran, {1});
  EXPECT_CLOSE(y_fortran[0], 25);
}

void test_explicit_zero_is_kept() {
  const spmv::MtxData mtx = parse_text("zero",
                                       "%%MatrixMarket matrix coordinate real general\n"
                                       "1 1 1\n"
                                       "1 1 0.0\n");
  const spmv::CsrMatrix matrix = spmv::to_csr(mtx);
  EXPECT(matrix.nnz == 1);
  EXPECT(matrix.values[0] == 0.0);
}

void test_hermitian_real() {
  const spmv::MtxData mtx = parse_text("herm",
                                       "%%MatrixMarket matrix coordinate real hermitian\n"
                                       "2 2 2\n"
                                       "1 1 4.0\n"
                                       "2 1 5.0\n");
  const spmv::CsrMatrix matrix = spmv::to_csr(mtx);
  EXPECT(matrix.nnz == 3);
  const std::vector<double> y = multiply(matrix, {1, 2});
  EXPECT_CLOSE(y[0], 4 + 10);
  EXPECT_CLOSE(y[1], 5);
}

void test_rejections() {
  expect_error("complex", [] {
    parse_text("complex",
               "%%MatrixMarket matrix coordinate complex general\n"
               "1 1 1\n"
               "1 1 1.0 2.0\n");
  });
  expect_error("array", [] {
    parse_text("array",
               "%%MatrixMarket matrix array real general\n"
               "1 1\n"
               "1.0\n");
  });
  expect_error("range", [] {
    parse_text("range",
               "%%MatrixMarket matrix coordinate real general\n"
               "2 2 1\n"
               "3 1 1.0\n");
  });
  expect_error("truncated", [] {
    parse_text("truncated",
               "%%MatrixMarket matrix coordinate real general\n"
               "2 2 2\n"
               "1 1 1.0\n");
  });
  expect_error("skew diagonal", [] {
    parse_text("skewdiag",
               "%%MatrixMarket matrix coordinate real skew-symmetric\n"
               "1 1 1\n"
               "1 1 1.0\n");
  });
  expect_error("missing", [] { spmv::read_matrix_market(fixture("does_not_exist.mtx")); });
}

void test_dense() {
  const spmv::DenseCost small = spmv::dense_cost(4);
  EXPECT(small.flops == 32.0);
  EXPECT(small.bytes == 224.0);
  const spmv::DenseMatrix matrix = spmv::make_dense_ones(4);
  std::vector<double> x(4, 1.0);
  std::vector<double> y(4, 0.0);
  spmv::dense_matvec(matrix.a.data(), x.data(), y.data(), 4);
  for (double value : y) {
    EXPECT_CLOSE(value, 4.0);
  }
  const spmv::DenseCost streamed = spmv::dense_cost(4096);
  EXPECT(streamed.ai > 0.24);
  EXPECT(streamed.ai < 0.25);
}

void test_benchmark_formula() {
  const spmv::CsrMatrix matrix = load_fixture("tiny.mtx");
  spmv::BenchConfig config;
  config.warmup_batches = 0;
  config.min_samples = 3;
  config.max_samples = 5;
  config.min_seconds = 0.05;
  config.target_sample_seconds = 0.01;

  const spmv::BenchResult result = spmv::run_benchmark(matrix, config);
  EXPECT(result.samples >= 3);
  EXPECT(result.samples <= 5);
  EXPECT(result.batch >= 1);
  EXPECT(result.median_s > 0.0);
  EXPECT(result.min_s <= result.median_s);
  EXPECT(result.median_s <= result.max_s);
  EXPECT(result.bytes_x_reused == 200);
  EXPECT(result.bytes_x_reloaded == 224);
  EXPECT(result.unique_cols == 3);

  const double gflops = 2.0 * static_cast<double>(matrix.nnz) / result.median_s / 1e9;
  EXPECT_CLOSE(result.gflops, gflops);
  EXPECT_CLOSE(result.ai_x_reused, 12.0 / 200.0);
  EXPECT_CLOSE(result.ai_x_reloaded, 12.0 / 224.0);
}

// The OpenMP kernel sums each row in the same order as the serial one,
// so the results must match exactly, for any thread count and schedule.
void test_omp_matches_serial() {
  omp_sched_t saved_kind{};
  int saved_chunk = 0;
  omp_get_schedule(&saved_kind, &saved_chunk);
  const int saved_threads = omp_get_max_threads();

  const char* fixtures[] = {"tiny.mtx", "tiny_symmetric.mtx", "tiny_skew.mtx", "tiny_pattern.mtx",
                            "tiny_duplicates.mtx", "tiny_rectangular.mtx", "tiny_integer.mtx"};
  const std::pair<omp_sched_t, int> schedules[] = {
      {omp_sched_static, 0}, {omp_sched_static, 1}, {omp_sched_dynamic, 1}, {omp_sched_dynamic, 2},
      {omp_sched_guided, 0}};

  for (const char* name : fixtures) {
    const spmv::CsrMatrix matrix = load_fixture(name);
    std::vector<double> x(static_cast<std::size_t>(matrix.ncols));
    for (std::size_t j = 0; j < x.size(); ++j) {
      x[j] = 1.0 + 0.25 * static_cast<double>(j % 17);
    }
    const std::vector<double> want = multiply(matrix, x);

    for (const auto& [kind, chunk] : schedules) {
      omp_set_schedule(kind, chunk);
      for (int threads : {1, 2, 3, 8}) {
        omp_set_num_threads(threads);
        std::vector<double> got(static_cast<std::size_t>(matrix.nrows), -1.0);
        spmv::csr_spmv_omp(matrix, x, got);
        if (got != want) {
          fail(std::string("csr_spmv_omp differs from csr_spmv on ") + name + " with " +
               std::to_string(threads) + " threads, schedule " + std::to_string(static_cast<int>(kind)) +
               "," + std::to_string(chunk));
        }
      }
    }
  }

  // Wrong sizes are rejected, as in the serial kernel.
  const spmv::CsrMatrix matrix = load_fixture("tiny.mtx");
  std::vector<double> short_x(static_cast<std::size_t>(matrix.ncols) - 1, 1.0);
  std::vector<double> y(static_cast<std::size_t>(matrix.nrows), 0.0);
  bool threw = false;
  try {
    spmv::csr_spmv_omp(matrix, short_x, y);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT(threw);

  omp_set_schedule(saved_kind, saved_chunk);
  omp_set_num_threads(saved_threads);
}

// Skips until the exercise kernel is written (it throws logic_error until then).
void test_omp_nnz_matches_serial() {
  const int saved_threads = omp_get_max_threads();
  const char* fixtures[] = {"tiny.mtx", "tiny_symmetric.mtx", "tiny_skew.mtx", "tiny_pattern.mtx",
                            "tiny_duplicates.mtx", "tiny_rectangular.mtx", "tiny_integer.mtx"};
  for (const char* name : fixtures) {
    const spmv::CsrMatrix matrix = load_fixture(name);
    std::vector<double> x(static_cast<std::size_t>(matrix.ncols));
    for (std::size_t j = 0; j < x.size(); ++j) {
      x[j] = 1.0 + 0.25 * static_cast<double>(j % 17);
    }
    const std::vector<double> want = multiply(matrix, x);
    // 8 and 13 threads exceed the row count of every fixture: some threads get no rows.
    for (int threads : {1, 2, 3, 4, 8, 13}) {
      omp_set_num_threads(threads);
      std::vector<double> got(static_cast<std::size_t>(matrix.nrows), -1.0);
      try {
        spmv::csr_spmv_omp_nnz(matrix, x, got);
      } catch (const std::logic_error& error) {
        if (std::string(error.what()).find("not implemented") != std::string::npos) {
          std::cout << "SKIP csr_spmv_omp_nnz: not implemented yet (M2 exercise C)\n";
          omp_set_num_threads(saved_threads);
          return;
        }
        throw;
      }
      if (got != want) {
        fail(std::string("csr_spmv_omp_nnz differs from csr_spmv on ") + name + " with " +
             std::to_string(threads) + " threads");
      }
    }
  }
  omp_set_num_threads(saved_threads);
}

void test_static_imbalance() {
  // tiny.mtx row lengths are 2, 1, 2, 1 (nnz 6).
  const spmv::CsrMatrix matrix = load_fixture("tiny.mtx");
  EXPECT_CLOSE(spmv::static_imbalance(matrix, 1), 1.0);
  EXPECT_CLOSE(spmv::static_imbalance(matrix, 2), 1.0);        // {2,1} {2,1}
  EXPECT_CLOSE(spmv::static_imbalance(matrix, 3), 3.0 / 2.0);  // {2,1} {2} {1}
  EXPECT_CLOSE(spmv::static_imbalance(matrix, 4), 2.0 / 1.5);  // one row each
  EXPECT_CLOSE(spmv::static_imbalance(matrix, 8), 2.0 / 0.75); // four threads idle
}

void test_stream_triad_omp() {
  const int64_t n = 1000;
  std::vector<double> b(static_cast<std::size_t>(n));
  std::vector<double> c(static_cast<std::size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    b[static_cast<std::size_t>(i)] = static_cast<double>(i);
    c[static_cast<std::size_t>(i)] = 0.5 * static_cast<double>(i % 7);
  }
  std::vector<double> want(static_cast<std::size_t>(n));
  std::vector<double> got(static_cast<std::size_t>(n), -1.0);
  spmv::stream_triad(want.data(), b.data(), c.data(), n, 3.0);
  spmv::stream_triad_omp(got.data(), b.data(), c.data(), n, 3.0);
  EXPECT(got == want);
}

void test_stream_read() {
  // Small integers sum exactly in any order.
  for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{15}, int64_t{16}, int64_t{17}, int64_t{1000}}) {
    std::vector<double> a(static_cast<std::size_t>(n));
    double want = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      a[static_cast<std::size_t>(i)] = static_cast<double>(i % 13);
      want += static_cast<double>(i % 13);
    }
    EXPECT(spmv::stream_read(a.data(), n) == want);
    for (int threads : {1, 3, 8}) {
      omp_set_num_threads(threads);
      EXPECT(spmv::stream_read_omp(a.data(), n) == want);
    }
  }
}

void test_omp_schedule_string() {
  omp_sched_t saved_kind{};
  int saved_chunk = 0;
  omp_get_schedule(&saved_kind, &saved_chunk);

  omp_set_schedule(omp_sched_static, 0);
  EXPECT(spmv::omp_schedule() == "static");
  omp_set_schedule(omp_sched_dynamic, 64);
  EXPECT(spmv::omp_schedule() == "dynamic,64");
  omp_set_schedule(omp_sched_guided, 8);
  EXPECT(spmv::omp_schedule() == "guided,8");

  omp_set_schedule(saved_kind, saved_chunk);
}

void test_block_stats() {
  // tiny.mtx, 0-based: (0,0) (0,1) (1,1) (2,0) (2,3) (3,3).
  const spmv::CsrMatrix matrix = load_fixture("tiny.mtx");
  const auto check = [&](int r, int c, int64_t nblocks) {
    const spmv::BlockStats stats = spmv::block_stats(matrix, r, c);
    if (stats.nblocks != nblocks) {
      fail("block_stats tiny.mtx " + std::to_string(r) + "x" + std::to_string(c) + ": nblocks " +
           std::to_string(stats.nblocks) + " want " + std::to_string(nblocks));
    }
    EXPECT_CLOSE(stats.fill_ratio, static_cast<double>(nblocks * r * c) / 6.0);
  };
  check(1, 1, 6);
  check(1, 2, 5);  // rows: {bj0} {bj0} {bj0, bj1} {bj1}
  check(2, 1, 4);  // block rows: {0, 1} {0, 3}
  check(2, 2, 3);  // {bj0} {bj0, bj1}
  check(3, 3, 3);  // rows 0-2 touch bj 0 and 1; row 3 touches bj 1

  // 2x3 matrix, entries (0,0) (0,2) (1,1): one 3x3 block hangs over both edges.
  const spmv::CsrMatrix rect = load_fixture("tiny_rectangular.mtx");
  EXPECT(spmv::block_stats(rect, 3, 3).nblocks == 1);
  EXPECT_CLOSE(spmv::block_stats(rect, 3, 3).fill_ratio, 3.0);

  // Traffic: 2x2 on tiny.mtx has 3 blocks, nb_rows 2, all 2 block columns used.
  const spmv::TrafficEstimate t = spmv::estimate_traffic_bcsr(matrix, 2, 2);
  const double matrix_and_y = 8.0 * 12 + 4.0 * 3 + 8.0 * 3 + 16.0 * 4;
  EXPECT_CLOSE(t.bytes_x_reused, matrix_and_y + 8.0 * 4);
  EXPECT_CLOSE(t.bytes_x_reloaded, matrix_and_y + 8.0 * 3 * 2);
}

// Deterministic random CSR: nrows x ncols, each cell present with probability
// about `density`. Sizes that are not multiples of 2, 3 or 4 test the edges.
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

bool not_implemented(const std::logic_error& error) {
  return std::string(error.what()).find("not implemented") != std::string::npos;
}

// Structure of csr_to_bcsr's output, checked against the CSR it came from.
void check_bcsr_structure(const spmv::CsrMatrix& A, const spmv::BcsrMatrix& B, int r, int c,
                          const std::string& label) {
  const auto bad = [&](const std::string& what) { fail("csr_to_bcsr " + label + ": " + what); };
  const int64_t nb_rows = (A.nrows + r - 1) / r;
  const int64_t nb_cols = (A.ncols + c - 1) / c;
  if (B.r != r || B.c != c || B.nrows != A.nrows || B.ncols != A.ncols || B.nnz != A.nnz) {
    return bad("r, c, nrows, ncols or nnz not copied from the input");
  }
  if (B.nb_rows != nb_rows || B.nb_cols != nb_cols) {
    return bad("nb_rows or nb_cols is not ceil(nrows / r), ceil(ncols / c)");
  }
  if (B.nblocks != spmv::block_stats(A, r, c).nblocks) {
    return bad("nblocks " + std::to_string(B.nblocks) + " differs from block_stats");
  }
  if (B.block_row_ptr.size() != static_cast<std::size_t>(nb_rows + 1) || B.block_row_ptr.front() != 0 ||
      B.block_row_ptr.back() != B.nblocks) {
    return bad("block_row_ptr must have nb_rows + 1 entries, from 0 to nblocks");
  }
  if (B.block_col.size() != static_cast<std::size_t>(B.nblocks) ||
      B.values.size() != static_cast<std::size_t>(B.nblocks * r * c)) {
    return bad("block_col must have nblocks entries and values nblocks * r * c");
  }
  for (int64_t bi = 0; bi < nb_rows; ++bi) {
    for (int64_t k = B.block_row_ptr[bi]; k < B.block_row_ptr[bi + 1]; ++k) {
      if (B.block_col[k] < 0 || B.block_col[k] >= nb_cols) {
        return bad("block_col out of range in block row " + std::to_string(bi));
      }
      if (k > B.block_row_ptr[bi] && B.block_col[k] <= B.block_col[k - 1]) {
        return bad("block_col not strictly increasing in block row " + std::to_string(bi));
      }
    }
  }
  // Every CSR entry sits in its cell; every other cell is zero.
  std::vector<char> used(B.values.size(), 0);
  for (int64_t i = 0; i < A.nrows; ++i) {
    const int64_t bi = i / r;
    for (int64_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
      const int32_t bj = A.col_idx[k] / c;
      const auto begin = B.block_col.begin() + B.block_row_ptr[bi];
      const auto end = B.block_col.begin() + B.block_row_ptr[bi + 1];
      const auto it = std::lower_bound(begin, end, bj);
      if (it == end || *it != bj) {
        return bad("entry (" + std::to_string(i) + ", " + std::to_string(A.col_idx[k]) + ") has no block");
      }
      const auto cell = static_cast<std::size_t>((it - B.block_col.begin()) * r * c + (i % r) * c +
                                                 A.col_idx[k] % c);
      if (B.values[cell] != A.values[k]) {
        return bad("entry (" + std::to_string(i) + ", " + std::to_string(A.col_idx[k]) +
                   ") is not at values[k*r*c + i*c + j]");
      }
      used[cell] = 1;
    }
  }
  for (std::size_t cell = 0; cell < B.values.size(); ++cell) {
    if (used[cell] == 0 && B.values[cell] != 0.0) {
      return bad("fill cell " + std::to_string(cell) + " is not zero");
    }
  }
}

// Exercises A, B, C. Each part prints SKIP until it is written.
void test_bcsr() {
  omp_sched_t saved_kind{};
  int saved_chunk = 0;
  omp_get_schedule(&saved_kind, &saved_chunk);
  const int saved_threads = omp_get_max_threads();

  std::vector<std::pair<std::string, spmv::CsrMatrix>> matrices;
  for (const char* name : {"tiny.mtx", "tiny_symmetric.mtx", "tiny_skew.mtx", "tiny_pattern.mtx",
                           "tiny_duplicates.mtx", "tiny_rectangular.mtx", "tiny_integer.mtx"}) {
    matrices.emplace_back(name, load_fixture(name));
  }
  matrices.emplace_back("random 37x29", random_csr(37, 29, 0.15, 1));
  matrices.emplace_back("random 50x50 dense", random_csr(50, 50, 0.9, 2));
  matrices.emplace_back("random 13x1", random_csr(13, 1, 0.5, 3));
  matrices.emplace_back("random 1x41", random_csr(1, 41, 0.3, 4));
  matrices.emplace_back("random 23x23 empty", random_csr(23, 23, 0.0, 5));

  bool convert_ok = true;
  bool generic_ok = true;
  bool unrolled_ok = true;
  for (const auto& [name, A] : matrices) {
    std::vector<double> x(static_cast<std::size_t>(A.ncols));
    for (std::size_t j = 0; j < x.size(); ++j) {
      x[j] = 1.0 + 0.25 * static_cast<double>(j % 17);
    }
    const std::vector<double> want = multiply(A, x);
    // Error scale per row: sum |a_ij * x_j| (see run_bcsr_benchmark).
    std::vector<double> row_scale(static_cast<std::size_t>(A.nrows), 1.0);
    for (int64_t i = 0; i < A.nrows; ++i) {
      for (int64_t e = A.row_ptr[i]; e < A.row_ptr[i + 1]; ++e) {
        row_scale[static_cast<std::size_t>(i)] += std::abs(A.values[e] * x[static_cast<std::size_t>(A.col_idx[e])]);
      }
    }

    for (const spmv::BlockSize& size : spmv::unrolled_block_sizes()) {
      const std::string label = name + " " + std::to_string(size.r) + "x" + std::to_string(size.c);
      if (!convert_ok) {
        break;
      }
      spmv::BcsrMatrix B;
      try {
        B = spmv::csr_to_bcsr(A, size.r, size.c);
      } catch (const std::logic_error& error) {
        if (!not_implemented(error)) {
          throw;
        }
        std::cout << "SKIP csr_to_bcsr and the BCSR kernels: not implemented yet (M3 exercise A)\n";
        convert_ok = false;
        break;
      }
      check_bcsr_structure(A, B, size.r, size.c, label);

      // Padded x: real entries, then 7s that only ever meet fill zeros.
      std::vector<double> xp(static_cast<std::size_t>(spmv::padded_x_size(B)), 7.0);
      std::copy(x.begin(), x.end(), xp.begin());

      const auto run = [&](auto kernel, bool& ok, const char* kernel_name, const char* exercise) {
        const std::pair<omp_sched_t, int> schedules[] = {{omp_sched_static, 0}, {omp_sched_dynamic, 1}};
        for (const auto& [kind, chunk] : schedules) {
          omp_set_schedule(kind, chunk);
          for (int threads : {1, 3, 8}) {
            omp_set_num_threads(threads);
            std::vector<double> got(static_cast<std::size_t>(spmv::padded_y_size(B)), -1.0);
            try {
              kernel(B, xp, got);
            } catch (const std::logic_error& error) {
              if (!not_implemented(error)) {
                throw;
              }
              std::cout << "SKIP " << kernel_name << ": not implemented yet (M3 exercise " << exercise << ")\n";
              ok = false;
              return;
            }
            for (std::size_t i = 0; i < got.size(); ++i) {
              const double expected = i < want.size() ? want[i] : 0.0;
              const double scale = i < row_scale.size() ? row_scale[i] : 1.0;
              if (!(std::abs(got[i] - expected) <= 1e-12 * scale)) {
                fail(std::string(kernel_name) + " " + label + " with " + std::to_string(threads) +
                     " threads: y[" + std::to_string(i) + "] = " + std::to_string(got[i]) + ", want " +
                     std::to_string(expected) + (i < want.size() ? "" : " (padding row)"));
                return;
              }
            }
          }
        }
      };
      if (generic_ok) {
        run(spmv::bcsr_spmv, generic_ok, "bcsr_spmv", "B");
      }
      if (unrolled_ok) {
        run(spmv::bcsr_spmv_unrolled, unrolled_ok, "bcsr_spmv_unrolled", "C");
      }
    }
  }

  omp_set_schedule(saved_kind, saved_chunk);
  omp_set_num_threads(saved_threads);
}

void test_dist_helpers() {
  // block_range: 10 items in 3 pieces -> 4, 3, 3; pieces tile [0, n).
  EXPECT(spmv::block_range(10, 3, 0).begin == 0 && spmv::block_range(10, 3, 0).end == 4);
  EXPECT(spmv::block_range(10, 3, 1).begin == 4 && spmv::block_range(10, 3, 1).end == 7);
  EXPECT(spmv::block_range(10, 3, 2).begin == 7 && spmv::block_range(10, 3, 2).end == 10);
  EXPECT(spmv::block_range(2, 4, 3).size() == 0);  // more pieces than items
  for (int parts : {1, 2, 3, 7}) {
    int64_t next = 0;
    for (int i = 0; i < parts; ++i) {
      const spmv::Range r = spmv::block_range(5, parts, i);
      EXPECT(r.begin == next);
      next = r.end;
    }
    EXPECT(next == 5);
  }

  // grid_shape: pr <= pc, as square as possible.
  EXPECT(spmv::grid_shape(1).pr == 1 && spmv::grid_shape(1).pc == 1);
  EXPECT(spmv::grid_shape(2).pr == 1 && spmv::grid_shape(2).pc == 2);
  EXPECT(spmv::grid_shape(4).pr == 2 && spmv::grid_shape(4).pc == 2);
  EXPECT(spmv::grid_shape(6).pr == 2 && spmv::grid_shape(6).pc == 3);
  EXPECT(spmv::grid_shape(8).pr == 2 && spmv::grid_shape(8).pc == 4);
  EXPECT(spmv::grid_shape(9).pr == 3 && spmv::grid_shape(9).pc == 3);

  // extract_block on tiny.mtx (0-based): (0,0)=1 (0,1)=2 (1,1)=3 (2,0)=4 (2,3)=5 (3,3)=6.
  const spmv::CsrMatrix A = load_fixture("tiny.mtx");
  const spmv::CsrMatrix B = spmv::extract_block(A, {2, 4}, {2, 4});  // rows 2-3, cols 2-3
  EXPECT(B.nrows == 2 && B.ncols == 2 && B.nnz == 2);
  EXPECT((B.row_ptr == std::vector<int64_t>{0, 1, 2}));
  EXPECT((B.col_idx == std::vector<int32_t>{1, 1}));  // column 3 -> local 1
  EXPECT((B.values == std::vector<double>{5.0, 6.0}));
  // The four quadrants hold every entry once.
  int64_t total = 0;
  for (spmv::Range rows : {spmv::Range{0, 2}, spmv::Range{2, 4}}) {
    for (spmv::Range cols : {spmv::Range{0, 2}, spmv::Range{2, 4}}) {
      total += spmv::extract_block(A, rows, cols).nnz;
    }
  }
  EXPECT(total == A.nnz);
}

// 2D grid Laplacian side x side (5-point stencil): bandwidth `side` in natural order.
spmv::CsrMatrix grid_laplacian(int side) {
  spmv::CsrMatrix A;
  const int64_t n = static_cast<int64_t>(side) * side;
  A.nrows = n;
  A.ncols = n;
  A.row_ptr.push_back(0);
  for (int64_t v = 0; v < n; ++v) {
    const int64_t r = v / side;
    const int64_t c = v % side;
    for (int64_t u : {v - side, v - 1, v, v + 1, v + side}) {
      const bool ok = u >= 0 && u < n && (u == v - 1 ? c > 0 : true) && (u == v + 1 ? c < side - 1 : true) &&
                      (u == v - side ? r > 0 : true);
      if (ok) {
        A.col_idx.push_back(static_cast<int32_t>(u));
        A.values.push_back(u == v ? 4.0 : -1.0);
      }
    }
    A.row_ptr.push_back(static_cast<int64_t>(A.col_idx.size()));
  }
  A.nnz = static_cast<int64_t>(A.col_idx.size());
  return A;
}

void test_reorder_helpers() {
  // owner_of inverts block_range.
  for (int64_t n : {1, 5, 10, 17}) {
    for (int p : {1, 2, 3, 4, 7, 20}) {
      for (int r = 0; r < p; ++r) {
        const spmv::Range range = spmv::block_range(n, p, r);
        for (int64_t j = range.begin; j < range.end; ++j) {
          if (spmv::owner_of(j, n, p) != r) {
            fail("owner_of(" + std::to_string(j) + ", " + std::to_string(n) + ", " + std::to_string(p) + ")");
          }
        }
      }
    }
  }

  // tiny.mtx (0-based): (0,0) (0,1) (1,1) (2,0) (2,3) (3,3). Edges 0-1, 0-2, 2-3.
  const spmv::CsrMatrix A = load_fixture("tiny.mtx");
  const spmv::Graph g = spmv::symmetric_graph(A);
  EXPECT((g.ptr == std::vector<int64_t>{0, 2, 3, 5, 6}));
  EXPECT((g.adj == std::vector<int32_t>{1, 2, 0, 0, 3, 2}));
  EXPECT_CLOSE(spmv::off_block_fraction(A, 2), 1.0 / 6.0);  // only (2,0) crosses
  EXPECT((spmv::halo_counts(A, 2) == std::vector<int64_t>{0, 1}));
  EXPECT(spmv::bandwidth(A) == 2);

  // Permuting both sides: (P A P^T)(P x) = P (A x), for a random order.
  const std::vector<int32_t> order = spmv::random_order(A.nrows, 7);
  EXPECT(spmv::is_permutation(order, A.nrows));
  const spmv::CsrMatrix B = spmv::permute_symmetric(A, order);
  std::vector<double> x(4), px(4);
  for (int i = 0; i < 4; ++i) {
    x[static_cast<std::size_t>(i)] = 1.0 + i;
  }
  for (int i = 0; i < 4; ++i) {
    px[static_cast<std::size_t>(i)] = x[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])];
  }
  const std::vector<double> y = multiply(A, x);
  const std::vector<double> py = multiply(B, px);
  for (int i = 0; i < 4; ++i) {
    EXPECT_CLOSE(py[static_cast<std::size_t>(i)], y[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])]);
  }
  EXPECT(!spmv::is_permutation({0, 0, 1, 2}, 4));
}

// M5 exercise A. Skips until rcm_order is written.
void test_rcm() {
  const int side = 12;
  const spmv::CsrMatrix grid = grid_laplacian(side);
  const spmv::CsrMatrix shuffled = spmv::permute_symmetric(grid, spmv::random_order(grid.nrows, 3));
  std::vector<int32_t> order;
  try {
    order = spmv::rcm_order(spmv::symmetric_graph(shuffled));
  } catch (const std::logic_error& error) {
    if (std::string(error.what()).find("not implemented") == std::string::npos) {
      throw;
    }
    std::cout << "SKIP rcm_order: not implemented yet (M5 exercise A)\n";
    return;
  }
  if (!spmv::is_permutation(order, shuffled.nrows)) {
    fail("rcm_order: result is not a permutation of 0 .. n-1");
    return;
  }
  // A shuffled 12x12 grid has bandwidth near n; RCM should bring it back near side.
  const int64_t band = spmv::bandwidth(spmv::permute_symmetric(shuffled, order));
  if (band > 2 * side) {
    fail("rcm_order: bandwidth of a shuffled 12x12 grid after RCM is " + std::to_string(band) +
         ", want <= 24 (shuffled: " + std::to_string(spmv::bandwidth(shuffled)) + ")");
  }

  // Several components and an isolated vertex: every vertex must still appear once.
  spmv::CsrMatrix parts;
  parts.nrows = 7;
  parts.ncols = 7;
  parts.row_ptr = {0, 2, 4, 5, 7, 9, 10, 11};  // {0,1} {2} {3,4} {5} {6}, plus diagonals
  parts.col_idx = {0, 1, 0, 1, 2, 3, 4, 3, 4, 5, 6};
  parts.values.assign(parts.col_idx.size(), 1.0);
  parts.nnz = static_cast<int64_t>(parts.col_idx.size());
  if (!spmv::is_permutation(spmv::rcm_order(spmv::symmetric_graph(parts)), 7)) {
    fail("rcm_order: misses or repeats vertices when the graph has several components");
  }
  // Empty graph.
  if (!spmv::rcm_order(spmv::symmetric_graph(spmv::CsrMatrix{0, 0, 0, {0}, {}, {}})).empty()) {
    fail("rcm_order: an empty graph must give an empty order");
  }
}

// Runs f; returns false and prints SKIP if f throws "not implemented".
template <typename F>
bool written(const char* name, const char* exercise, F f) {
  try {
    f();
  } catch (const std::logic_error& error) {
    if (std::string(error.what()).find("not implemented") == std::string::npos) {
      throw;
    }
    std::cout << "SKIP " << name << ": not implemented yet (" << exercise << ")\n";
    return false;
  }
  return true;
}

// M5 exercise C. Skips until degree_order is written.
void test_degree() {
  // tiny.mtx: edges 0-1, 0-2, 2-3, so degrees 2, 1, 2, 1.
  const spmv::Graph g = spmv::symmetric_graph(load_fixture("tiny.mtx"));
  std::vector<int32_t> order;
  if (!written("degree_order", "M5 exercise C", [&] { order = spmv::degree_order(g); })) {
    return;
  }
  if (order != std::vector<int32_t>{0, 2, 1, 3}) {
    fail("degree_order(tiny): want 0 2 1 3 (decreasing degree, ties by index)");
  }
  if (!spmv::degree_order(spmv::symmetric_graph(spmv::CsrMatrix{0, 0, 0, {0}, {}, {}})).empty()) {
    fail("degree_order: an empty graph must give an empty order");
  }
}

// M5 exercise D. Skips without METIS or until gp_order is written.
void test_gp() {
  if (!spmv::have_metis()) {
    std::cout << "SKIP gp_order: built without METIS (M5 exercise D)\n";
    return;
  }
  const int side = 12;
  const spmv::CsrMatrix shuffled = spmv::permute_symmetric(grid_laplacian(side), spmv::random_order(144, 3));
  const spmv::Graph g = spmv::symmetric_graph(shuffled);
  std::vector<int32_t> order;
  if (!written("gp_order", "M5 exercise D", [&] { order = spmv::gp_order(g, 4); })) {
    return;
  }
  if (!spmv::is_permutation(order, shuffled.nrows)) {
    fail("gp_order: result is not a permutation of 0 .. n-1");
    return;
  }
  // A good 4-way cut of a 12x12 grid cuts about 24 edges: 48 of 672 entries (0.07). Shuffled: about 0.6.
  const double off = spmv::off_block_fraction(spmv::permute_symmetric(shuffled, order), 4);
  if (off > 0.2) {
    fail("gp_order: off_block_fraction of a shuffled 12x12 grid with 4 parts is " + std::to_string(off) +
         ", want <= 0.2 (shuffled: " + std::to_string(spmv::off_block_fraction(shuffled, 4)) + ")");
  }
  std::vector<int32_t> identity(144);
  for (int32_t i = 0; i < 144; ++i) {
    identity[static_cast<std::size_t>(i)] = i;
  }
  if (spmv::gp_order(g, 1) != identity) {
    fail("gp_order: nparts = 1 must return the identity");
  }
}

// M5 exercise E (optional). Skips until gray_order is written.
void test_gray() {
  // 6x6, columns 0..5 fall in segments 0, 10, 21, 32, 42, 53.
  // Rows: {5} {0} {0,1} {1} {5} {2,3}.
  spmv::CsrMatrix A;
  A.nrows = 6;
  A.ncols = 6;
  A.row_ptr = {0, 1, 2, 4, 5, 6, 8};
  A.col_idx = {5, 0, 0, 1, 1, 5, 2, 3};
  A.values.assign(A.col_idx.size(), 1.0);
  A.nnz = static_cast<int64_t>(A.col_idx.size());
  std::vector<int32_t> order;
  if (!written("gray_order", "M5 exercise E", [&] { order = spmv::gray_order(A); })) {
    return;
  }
  // Signatures 1<<53, 1, 1|1<<10, 1<<10, 1<<53, 1<<21|1<<32; inverse Gray codes
  // put {0} first, then {0,1} before {1} (Gray neighbors), rows 0 and 4 tie.
  if (order != std::vector<int32_t>{1, 2, 3, 5, 0, 4}) {
    fail("gray_order: want 1 2 3 5 0 4 (see the comment in test_gray)");
  }
}

}  // namespace

int main() {
  test_tiny();
  test_symmetric();
  test_upper_triangle();
  test_skew();
  test_skew_zero_diagonal_is_dropped();
  test_pattern();
  test_duplicates();
  test_rectangular();
  test_integer_and_fortran_exponent();
  test_explicit_zero_is_kept();
  test_hermitian_real();
  test_rejections();
  test_dense();
  test_benchmark_formula();
  test_omp_matches_serial();
  test_omp_schedule_string();
  test_static_imbalance();
  test_omp_nnz_matches_serial();
  test_stream_triad_omp();
  test_stream_read();
  test_block_stats();
  test_dist_helpers();
  test_reorder_helpers();
  test_rcm();
  test_degree();
  test_gp();
  test_gray();
  test_bcsr();

  if (g_failed != 0) {
    std::cerr << g_failed << " check(s) failed\n";
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
