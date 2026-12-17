#include "benchmark.hpp"
#include "check.hpp"
#include "dense.hpp"
#include "mm_io.hpp"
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

  if (g_failed != 0) {
    std::cerr << g_failed << " check(s) failed\n";
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
