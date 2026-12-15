#include "stream.hpp"

#include <omp.h>

namespace spmv {
namespace {

double sum_range(const double* a, int64_t begin, int64_t end) {
  constexpr int k_lanes = 16;
  double acc[k_lanes] = {};
  int64_t i = begin;
  for (; i + k_lanes <= end; i += k_lanes) {
    for (int j = 0; j < k_lanes; ++j) {
      acc[j] += a[i + j];
    }
  }
  double total = 0.0;
  for (; i < end; ++i) {
    total += a[i];
  }
  for (int j = 0; j < k_lanes; ++j) {
    total += acc[j];
  }
  return total;
}

}  // namespace

void stream_triad(double* a, const double* b, const double* c, int64_t n, double scalar) {
  for (int64_t i = 0; i < n; ++i) {
    a[i] = b[i] + scalar * c[i];
  }
}

double stream_read(const double* a, int64_t n) {
  return sum_range(a, 0, n);
}

double stream_read_omp(const double* a, int64_t n) {
  double total = 0.0;
#pragma omp parallel reduction(+ : total)
  {
    const int64_t t = omp_get_num_threads();
    const int64_t id = omp_get_thread_num();
    const int64_t q = n / t;
    const int64_t r = n % t;
    const int64_t begin = id * q + (id < r ? id : r);
    const int64_t end = begin + q + (id < r ? 1 : 0);
    total += sum_range(a, begin, end);
  }
  return total;
}

void stream_triad_omp(double* a, const double* b, const double* c, int64_t n, double scalar) {
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    a[i] = b[i] + scalar * c[i];
  }
}

}  // namespace spmv
