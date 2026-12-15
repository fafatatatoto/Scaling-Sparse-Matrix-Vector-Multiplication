#pragma once

#include <cstdint>

namespace spmv {

// a[i] = b[i] + scalar * c[i]. STREAM counts 24 bytes per element (two reads
// and one write), without a write-allocate.
inline constexpr int64_t k_stream_bytes_per_element = 24;

void stream_triad(double* a, const double* b, const double* c, int64_t n, double scalar);

// Same triad, split across OpenMP threads with schedule(static).
void stream_triad_omp(double* a, const double* b, const double* c, int64_t n, double scalar);

// Read-only bandwidth: returns the sum of a[0..n). 8 bytes per element, no
// writes. SpMV is almost all reads, so this is its bandwidth roof; the triad
// also writes and undercounts the write-allocate, so it reads low for SpMV.
// Sixteen independent accumulators keep the add latency off the critical path.
inline constexpr int64_t k_read_bytes_per_element = 8;

double stream_read(const double* a, int64_t n);

// Same sum split across OpenMP threads. Thread i reads the block that
// schedule(static) with no chunk would give it, so a parallel first touch
// with schedule(static) puts each page with its reader.
double stream_read_omp(const double* a, int64_t n);

}  // namespace spmv
