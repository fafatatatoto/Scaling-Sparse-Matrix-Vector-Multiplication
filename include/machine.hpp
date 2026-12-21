#pragma once

#include "benchmark.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace spmv {

// Roofs for the roofline.
// peak_gflops is a single-thread register FMA microbenchmark, not a vendor spec.
// stream_gbps is a triad using the STREAM convention of 24 bytes per element.
// With parallel_stream the triad runs on omp_get_max_threads() threads;
// otherwise it is single-threaded. stream_threads records which.
struct MachineRoof {
  std::string cpu;
  int64_t llc_bytes = 0;
  double peak_gflops = 0;
  double stream_gbps = 0;
  int64_t stream_n = 0;
  double stream_bytes = 0;
  const char* peak_isa = "";
  double peak_median_s = 0;
  double stream_median_s = 0;
  int stream_threads = 1;
  double read_gbps = 0;      // read-only sum, 8 bytes per element; same threads and n
  double read_median_s = 0;
};

// Total size of one cache level over the whole machine: the sum over its
// distinct instances, each counted once (an instance is shared by the CPUs in
// its shared_cpu_list). A machine with several L3 slices, such as an AMD EPYC
// with one per core complex, has a total larger than cpu0's slice.
// cpu_root is normally /sys/devices/system/cpu; index is the cacheN directory
// (3 for L3 on x86). Empty if no CPU lists that cache.
std::optional<int64_t> total_cache_bytes(int index, const std::string& cpu_root);

MachineRoof measure_machine(const BenchConfig& config = {}, bool parallel_stream = false);

}  // namespace spmv
