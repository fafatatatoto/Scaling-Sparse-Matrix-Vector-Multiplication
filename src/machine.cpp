#include "machine.hpp"

#include "peak.hpp"
#include "stream.hpp"
#include "timed_loop.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <omp.h>
#include <optional>
#include <string>
#include <vector>

namespace spmv {
namespace {

volatile double g_observed = 0;

std::string trim(std::string text) {
  const auto first = text.find_first_not_of(" \t");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = text.find_last_not_of(" \t\r");
  return text.substr(first, last - first + 1);
}

std::string cpu_model() {
  std::ifstream in("/proc/cpuinfo");
  std::string line;
  while (std::getline(in, line)) {
    constexpr const char* k_key = "model name";
    if (line.compare(0, 10, k_key) != 0) {
      continue;
    }
    const auto pos = line.find(':');
    if (pos == std::string::npos) {
      continue;
    }
    return trim(line.substr(pos + 1));
  }
  return "unknown";
}

int64_t parse_cache_size(const std::string& text) {
  std::size_t used = 0;
  const long long value = std::stoll(text, &used);
  while (used < text.size() && std::isspace(static_cast<unsigned char>(text[used]))) {
    ++used;
  }
  int64_t scale = 1;
  if (used < text.size()) {
    const char unit = text[used];
    if (unit == 'K' || unit == 'k') {
      scale = 1024;
    } else if (unit == 'M' || unit == 'm') {
      scale = 1024LL * 1024;
    } else if (unit == 'G' || unit == 'g') {
      scale = 1024LL * 1024 * 1024;
    }
  }
  return static_cast<int64_t>(value) * scale;
}

std::string read_word(const std::filesystem::path& path) {
  std::ifstream in(path);
  std::string text;
  in >> text;
  return text;
}

}  // namespace

std::optional<int64_t> total_cache_bytes(int index, const std::string& cpu_root) {
  namespace fs = std::filesystem;
  std::map<std::string, int64_t> instances;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(cpu_root, ec)) {
    const std::string name = entry.path().filename().string();
    if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
        !std::all_of(name.begin() + 3, name.end(), [](unsigned char ch) { return std::isdigit(ch); })) {
      continue;
    }
    const fs::path dir = entry.path() / "cache" / ("index" + std::to_string(index));
    const std::string size = read_word(dir / "size");
    const std::string shared = read_word(dir / "shared_cpu_list");
    if (size.empty() || shared.empty()) {
      continue;
    }
    instances[shared] = parse_cache_size(size);
  }
  if (instances.empty()) {
    return std::nullopt;
  }
  int64_t total = 0;
  for (const auto& [cpus, bytes] : instances) {
    total += bytes;
  }
  return total;
}

namespace {

int64_t llc_bytes() {
  if (const auto llc = total_cache_bytes(3, "/sys/devices/system/cpu")) {
    return *llc;
  }
  if (const auto l2 = total_cache_bytes(2, "/sys/devices/system/cpu")) {
    return *l2;
  }
  return 8LL * 1024 * 1024;
}

// Each array is at least four times the total last-level cache, so the
// stream runs from DRAM even when every core's cache is in use.
int64_t stream_length(int64_t cache_bytes) {
  int64_t per_array = std::max(cache_bytes * 4, int64_t{32} << 20);
  constexpr int64_t k_cap = int64_t{1} << 30;
  if (per_array > k_cap) {
    per_array = k_cap;
  }
  return per_array / static_cast<int64_t>(sizeof(double));
}

}  // namespace

MachineRoof measure_machine(const BenchConfig& config, bool parallel_stream) {
  MachineRoof roof;
  roof.cpu = cpu_model();
  roof.llc_bytes = llc_bytes();
  roof.peak_isa = peak_isa_name();
  roof.stream_n = stream_length(roof.llc_bytes);

  const double flops = static_cast<double>(peak_flops_per_call());
  const timed::Samples peak = timed::run(config, [] { g_observed = peak_fma_block(); });
  roof.peak_median_s = peak.median_s;
  if (peak.median_s > 0.0) {
    roof.peak_gflops = flops / peak.median_s / 1e9;
  }

  // Uninitialized storage, then filled with the same static split the triad
  // uses, so each page is first touched by the thread that later streams it.
  const int64_t n = roof.stream_n;
  const std::unique_ptr<double[]> a(new double[static_cast<std::size_t>(n)]);
  const std::unique_ptr<double[]> b(new double[static_cast<std::size_t>(n)]);
  const std::unique_ptr<double[]> c(new double[static_cast<std::size_t>(n)]);
  roof.stream_threads = parallel_stream ? omp_get_max_threads() : 1;
#pragma omp parallel for schedule(static) if (parallel_stream)
  for (int64_t i = 0; i < n; ++i) {
    a[i] = 0.0;
    b[i] = 1.0;
    c[i] = 1.1;
  }
  const double scalar = 1.0001;
  const auto triad = parallel_stream ? stream_triad_omp : stream_triad;
  const timed::Samples stream = timed::run(config, [&] {
    triad(a.get(), b.get(), c.get(), n, scalar);
    g_observed = a[0];
  });
  roof.stream_median_s = stream.median_s;
  roof.stream_bytes = static_cast<double>(k_stream_bytes_per_element) * static_cast<double>(roof.stream_n);
  if (stream.median_s > 0.0) {
    roof.stream_gbps = roof.stream_bytes / stream.median_s / 1e9;
  }

  // Read-only roof over b, which was first-touched with the same static split.
  const auto read = parallel_stream ? stream_read_omp : stream_read;
  const timed::Samples read_samples = timed::run(config, [&] { g_observed = read(b.get(), n); });
  roof.read_median_s = read_samples.median_s;
  if (read_samples.median_s > 0.0) {
    roof.read_gbps = static_cast<double>(k_read_bytes_per_element) * static_cast<double>(n) /
                     read_samples.median_s / 1e9;
  }
  return roof;
}

}  // namespace spmv
