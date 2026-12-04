// Copyright © 2026 Apple Inc.
//
// Sealed Metal pipelines. Each case runs in its own process, because the mode
// must be set before the first GPU kernel (tests/CMakeLists.txt chains them):
//
//   record <recording.json>       record the workload in report mode
//   build <recording.json> <dir>  build the pack and the archive (metal-tt)
//   enforce <dir>                 run the workload sealed: no miss, same
//                                 values, no compiler service; new code fails
//   enforce-empty                 no shipped code: the first kernel fails
//   report                        no shipped code: misses run and are counted
//   late                          setting the mode after a kernel fails
//
// Exit 77 skips a case (no macOS 15, no metal-tt, an unsupported GPU).

#include <sys/sysctl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "mlx/backend/common/sealed_pipelines.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/mlx.h"

using namespace mlx::core;
namespace mm = mlx::core::metal;

namespace {

constexpr int kSkip = 77;

void require(bool value, const std::string& what) {
  if (!value) {
    throw std::runtime_error(what);
  }
}

std::string read_text(const std::string& path) {
  std::ifstream f(path);
  require(f.good(), "cannot read " + path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

bool contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

std::string run_output(const std::string& cmd) {
  std::string out;
  if (FILE* p = popen(cmd.c_str(), "r")) {
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), p)) > 0) {
      out.append(buf, n);
    }
    pclose(p);
  }
  return out;
}

std::string macos_major() {
  char version[64] = {0};
  size_t size = sizeof(version);
  sysctlbyname("kern.osproductversion", version, &size, nullptr, 0);
  std::string v(version);
  return v.substr(0, v.find('.')) + ".0";
}

std::vector<array> workload(StreamOrDevice s) {
  auto a = astype(reshape(arange(64 * 64, s), {64, 64}, s), float32, s);
  a = divide(a, array(4096.0f), s);
  auto m = matmul(a, transpose(a, s), s);
  auto g = take(m, array({3, 1, 4, 1, 5}, int32), 0, s);
  auto row = reshape(g, {-1}, s);
  auto f = compile([](const std::vector<array>& x) {
    return std::vector<array>{add(multiply(exp(x[0]), array(2.0f)), x[0])};
  });
  auto h = f({row})[0];
  return {m, g, h};
}

array add_one(const array& x, StreamOrDevice s) {
  static auto kernel = fast::metal_kernel(
      "sealed_test_add_one",
      {"inp"},
      {"out"},
      "uint e = thread_position_in_grid.x; out[e] = inp[e] + 1.0f;");
  int n = static_cast<int>(x.size());
  return kernel(
      {x},
      {x.shape()},
      {x.dtype()},
      {n, 1, 1},
      {32, 1, 1},
      {},
      {},
      false,
      s)[0];
}

void check_workload() {
  auto gpu_out = workload(Device::gpu);
  auto gpu_k = add_one(gpu_out[2], Device::gpu);
  gpu_out.push_back(gpu_k);
  eval(gpu_out);
  auto cpu_out = workload(Device::cpu);
  cpu_out.push_back(add(cpu_out[2], array(1.0f), Device::cpu));
  eval(cpu_out);
  for (size_t i = 0; i < gpu_out.size(); ++i) {
    require(
        allclose(gpu_out[i], cpu_out[i], 2e-3, 2e-3).item<bool>(),
        "GPU and CPU results differ at output " + std::to_string(i));
  }
}

bool compiler_service_started() {
  auto out = run_output(
      "launchctl print pid/" + std::to_string(getpid()) + " 2>/dev/null");
  return contains(out, "com.apple.MTLCompilerService");
}

int case_record(const std::string& path) {
  mm::set_sealed_pipelines(mm::SealedPipelines::report, {});
  mm::start_pipeline_recording();
  check_workload();
  auto json = mm::stop_pipeline_recording();
  require(contains(json, "\"schema\": \"mlx-metal-pipelines/1\""), "schema");
  // Matmul uses function constants; the custom kernel is a generated source.
  require(contains(json, "\"constants\": [{\"index\""), "no constants");
  require(contains(json, "sealed_test_add_one"), "no custom kernel");
  auto report = mm::sealed_pipelines_report();
  require(report.archive_misses > 0, "report mode counted no miss");
  std::ofstream(path) << json;
  return 0;
}

int case_build(const std::string& recording, const std::string& dir) {
  if (run_output("xcrun -sdk macosx -f metal-tt 2>/dev/null").empty()) {
    std::cout << "metal-tt is not available\n";
    return kSkip;
  }
  auto arch = mm::device(Device::gpu).get_architecture();
  auto cmd = std::string("python3 '") + MLX_SOURCE_DIR +
      "/scripts/sealed_pipelines.py' build --metallib '" + MLX_TEST_METALLIB +
      "' --arch " + arch + " --macos-version " + macos_major() + " --out '" +
      dir + "' '" + recording + "'";
  std::cout << cmd << "\n";
  int rc = std::system(cmd.c_str());
  if (rc != 0) {
    // A virtual GPU can report an architecture that metal-tt does not know.
    std::cout << "the build failed for " << arch << "\n";
    return kSkip;
  }
  return 0;
}

int case_enforce(const std::string& dir) {
  auto arch_file = dir + "/manifest.json";
  if (!std::ifstream(arch_file).good()) {
    std::cout << "no build output\n";
    return kSkip;
  }
  auto arch = std::string();
  {
    auto manifest = read_text(arch_file);
    auto pos = manifest.find(".mtlarchive\"");
    require(pos != std::string::npos, "manifest names no archive");
    auto start = manifest.rfind('"', pos - 1) + 1;
    arch = manifest.substr(start, pos - start);
  }
  mm::set_sealed_pipelines(
      mm::SealedPipelines::enforce,
      {dir + "/" + arch + ".mtlarchive"},
      dir + "/kernels.mlxpack");
  require(
      mm::sealed_pipelines() == mm::SealedPipelines::enforce, "mode not set");
  check_workload();
  auto report = mm::sealed_pipelines_report();
  require(report.archive_misses == 0, "a pipeline missed the archive");
  require(report.library_misses == 0, "a library missed the pack");
  require(report.archive_hits > 0, "no archive hit");
  require(!compiler_service_started(), "the compiler service started");

  // Code that was not recorded fails closed. The inputs use only recorded
  // pipelines (arange and the int32 to float32 copy).
  auto recorded_input = [](int n) {
    return astype(arange(n, Device::gpu), float32, Device::gpu);
  };
  auto x = recorded_input(32);
  eval(x);
  bool refused = false;
  try {
    eval(erf(x, Device::gpu));
  } catch (const std::exception& e) {
    refused = contains(e.what(), "Runtime Metal compilation is refused");
  }
  require(refused, "an unrecorded pipeline did not fail closed");

  refused = false;
  try {
    auto kernel = fast::metal_kernel(
        "sealed_test_new_kernel",
        {"inp"},
        {"out"},
        "uint e = thread_position_in_grid.x; out[e] = inp[e] * 3.0f;");
    eval(kernel(
        {x},
        {x.shape()},
        {x.dtype()},
        {32, 1, 1},
        {32, 1, 1},
        {},
        {},
        false,
        Device::gpu)[0]);
  } catch (const std::exception& e) {
    refused = contains(e.what(), "generated library") &&
        contains(e.what(), "Runtime Metal compilation is refused");
  }
  require(refused, "a new custom kernel did not fail closed");
  require(!compiler_service_started(), "the compiler service started");
  return 0;
}

int case_enforce_empty() {
  mm::set_sealed_pipelines(mm::SealedPipelines::enforce, {});
  bool refused = false;
  try {
    eval(add(ones({8}, float32, Device::gpu), array(1.0f), Device::gpu));
  } catch (const std::exception& e) {
    refused = contains(e.what(), "Sealed pipelines");
  }
  require(refused, "the first kernel did not fail closed");
  auto report = mm::sealed_pipelines_report();
  require(report.archive_misses > 0, "the miss was not counted");
  return 0;
}

int case_report() {
  mm::set_sealed_pipelines(mm::SealedPipelines::report, {});
  check_workload();
  auto report = mm::sealed_pipelines_report();
  require(report.mode == mm::SealedPipelines::report, "mode");
  require(report.archive_misses > 0, "no archive miss counted");
  require(report.library_misses > 0, "no library miss counted");
  require(!report.misses.empty(), "no miss listed");
  mlx_metal_sealed_pipelines_counts counts;
  mlx_metal_get_sealed_pipelines_counts(&counts);
  require(counts.archive_misses == report.archive_misses, "C counts");
  return 0;
}

int case_late() {
  eval(add(ones({8}, float32, Device::gpu), array(1.0f), Device::gpu));
  char error[256];
  int rc = mlx_metal_set_sealed_pipelines(
      MLX_METAL_SEALED_PIPELINES_ENFORCE, nullptr, 0, nullptr, error, 256);
  require(rc == -1, "a late call succeeded");
  require(contains(error, "before the first GPU kernel"), error);
  require(mm::sealed_pipelines() == mm::SealedPipelines::off, "mode changed");
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  if (!__builtin_available(macOS 15, *)) {
    std::cout << "sealed pipelines need macOS 15\n";
    return kSkip;
  }
  std::string c = argc > 1 ? argv[1] : "";
  try {
    if (c == "record" && argc == 3) {
      return case_record(argv[2]);
    } else if (c == "build" && argc == 4) {
      return case_build(argv[2], argv[3]);
    } else if (c == "enforce" && argc == 3) {
      return case_enforce(argv[2]);
    } else if (c == "enforce-empty") {
      return case_enforce_empty();
    } else if (c == "report") {
      return case_report();
    } else if (c == "late") {
      return case_late();
    }
    std::cerr << "unknown case\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << "\n";
    return 1;
  }
}
