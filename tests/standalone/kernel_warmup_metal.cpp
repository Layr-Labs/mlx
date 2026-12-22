// Copyright © 2026 Eigen Labs.
// Kernel recordings and warm-ups, one case in each process: a process compiles
// a kernel once.
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include "mlx/backend/metal/kernel_warmup.h"
#include "mlx/mlx.h"

extern char** environ;

using namespace mlx::core;
using Stats = mlx_metal_kernel_warmup_stats;

namespace {

// The custom kernels of the recording. It also has the kernels of `add`, from
// their source or from the default library.
constexpr int kSources = 3;

void require(bool value, const std::string& what) {
  if (!value) {
    throw std::runtime_error(what);
  }
}

// Throws when a kernel gives another result than its own source would.
void run_kernels() {
  for (int factor = 1; factor <= kSources; factor++) {
    auto kernel = fast::metal_kernel(
        "warm_scale_" + std::to_string(factor),
        {"x"},
        {"y"},
        "uint i = thread_position_in_grid.x; y[i] = x[i] * " +
            std::to_string(factor) + ".0f + 0.5f;");
    auto x = array({1.0f, 2.0f, 3.0f});
    auto y = kernel(
        {x},
        {x.shape()},
        {float32},
        {3, 1, 1},
        {3, 1, 1},
        {},
        std::nullopt,
        false,
        Device::gpu)[0];
    auto z = add(y, x, Device::gpu);
    eval(z);
    for (int i = 0; i < 3; i++) {
      const float value = static_cast<float>(i + 1);
      require(
          z.data<float>()[i] == value * factor + 0.5f + value,
          "kernel " + std::to_string(factor) + " gave a wrong result");
    }
  }
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  require(in.good(), "cannot read the recording");
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// The kernels of run_kernels, recorded in a process of their own.
std::string record(const char* self) {
  const auto path = (std::filesystem::temp_directory_path() /
                     ("mlx-kernels-" + std::to_string(getpid()) + ".jsonl"))
                        .string();
  std::vector<std::string> arguments = {self, "record", path};
  std::vector<char*> argv;
  for (auto& argument : arguments) {
    argv.push_back(argument.data());
  }
  argv.push_back(nullptr);
  pid_t pid;
  int status = -1;
  require(
      posix_spawn(&pid, self, nullptr, nullptr, argv.data(), environ) == 0 &&
          waitpid(pid, &status, 0) == pid && status == 0,
      "the recording process failed");
  auto list = read_file(path);
  std::filesystem::remove(path);
  return list;
}

void replace(std::string& text, const std::string& from, const std::string& to) {
  size_t count = 0;
  for (size_t at = 0; (at = text.find(from, at)) != std::string::npos;
       at += to.size()) {
    text.replace(at, from.size(), to);
    count++;
  }
  require(count > 0, "the recording does not contain " + from);
}

void warm(const std::string& list, int threads = 0) {
  char error[1024] = "";
  require(
      mlx_metal_warm_kernels(
          list.data(), list.size(), threads, error, sizeof(error)) == 0,
      error);
}

void wait_until_idle() {
  require(mlx_metal_wait_for_kernel_warmup() == 0, "the wait failed");
}

Stats finish() {
  Stats stats;
  require(mlx_metal_finish_kernel_warmup(&stats) == 0, "no warm-up is active");
  return stats;
}

std::string refusal(const std::string& list) {
  char error[1024] = "";
  require(
      mlx_metal_warm_kernels(
          list.data(), list.size(), 0, error, sizeof(error)) == -1,
      "a bad list was accepted");
  return error;
}

void run_case(const std::string& name, const char* self) {
  if (name == "used") {
    // Every compile of a second process comes from the warm-up, once.
    warm(record(self));
    wait_until_idle();
    run_kernels();
    const auto stats = finish();
    require(
        stats.libraries >= kSources &&
            stats.libraries_used == stats.libraries &&
            stats.libraries_missed == 0,
        "a listed library was compiled again");
    require(
        stats.pipelines > kSources && stats.pipelines_used == stats.pipelines &&
            stats.pipelines_missed == 0,
        "a listed pipeline was compiled again");
    require(stats.wait_seconds == 0, "a finished compile was waited for");
    require(mlx_metal_finish_kernel_warmup(nullptr) == -1, "finished twice");
    wait_until_idle();
  } else if (name == "early") {
    // Requests that arrive while the only worker still compiles.
    warm(record(self), 1);
    run_kernels();
    const auto stats = finish();
    require(
        stats.libraries_used + stats.libraries_missed == stats.libraries,
        "a library request was not counted");
    run_kernels();
  } else if (name == "stopped") {
    warm(record(self), 1);
    finish();
    run_kernels();
  } else if (name == "other-source") {
    // The same names, other text: the running code's own source is compiled.
    auto list = record(self);
    replace(list, ".0f + 0.5f", ".0f + 9.5f");
    warm(list);
    wait_until_idle();
    run_kernels();
    const auto stats = finish();
    require(
        stats.libraries_used == stats.libraries - kSources &&
            stats.libraries_missed == kSources,
        "a library with another source was used");
  } else if (name == "other-options") {
    auto list = record(self);
    replace(list, "\"options\":0", "\"options\":2");
    warm(list);
    wait_until_idle();
    run_kernels();
    require(
        finish().libraries_used == 0,
        "a library with other compile options was used");
  } else if (name == "other-function") {
    // A name the code asks for, compiled from another function.
    auto list = record(self);
    replace(
        list,
        "\"function\":\"custom_kernel_warm_scale_1_",
        "\"function\":\"custom_kernel_warm_scale_2_");
    warm(list);
    wait_until_idle();
    run_kernels();
    require(
        finish().pipelines_missed == 1,
        "a pipeline of another function was used");
  } else if (name == "broken-source") {
    // Metal refuses the listed text: only that entry is lost.
    auto list = record(self);
    replace(list, "x[i] * 2.0f", "x[i] * )");
    warm(list);
    wait_until_idle();
    run_kernels();
    const auto stats = finish();
    require(
        stats.libraries_used == stats.libraries - 1 &&
            stats.libraries_missed == 1,
        "a broken entry affected another one");
  } else if (name == "bad-list") {
    const auto list = record(self);
    require(
        refusal("not json\n").find("Line 1 ") != std::string::npos,
        "text was not refused by line");
    refusal(list.substr(0, list.size() / 2));
    refusal(list + list);
    refusal("{\"library\":7,\"listed\":true,\"function\":\"f\","
            "\"hash_name\":\"f\",\"constants\":[]}\n");
    refusal("{\"library\":0,\"listed\":true,\"function\":\"f\","
            "\"hash_name\":\"f\",\"constants\":[[0,29,[1]]]}\n");
    require(
        mlx_metal_finish_kernel_warmup(nullptr) == -1,
        "a refused list started a warm-up");
    warm("");
    require(!refusal(list).empty(), "a second warm-up started");
    run_kernels();
    require(finish().libraries == 0, "an empty list has libraries");
  } else {
    throw std::invalid_argument("unknown case " + name);
  }
}

} // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "record") {
      char error[1024] = "";
      require(
          mlx_metal_record_kernels(argv[2], error, sizeof(error)) == 0, error);
      run_kernels();
      require(
          mlx_metal_record_kernels(nullptr, error, sizeof(error)) == 0, error);
    } else {
      require(argc == 2, "usage: kernel_warmup_metal CASE");
      run_case(argv[1], argv[0]);
      std::cout << "kernel_warmup_metal " << argv[1] << ": ok\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "kernel_warmup_metal: " << e.what() << "\n";
    return 1;
  }
}
