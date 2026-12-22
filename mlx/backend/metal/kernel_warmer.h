// Copyright © 2026 Apple Inc.

#pragma once

#include <chrono>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernel_warmup.h"

namespace mlx::core::metal {

// A function constant that owns its value (MTLFCList points at the caller's).
struct KernelConstant {
  NS::UInteger index;
  MTL::DataType type;
  std::string value;

  bool operator==(const KernelConstant&) const = default;
};

// Null when a constant has a type the list format does not store.
std::optional<std::vector<KernelConstant>> own_constants(
    const MTLFCList& constants);

struct KernelList {
  struct Pipeline {
    std::string function;
    std::string hash_name;
    std::vector<KernelConstant> constants;
  };
  struct Library {
    // Null for the default library.
    std::optional<std::string> source;
    CompileOptions options;
    std::vector<Pipeline> pipelines;
  };
  std::vector<Library> libraries;

  // Throws std::invalid_argument for anything but a recording.
  static KernelList parse(const char* data, size_t size);
};

// Compiles a KernelList on background threads and hands each result out once,
// to a request for exactly the same kernel. Every compile runs through the
// device's own steps, so it is the compile the request would have done. A
// request never waits for work that has not started.
class KernelWarmer {
 public:
  struct Compiler {
    std::function<NS::SharedPtr<MTL::Library>(
        const std::string& source,
        const CompileOptions& options)>
        library;
    std::function<NS::SharedPtr<MTL::ComputePipelineState>(
        const std::string& function,
        const std::string& hash_name,
        const MTLFCList& constants,
        MTL::Library* library)>
        pipeline;
    MTL::Library* default_library;
  };

  static std::shared_ptr<KernelWarmer>
  start(KernelList list, Compiler compiler, int threads);

  // Null when the caller has to compile.
  NS::SharedPtr<MTL::Library> take_library(
      const std::string& source,
      const CompileOptions& options);
  NS::SharedPtr<MTL::ComputePipelineState> take_pipeline(
      MTL::Library* library,
      const std::string& function,
      const std::string& hash_name,
      const MTLFCList& constants);

  // Starts no more compiles.
  mlx_metal_kernel_warmup_stats stop();
  // Returns when no compile runs or waits to run.
  void wait_until_idle();

 private:
  enum class State { Queued, Running, Ready, Closed };
  using Clock = std::chrono::steady_clock;

  struct Pipeline {
    KernelList::Pipeline key;
    State state{State::Queued};
    NS::SharedPtr<MTL::ComputePipelineState> result;
  };
  struct Library {
    std::string source;
    CompileOptions options;
    State state{State::Queued};
    NS::SharedPtr<MTL::Library> result;
    std::vector<std::unique_ptr<Pipeline>> pipelines;
  };
  // One pipeline of the default library, or a library and then its pipelines.
  struct Job {
    Library* library;
    Pipeline* pipeline;
  };

  explicit KernelWarmer(Compiler compiler) : compiler_(std::move(compiler)) {}

  void run();
  void compile(Pipeline& pipeline, MTL::Library* library);
  void compile(Library& library);
  // Waits while `state` is Running. True when the result is there to take.
  bool claim(State& state, std::unique_lock<std::mutex>& lock);

  const Compiler compiler_;
  std::mutex mtx_;
  std::condition_variable changed_;
  std::vector<std::unique_ptr<Library>> libraries_;
  std::unordered_multimap<size_t, Library*> by_source_;
  // Compiled libraries, and the default library.
  std::unordered_map<MTL::Library*, Library*> by_library_;
  std::vector<Job> jobs_;
  size_t next_job_{0};
  int workers_{0};
  bool stopped_{false};
  Clock::time_point started_{Clock::now()};
  mlx_metal_kernel_warmup_stats stats_{};
};

// The recording of mlx_metal_record_kernels.
class KernelRecorder {
 public:
  using Clock = std::chrono::steady_clock;

  // Null when nothing records.
  static std::shared_ptr<KernelRecorder> active();
  // Throws when the file cannot be created. An empty path stops the recording.
  static void set(const std::string& path, MTL::Library* default_library);

  void library(
      MTL::Library* library,
      const std::string& name,
      const std::string& source,
      const CompileOptions& options,
      Clock::time_point start,
      bool warm);
  void pipeline(
      MTL::Library* library,
      const std::string& function,
      const std::string& hash_name,
      const MTLFCList& constants,
      size_t linked_functions,
      Clock::time_point start,
      bool warm);

 private:
  std::mutex mtx_;
  std::ofstream out_;
  Clock::time_point started_{Clock::now()};
  std::unordered_map<MTL::Library*, int> ids_;
  int next_id_{1};
};

} // namespace mlx::core::metal
