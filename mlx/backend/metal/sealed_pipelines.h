// Copyright © 2026 Apple Inc.

#pragma once

#include <Metal/Metal.hpp>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mlx/backend/common/metal_kernel.h"
#include "mlx/backend/metal/metal.h"

namespace mlx::core::metal {

using MTLFCList =
    std::vector<std::tuple<const void*, MTL::DataType, NS::UInteger>>;

// The label of the precompiled metallib in a pipeline record.
inline constexpr std::string_view kDefaultLibraryLabel = "mlx";

// Process-wide state of sealed pipelines and of pipeline recording.
class SealedPipelinesState {
 public:
  SealedPipelines mode() const {
    return mode_.load(std::memory_order_acquire);
  }

  // Load the archives and the kernel pack, then set the mode. Throws if a
  // file cannot be read or parsed. Call it with the device's locks held.
  void configure(
      MTL::Device* device,
      SealedPipelines mode,
      const std::vector<std::string>& archive_paths,
      const std::string& kernel_pack_path);

  // The loaded binary archives (an empty array if there are none).
  NS::Array* archives() const {
    return archives_.get();
  }

  // The metallib bytes for a generated source, or an empty view.
  std::string_view pack_entry(const std::string& key) const;

  // SHA-256 (hex) of the source and the options that select its code.
  static std::string source_key(
      const std::string& source,
      const CompileOptions& options);

  // The kernel names in `[[host_name("...")]]` attributes of the source.
  static std::vector<std::string> host_names(const std::string& source);

  void count_library_hit() {
    library_hits_++;
  }
  void count_archive_hit() {
    archive_hits_++;
  }
  void count_library_miss(std::string what);
  void count_archive_miss(std::string what);
  SealedPipelinesReport report() const;

  bool recording() const {
    return recording_.load(std::memory_order_acquire);
  }
  void start_recording();
  std::string stop_recording(const std::string& architecture);
  void record_library(
      const std::string& key,
      const std::string& name,
      const CompileOptions& options,
      const std::string& source);
  void record_pipeline(
      const std::string& library,
      const std::string& function,
      const std::string& specialized_name,
      const MTLFCList& constants,
      size_t linked_function_count);

 private:
  struct RecordedLibrary {
    std::string name;
    int math_mode;
    std::string source;
  };
  struct RecordedPipeline {
    std::string library;
    std::string function;
    std::string specialized_name;
    std::string constants_json;
    size_t linked_function_count;
  };

  std::atomic<SealedPipelines> mode_{SealedPipelines::off};
  NS::SharedPtr<NS::Array> archives_;
  std::vector<NS::SharedPtr<MTL::BinaryArchive>> archive_refs_;
  std::shared_ptr<const std::string> pack_bytes_;
  std::unordered_map<std::string, std::string_view> pack_;

  std::atomic<uint64_t> archive_hits_{0};
  std::atomic<uint64_t> archive_misses_{0};
  std::atomic<uint64_t> library_hits_{0};
  std::atomic<uint64_t> library_misses_{0};

  mutable std::mutex mtx_;
  std::vector<std::string> misses_;

  std::atomic<bool> recording_{false};
  std::unordered_map<std::string, RecordedLibrary> recorded_libraries_;
  std::vector<std::string> recorded_library_order_;
  std::unordered_map<std::string, RecordedPipeline> recorded_pipelines_;
  std::vector<std::string> recorded_pipeline_order_;
};

SealedPipelinesState& sealed_pipelines_state();

// The error text for code that sealed pipelines do not ship.
std::string sealed_miss_message(std::string_view what);

} // namespace mlx::core::metal
