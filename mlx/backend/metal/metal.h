// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "mlx/api.h"

namespace mlx::core::metal {

/* Check if the Metal backend is available. */
MLX_API bool is_available();

/** Capture a GPU trace, saving it to an absolute file `path` */
MLX_API void start_capture(std::string path = "");
MLX_API void stop_capture();

/** Get information about the GPU and system settings. */
MLX_API const
    std::unordered_map<std::string, std::variant<std::string, size_t>>&
    device_info();

/* Set a custom path to mlx.metallib. Must be called before any MLX operation.
 */
MLX_API void set_metallib_path(const std::string& path);
MLX_API const std::string& get_metallib_path();

/* Sealed pipelines: MLX builds no GPU code at run time. A generated kernel
 * source must be in the precompiled metallib or in the kernel pack, and each
 * pipeline must be in a binary archive. `compile` runs functions unfused, and
 * MLX uses the non-NAX kernels (metal-tt cannot build NAX kernels offline).
 * In report mode a miss builds the code and is counted; in enforce mode a
 * miss throws. */
enum class SealedPipelines { off = 0, report = 1, enforce = 2 };

/* Set the mode, the binary archives and the kernel pack. Call before the
 * first GPU kernel; a later call throws. */
MLX_API void set_sealed_pipelines(
    SealedPipelines mode,
    const std::vector<std::string>& archive_paths,
    const std::string& kernel_pack_path = "");
MLX_API SealedPipelines sealed_pipelines();

struct SealedPipelinesReport {
  SealedPipelines mode;
  uint64_t archive_hits;
  uint64_t archive_misses;
  uint64_t library_hits;
  uint64_t library_misses;
  std::vector<std::string> misses;
};
MLX_API SealedPipelinesReport sealed_pipelines_report();

/* Record the pipelines (function and constant values) and the generated
 * kernel sources that the GPU builds. Start before the first GPU kernel to
 * record a whole workload. Record in report mode, so that MLX selects the
 * same kernels as in enforce mode. Stop returns the record as JSON. */
MLX_API void start_pipeline_recording();
MLX_API std::string stop_pipeline_recording();

} // namespace mlx::core::metal
