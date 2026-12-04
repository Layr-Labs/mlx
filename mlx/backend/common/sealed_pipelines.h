// Copyright © 2026 Apple Inc.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "mlx/api.h"

#if defined(__APPLE__)
#ifdef __cplusplus
extern "C" {
#endif

/// Modes of sealed Metal pipelines.
/// - OFF: the default. MLX builds GPU code at run time as needed.
/// - REPORT: MLX uses the shipped GPU code. A miss builds the code at run
///   time and is counted.
/// - ENFORCE: MLX uses only the shipped GPU code. A miss is an error.
/// In REPORT and ENFORCE, `compile` runs functions unfused and MLX uses the
/// non-NAX kernels.
enum {
  MLX_METAL_SEALED_PIPELINES_OFF = 0,
  MLX_METAL_SEALED_PIPELINES_REPORT = 1,
  MLX_METAL_SEALED_PIPELINES_ENFORCE = 2,
};

/// Sets the sealed pipeline mode, the Metal binary archives (`archive_count`
/// paths) and the kernel pack (NULL for none). Call it before the first GPU
/// kernel; a later call fails. Returns 0, or -1 and a message in `error`
/// (at most `error_size` bytes with the terminating NUL).
MLX_API int mlx_metal_set_sealed_pipelines(
    int mode,
    const char* const* archive_paths,
    size_t archive_count,
    const char* kernel_pack_path,
    char* error,
    size_t error_size);

/// The current sealed pipeline mode.
MLX_API int mlx_metal_sealed_pipelines_mode(void);

/// Counts since the process started. A library hit is a generated kernel
/// source found in the precompiled metallib or in the kernel pack.
typedef struct mlx_metal_sealed_pipelines_counts {
  uint64_t archive_hits;
  uint64_t archive_misses;
  uint64_t library_hits;
  uint64_t library_misses;
} mlx_metal_sealed_pipelines_counts;

MLX_API void mlx_metal_get_sealed_pipelines_counts(
    mlx_metal_sealed_pipelines_counts* counts);

/// The misses (at most 1024), one per line. The caller frees the string.
MLX_API char* mlx_metal_sealed_pipelines_misses(void);

/// Starts to record the pipelines (function and constant values) and the
/// generated kernel sources that the GPU builds. Start it before the first
/// GPU kernel to record a whole workload. Record in REPORT mode, so that MLX
/// selects the same kernels as in ENFORCE mode.
MLX_API void mlx_metal_start_pipeline_recording(void);

/// Stops the recording and returns it as JSON (schema
/// "mlx-metal-pipelines/1"), or NULL on error. The caller frees the string.
MLX_API char* mlx_metal_stop_pipeline_recording(void);

#ifdef __cplusplus
}
#endif
#endif
