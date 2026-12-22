// Copyright © 2026 Apple Inc.

#pragma once

#include <stddef.h>

#include "mlx/api.h"

#if defined(__APPLE__)
#ifdef __cplusplus
extern "C" {
#endif

/// What a kernel warm-up did, from its start to
/// `mlx_metal_finish_kernel_warmup`.
typedef struct mlx_metal_kernel_warmup_stats {
  /// Entries of the list.
  int libraries;
  int pipelines;
  /// Entries MLX asked for and got from the warm-up.
  int libraries_used;
  int pipelines_used;
  /// Compiles MLX asked for that the warm-up did not have: not on the list,
  /// not started yet, or refused by Metal.
  int libraries_missed;
  int pipelines_missed;
  /// From the start to the last finished compile.
  double compile_seconds;
  /// How long callers waited for a compile that was still running.
  double wait_seconds;
} mlx_metal_kernel_warmup_stats;

/// Compiles the kernels of a list on background threads, before MLX needs
/// them. The list is a recording of `mlx_metal_record_kernels`. MLX uses a
/// compiled library only for a request with exactly the same source text and
/// compile options, and compiles every other request as usual, so an old list
/// costs time but cannot change a kernel. `threads` <= 0 selects the number of
/// compiles that Metal runs at once. Opens the GPU device. Returns 0, or -1 and
/// a message in `error` (at most `error_size` bytes with the terminating NUL).
MLX_API int mlx_metal_warm_kernels(
    const void* list,
    size_t size,
    int threads,
    char* error,
    size_t error_size);

/// Returns when the warm-up has compiled its whole list, or at once when none
/// is active. For a caller that measures the time of kernels, which running
/// compiles would disturb.
MLX_API int mlx_metal_wait_for_kernel_warmup(void);

/// Starts no more compiles and frees the ones MLX did not ask for. Compiles
/// that already run finish in the background. Returns 0, or -1 when no warm-up
/// was started. `stats` can be NULL.
MLX_API int mlx_metal_finish_kernel_warmup(
    mlx_metal_kernel_warmup_stats* stats);

/// Writes every kernel MLX compiles from now on to a new file at `path`, one
/// JSON object per line with its source, compile options, start and duration.
/// NULL stops the recording. Opens the GPU device. Returns 0, or -1 and a
/// message in `error`.
MLX_API int
mlx_metal_record_kernels(const char* path, char* error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif
