// Copyright © 2026 Apple Inc.

#pragma once

#include <stddef.h>

#include "mlx/api.h"

#if defined(__APPLE__)
#ifdef __cplusplus
extern "C" {
#endif

/// Makes MLX create the default library (mlx.metallib) from the `size` bytes
/// at `data`, not from a file. Metal gets these bytes, not a copy. MLX calls
/// `release(context)` once when Metal no longer uses them, and also when the
/// call fails (`release` can be NULL). Call it once, before the first GPU
/// operation. Returns 0, or -1 and a message in `error` (at most `error_size`
/// bytes with the terminating NUL).
MLX_API int mlx_metal_set_metallib_data(
    const void* data,
    size_t size,
    void (*release)(void* context),
    void* context,
    char* error,
    size_t error_size);

#ifdef __cplusplus
}
#endif
#endif
