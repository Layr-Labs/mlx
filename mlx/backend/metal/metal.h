// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <string>
#include <unordered_map>
#include <variant>

#include "mlx/api.h"

namespace mlx::core::metal {

/* Check if the Metal backend is available. */
MLX_API bool is_available();

/* Check if MLX kernels can use the GPU neural accelerators (NAX). */
MLX_API bool is_nax_available();

/** Capture a GPU trace, saving it to an absolute file `path` */
MLX_API void start_capture(std::string path = "");
MLX_API void stop_capture();

/** Get information about the GPU and system settings. */
MLX_API const
    std::unordered_map<std::string, std::variant<std::string, size_t>>&
    device_info();

/* Create the default library (mlx.metallib) from the `size` bytes at `data`,
 * not from a file. Metal gets these bytes, not a copy. MLX calls
 * `release(context)` once when Metal no longer uses them, and also when the
 * call throws (`release` can be null). Call it once, before the first GPU
 * operation; a later call throws. The bytes have priority over
 * set_metallib_path. If Metal refuses them, MLX does not load a file. */
MLX_API void set_metallib_data(
    const void* data,
    size_t size,
    void (*release)(void* context),
    void* context);

/* Set a custom path to mlx.metallib. Must be called before any MLX operation.
 */
MLX_API void set_metallib_path(const std::string& path);
MLX_API const std::string& get_metallib_path();

} // namespace mlx::core::metal
