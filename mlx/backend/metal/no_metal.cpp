// Copyright © 2025 Apple Inc.

#include <stdexcept>

#include "mlx/backend/metal/metal.h"

namespace mlx::core {

namespace metal {

bool is_available() {
  return false;
}

void start_capture(std::string) {}
void stop_capture() {}

const std::unordered_map<std::string, std::variant<std::string, size_t>>&
device_info() {
  throw std::runtime_error(
      "[metal::device_info] Cannot get device info without metal backend");
};

void set_metallib_path(const std::string& path) {}

const std::string& get_metallib_path() {
  throw std::runtime_error(
      "[metal::get_metallib_path] Cannot get metallib path without metal backend");
}

void set_sealed_pipelines(
    SealedPipelines mode,
    const std::vector<std::string>&,
    const std::string&) {
  if (mode != SealedPipelines::off) {
    throw std::runtime_error(
        "[metal::set_sealed_pipelines] Cannot seal pipelines without metal backend");
  }
}

SealedPipelines sealed_pipelines() {
  return SealedPipelines::off;
}

SealedPipelinesReport sealed_pipelines_report() {
  return {SealedPipelines::off, 0, 0, 0, 0, {}};
}

void start_pipeline_recording() {}

std::string stop_pipeline_recording() {
  return {};
}

} // namespace metal

} // namespace mlx::core
