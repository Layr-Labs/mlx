// Copyright © 2026 Eigen Labs.
// set_metallib_data, one case in each process: the default library loads once.
#include "mlx/backend/metal/metal.h"
#include <unistd.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include "mlx/backend/metal/metallib_data.h"
#include "mlx/mlx.h"

using namespace mlx::core;

namespace {

void require(bool value, const char* what) {
  if (!value) {
    throw std::runtime_error(what);
  }
}

std::string refusal(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  throw std::runtime_error("required refusal did not occur");
}

std::vector<char> read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  require(in.good(), "cannot read the test metallib");
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_file(const std::string& path, const std::vector<char>& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  require(out.good(), "cannot write the metallib copy");
}

// The bytes MLX gets, and how many times MLX released them.
struct Owned {
  std::vector<char> bytes;
  std::atomic<int> releases{0};
};

void release_owned(void* context) {
  static_cast<Owned*>(context)->releases++;
}

void set_owned(Owned& owned) {
  metal::set_metallib_data(
      owned.bytes.data(), owned.bytes.size(), release_owned, &owned);
}

// A GPU kernel from the default library, checked against known values.
void add_on_gpu() {
  auto a = array({1.0f, 2.0f, 3.0f});
  auto b = array({4.0f, 5.0f, 6.0f});
  auto c = add(a, b, Device::gpu);
  eval(c);
  auto values = c.data<float>();
  require(
      values[0] == 5.0f && values[1] == 7.0f && values[2] == 9.0f,
      "the GPU result is wrong");
}

std::vector<char> garbage(size_t size) {
  std::vector<char> bytes(size, 'x');
  std::memcpy(bytes.data(), "not a metal library", 19);
  return bytes;
}

} // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "one fresh-process case required");
    const std::string mode = argv[1];
    const auto metallib = read_file(MLX_TEST_METALLIB);
    // Leaked on purpose: Metal can release the bytes at process exit.
    auto& owned = *new Owned{metallib};
    if (mode == "bytes") {
      // The copy on disk is changed after MLX got the bytes, and the path
      // override names that copy: MLX must use the bytes it got.
      char path[] = "/tmp/mlx-metallib-data.XXXXXX";
      int fd = mkstemp(path);
      require(fd >= 0, "cannot make a temporary file");
      close(fd);
      write_file(path, metallib);
      metal::set_metallib_path(path);
      set_owned(owned);
      write_file(path, garbage(metallib.size()));
      require(owned.releases == 0, "MLX released the bytes too early");
      add_on_gpu();
      unlink(path);
      require(owned.releases <= 1, "MLX released the bytes twice");
      std::cout << "bytes released after the library was made: "
                << owned.releases.load() << '\n';
    } else if (mode == "refused") {
      // A valid file cannot replace bytes that Metal refused.
      metal::set_metallib_path(MLX_TEST_METALLIB);
      owned.bytes = garbage(metallib.size());
      set_owned(owned);
      for (int attempt = 0; attempt < 2; ++attempt) {
        auto message = refusal(add_on_gpu);
        require(
            message.find("from memory") != std::string::npos,
            "the refusal does not name the bytes");
      }
    } else if (mode == "late") {
      add_on_gpu();
      refusal([&] { set_owned(owned); });
      require(owned.releases == 1, "a refused call kept the bytes");
      add_on_gpu();
    } else if (mode == "twice") {
      set_owned(owned);
      auto& second = *new Owned{metallib};
      refusal([&] { set_owned(second); });
      require(second.releases == 1, "a second call kept its bytes");
      require(owned.releases == 0, "a second call released the first bytes");
      add_on_gpu();
    } else if (mode == "empty") {
      auto message = refusal(
          [&] { metal::set_metallib_data(nullptr, 0, release_owned, &owned); });
      require(owned.releases == 1, "an empty call kept its context");
      require(message.find("empty") != std::string::npos, "wrong refusal");
    } else if (mode == "c-abi") {
      char error[256] = {0};
      require(
          mlx_metal_set_metallib_data(
              owned.bytes.data(),
              owned.bytes.size(),
              release_owned,
              &owned,
              error,
              sizeof(error)) == 0,
          "the C call failed");
      auto& second = *new Owned{metallib};
      require(
          mlx_metal_set_metallib_data(
              second.bytes.data(),
              second.bytes.size(),
              release_owned,
              &second,
              error,
              sizeof(error)) == -1,
          "the second C call did not fail");
      require(std::strlen(error) > 0, "the C call gave no message");
      require(second.releases == 1, "a failed C call kept its bytes");
      add_on_gpu();
    } else {
      throw std::runtime_error("unknown case");
    }
    std::cout << "PASS " << mode << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
