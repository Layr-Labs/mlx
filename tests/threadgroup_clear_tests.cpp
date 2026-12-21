// Copyright © 2026 Apple Inc.

#include "doctest/doctest.h"

#include "mlx/backend/metal/metal.h"
#include "mlx/mlx.h"

using namespace mlx::core;

TEST_CASE("threadgroup clear zeroes whole arrays") {
  if (!metal::is_available()) {
    return;
  }
  // Odd sizes check the 16-byte body and the byte tail of each array.
  const std::string source = R"(
    alignas(16) threadgroup half a[37];
    alignas(16) threadgroup float b[5];
    alignas(16) threadgroup uchar c[3];
    alignas(16) threadgroup float4 d[9];
    const uint lid = thread_index_in_threadgroup;
    const uint n = threads_per_threadgroup.x;
    for (uint i = lid; i < 37; i += n) a[i] = half(i + 1);
    for (uint i = lid; i < 5; i += n) b[i] = -1.0f;
    for (uint i = lid; i < 3; i += n) c[i] = 0xff;
    for (uint i = lid; i < 9; i += n) d[i] = float4(i + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    clear_threadgroup_memory(lid, n, a, b, c, d);
    const uint total = sizeof(a) + sizeof(b) + sizeof(c) + sizeof(d);
    const uint base = threadgroup_position_in_grid.x * total;
    for (uint i = lid; i < total; i += n) {
      uint offset = i;
      threadgroup uchar* bytes = (threadgroup uchar*)a;
      if (offset >= sizeof(a)) {
        offset -= sizeof(a);
        bytes = (threadgroup uchar*)b;
        if (offset >= sizeof(b)) {
          offset -= sizeof(b);
          bytes = (threadgroup uchar*)c;
          if (offset >= sizeof(c)) {
            offset -= sizeof(c);
            bytes = (threadgroup uchar*)d;
          }
        }
      }
      out[base + i] = bytes[offset];
    }
  )";
  auto kernel = fast::metal_kernel(
      "clear_threadgroup_memory_whole_arrays", {}, {"out"}, source);
  constexpr int total = 37 * 2 + 5 * 4 + 3 + 9 * 16;
  constexpr int groups = 3;
  for (int threads : {1, 7, 16, 33, 256}) {
    CAPTURE(threads);
    auto out = kernel(
        {},
        {{groups * total}},
        {uint8},
        {threads * groups, 1, 1},
        {threads, 1, 1},
        {},
        0xAB,
        false,
        Device::gpu)[0];
    CHECK_FALSE(any(not_equal(out, zeros_like(out))).item<bool>());
  }
}
