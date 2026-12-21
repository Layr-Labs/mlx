// Copyright © 2026 Eigen Labs.
#include "doctest/doctest.h"

#include "mlx/backend/metal/metal.h"
#include "mlx/mlx.h"

using namespace mlx::core;

TEST_CASE("affine qmv with K off the fast alignment matches the CPU") {
  if (!metal::is_available()) {
    return;
  }
  // K off the qmv_fast alignment takes the affine_qmv kernel (qmv_loop).
  for (int bits : {2, 3, 4, 5, 6, 8}) {
    for (auto [N, K] : {std::pair{100, 320}, std::pair{64, 192}}) {
      for (auto dtype : {float16, float32}) {
        CAPTURE(bits);
        CAPTURE(N);
        CAPTURE(K);
        CAPTURE(dtype);
        auto key = random::key(bits * 1000 + N + K);
        auto w = random::normal({N, K}, float32, 0.0f, 0.1f, key, Device::cpu);
        auto x = astype(
            random::normal(
                {1, K}, float32, 0.0f, 1.0f, random::key(K), Device::cpu),
            dtype,
            Device::cpu);
        auto q = quantize(w, 64, bits, "affine", std::nullopt, Device::cpu);
        auto ref = quantized_matmul(
            x,
            q[0],
            q[1],
            q[2],
            true,
            64,
            bits,
            "affine",
            std::nullopt,
            Device::cpu);
        auto out = quantized_matmul(
            x,
            q[0],
            q[1],
            q[2],
            true,
            64,
            bits,
            "affine",
            std::nullopt,
            Device::gpu);
        CHECK(allclose(
                  astype(out, float32, Device::cpu),
                  astype(ref, float32, Device::cpu),
                  2e-2,
                  2e-2,
                  false,
                  Device::cpu)
                  .item<bool>());
      }
    }
  }
}
