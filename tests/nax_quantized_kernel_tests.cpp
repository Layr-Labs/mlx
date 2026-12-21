// Copyright © 2026 Eigen Labs.
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "doctest/doctest.h"
#include "mlx/backend/metal/device.h"
#include "mlx/mlx.h"
#include "mlx/utils.h"

using namespace mlx::core;

namespace {

bool same_bytes(const array& a, const array& b) {
  auto bytes = [](const array& x) {
    auto type = x.dtype() == float32 ? uint32 : uint16;
    return view(contiguous(x, false, Device::gpu), type, Device::gpu);
  };
  return array_equal(bytes(a), bytes(b), Device::cpu).item<bool>();
}

// Returns a row-contiguous view of `src` shifted by `elem_offset` elements in
// a freshly allocated 1D buffer so byte alignment is strictly non-multiple of
// 16 (for uint32 with elem_offset=1 -> 4B) or 2 (for uint8 with
// elem_offset=1 -> 1B).
array offset_view(const array& src, int elem_offset) {
  auto flat = reshape(contiguous(src, false, Device::cpu), {-1}, Device::cpu);
  auto pad = zeros({elem_offset}, src.dtype(), Device::cpu);
  auto buf = concatenate({pad, flat}, 0, Device::cpu);
  eval(buf);
  auto shifted = slice(
      buf,
      {elem_offset},
      {elem_offset + static_cast<int>(src.size())},
      Device::cpu);
  auto out = reshape(shifted, src.shape(), Device::cpu);
  eval(out);
  return out;
}

} // namespace

TEST_CASE("NAX affine K-split split-K and direct staged routes") {
  const char* ksplit_env = std::getenv("MLX_NAX_KSPLIT");
  bool expected_ksplit = ksplit_env != nullptr && std::atoi(ksplit_env) != 0;
  REQUIRE(env::nax_ksplit() == expected_ksplit);

  const bool has_nax = metal::is_nax_available();
  const auto& arch = metal::device(Device::gpu).get_architecture();
  const bool ksplit_enabled = env::nax_ksplit() && !env::qmv_batch_invariant();
  MESSAGE(
      "GPU arch: ",
      arch,
      ", is_nax_available=",
      has_nax,
      ", MLX_NAX_KSPLIT=",
      env::nax_ksplit(),
      ", MLX_QMV_BATCH_INVARIANT=",
      env::qmv_batch_invariant());

  // Route 1: split-K NAX staged (M in 8..16, N=2048, K=896, biases present).
  // K stays below 1024, from which v0.33 serves these rows with qmv_nax.
  // Route 2: direct qmm_nax staged (M in 13..16, N=K=4160 = 65*64 so
  // K % 64 == 0, K % 128 != 0, vector_limit = 13/12, split_k = 1).
  struct Shape {
    int N;
    int K;
    std::vector<int> rows;
  };
  std::vector<Shape> shapes = {
      {2048, 896, {8, 12, 16, 17}},
      {4160, 4160, {13, 16, 17}},
  };

  for (const auto& shape : shapes) {
    for (auto dtype : {bfloat16, float16}) {
      CAPTURE(shape.N);
      CAPTURE(shape.K);
      CAPTURE(dtype);

      auto w = astype(
          random::uniform(
              -0.5f,
              0.5f,
              {shape.N, shape.K},
              float32,
              random::key(101 + shape.N),
              Device::cpu),
          dtype,
          Device::cpu);
      auto q = quantize(w, 64, 4, "affine", std::nullopt, Device::cpu);
      auto dq = dequantize(
          q[0],
          q[1],
          q[2],
          64,
          4,
          "affine",
          std::nullopt,
          float32,
          Device::cpu);
      eval(q[0], q[1], q[2], dq);

      int max_m = shape.rows.back();
      auto x_all = astype(
          random::uniform(
              -0.5f,
              0.5f,
              {max_m, shape.K},
              float32,
              random::key(202 + shape.N),
              Device::cpu),
          dtype,
          Device::cpu);
      eval(x_all);

      auto out_max = quantized_matmul(
          x_all, q[0], q[1], q[2], true, 64, 4, "affine", std::nullopt, Device::gpu);
      eval(out_max);

      double tol = dtype == bfloat16 ? 8e-2 : 2e-2;
      for (int m : shape.rows) {
        CAPTURE(m);
        auto x = slice(x_all, {0, 0}, {m, shape.K}, Device::cpu);
        auto ref = matmul(
            astype(x, float32, Device::cpu),
            transpose(dq, Device::cpu),
            Device::cpu);
        auto actual = quantized_matmul(
            x, q[0], q[1], q[2], true, 64, 4, "affine", std::nullopt, Device::gpu);
        eval(ref, actual);
        CHECK(allclose(
                  astype(actual, float32, Device::cpu),
                  ref,
                  tol,
                  tol,
                  false,
                  Device::cpu)
                  .item<bool>());

        if (m < max_m) {
          auto expected_rows =
              slice(out_max, {0, 0}, {m, shape.N}, Device::gpu);
          if (!ksplit_enabled) {
            // When K-split is disabled (default MLX_NAX_KSPLIT=0 or
            // MLX_QMV_BATCH_INVARIANT=1), the direct staged route (N=K=4160,
            // M >= 13) uses the identical unsplit staged kernel for M <= 16
            // and M = 17, so prefix rows must match bitwise. On NAX with
            // !MLX_QMV_BATCH_INVARIANT, split-K (N=2048, K=896) also keeps the
            // same split_k and unsplit staged loop across M=8..17.
            if (shape.N == 4160 ||
                (has_nax && !env::qmv_batch_invariant() && shape.N == 2048)) {
              CHECK(same_bytes(actual, expected_rows));
            }
          } else if (has_nax) {
            // On NAX hardware with MLX_NAX_KSPLIT=1 and batch invariance off,
            // M <= 16 must dispatch qmm_t_nax_staged_ksplit_impl (4-way K-split
            // reduction order), which differs bitwise from the M = 17 unsplit
            // staged loop and proves the NAX K-split kernel actually ran.
            CHECK_FALSE(same_bytes(actual, expected_rows));
          }
        }
      }
    }
  }
}

TEST_CASE(
    "NAX NVFP4 double-buffered GEMM, peeled QMV, gather MoE, and misaligned fallback") {
  MESSAGE(
      "GPU arch: ",
      metal::device(Device::gpu).get_architecture(),
      ", is_nax_available=",
      metal::is_nax_available());
  for (auto dtype : {bfloat16, float16}) {
    CAPTURE(dtype);
    double tol = dtype == bfloat16 ? 1e-1 : 3e-2;

    // 1. Unbatched double-buffered fp_qmm_t_nax (M=512, N=1024 -> 512 tiles ->
    // split_k <= 1 -> routes directly to qmm_nax on M5).
    {
      int M = 512, N = 1024, K = 256;
      auto w = astype(
          random::uniform(
              -0.5f, 0.5f, {N, K}, float32, random::key(301), Device::cpu),
          dtype,
          Device::cpu);
      auto x = astype(
          random::uniform(
              -0.5f, 0.5f, {M, K}, float32, random::key(302), Device::cpu),
          dtype,
          Device::cpu);
      auto q = quantize(w, 16, 4, "nvfp4", std::nullopt, Device::cpu);
      auto dq = dequantize(
          q[0],
          q[1],
          std::nullopt,
          16,
          4,
          "nvfp4",
          std::nullopt,
          float32,
          Device::cpu);
      auto ref = matmul(
          astype(x, float32, Device::cpu),
          transpose(dq, Device::cpu),
          Device::cpu);
      auto actual = quantized_matmul(
          x, q[0], q[1], std::nullopt, true, 16, 4, "nvfp4", std::nullopt, Device::gpu);
      eval(ref, actual);
      CHECK(allclose(
                astype(actual, float32, Device::cpu),
                ref,
                tol,
                tol,
                false,
                Device::cpu)
                .item<bool>());
    }

    // 2. Batched double-buffered fp_qmm_t_nax (B=2, M=64, aligned N=128 and
    // unaligned N=96) plus genuinely misaligned 4B weight / 1B scale offset
    // fallback (must match the aligned fast path bitwise).
    for (int N : {128, 96}) {
      CAPTURE(N);
      int B = 2, M = 64, K = 128;
      auto w = astype(
          random::uniform(
              -0.5f,
              0.5f,
              {B, N, K},
              float32,
              random::key(401 + N),
              Device::cpu),
          dtype,
          Device::cpu);
      auto x = astype(
          random::uniform(
              -0.5f,
              0.5f,
              {B, M, K},
              float32,
              random::key(402 + N),
              Device::cpu),
          dtype,
          Device::cpu);
      auto q = quantize(w, 16, 4, "nvfp4", std::nullopt, Device::cpu);
      auto dq = dequantize(
          q[0],
          q[1],
          std::nullopt,
          16,
          4,
          "nvfp4",
          std::nullopt,
          float32,
          Device::cpu);
      auto ref = matmul(
          astype(x, float32, Device::cpu),
          swapaxes(dq, -1, -2, Device::cpu),
          Device::cpu);
      auto aligned_out = quantized_matmul(
          x, q[0], q[1], std::nullopt, true, 16, 4, "nvfp4", std::nullopt, Device::gpu);

      auto w_mis = offset_view(q[0], 1);
      auto s_mis = offset_view(q[1], 1);
      REQUIRE(w_mis.offset() == 4);
      REQUIRE(s_mis.offset() == 1);
      REQUIRE(w_mis.flags().row_contiguous);
      REQUIRE(s_mis.flags().row_contiguous);

      auto fallback_out = quantized_matmul(
          x, w_mis, s_mis, std::nullopt, true, 16, 4, "nvfp4", std::nullopt, Device::gpu);
      eval(ref, aligned_out, fallback_out);
      CHECK(allclose(
                astype(aligned_out, float32, Device::cpu),
                ref,
                tol,
                tol,
                false,
                Device::cpu)
                .item<bool>());
      CHECK(same_bytes(aligned_out, fallback_out));
    }

    // 3. Peeled fp_qmv_nax (6 <= M <= 8) and unpeeled fp_qmv_nax (M = 9).
    {
      int N = 2048, K = 2048;
      auto w = astype(
          random::uniform(
              -0.5f, 0.5f, {N, K}, float32, random::key(501), Device::cpu),
          dtype,
          Device::cpu);
      auto q = quantize(w, 16, 4, "nvfp4", std::nullopt, Device::cpu);
      auto dq = dequantize(
          q[0],
          q[1],
          std::nullopt,
          16,
          4,
          "nvfp4",
          std::nullopt,
          float32,
          Device::cpu);
      eval(q[0], q[1], dq);
      for (int m : {6, 7, 8, 9}) {
        CAPTURE(m);
        auto x = astype(
            random::uniform(
                -0.5f,
                0.5f,
                {m, K},
                float32,
                random::key(510 + m),
                Device::cpu),
            dtype,
            Device::cpu);
        auto ref = matmul(
            astype(x, float32, Device::cpu),
            transpose(dq, Device::cpu),
            Device::cpu);
        auto actual = quantized_matmul(
            x, q[0], q[1], std::nullopt, true, 16, 4, "nvfp4", std::nullopt, Device::gpu);
        eval(ref, actual);
        CHECK(allclose(
                  astype(actual, float32, Device::cpu),
                  ref,
                  tol,
                  tol,
                  false,
                  Device::cpu)
                  .item<bool>());
      }
    }

    // 4. NVFP4 MoE gather paths (fp_gather_qmm_t_nax for sorted=false,
    // fp_gather_qmm_rhs_nax for sorted=true) + misaligned bitwise parity.
    {
      int E = 4, M = 64, N = 128, K = 128;
      auto w = astype(
          random::uniform(
              -0.5f, 0.5f, {E, N, K}, float32, random::key(601), Device::cpu),
          dtype,
          Device::cpu);
      auto x = astype(
          random::uniform(
              -0.5f,
              0.5f,
              {M, 1, 1, K},
              float32,
              random::key(602),
              Device::cpu),
          dtype,
          Device::cpu);
      auto q = quantize(w, 16, 4, "nvfp4", std::nullopt, Device::cpu);
      auto dq = dequantize(
          q[0],
          q[1],
          std::nullopt,
          16,
          4,
          "nvfp4",
          std::nullopt,
          float32,
          Device::cpu);

      auto w_mis = offset_view(q[0], 1);
      auto s_mis = offset_view(q[1], 1);
      REQUIRE(w_mis.offset() == 4);
      REQUIRE(s_mis.offset() == 1);

      std::vector<uint32_t> idx_vals(M);
      for (int i = 0; i < M; ++i) {
        idx_vals[i] = static_cast<uint32_t>(i / (M / E));
      }
      auto rhs_sorted = array(idx_vals.data(), {M, 1}, uint32);
      auto rhs_unsorted = random::randint(
          array(0), array(E), {M, 1}, uint32, random::key(603), Device::cpu);
      eval(q[0], q[1], dq, x, w_mis, s_mis, rhs_sorted, rhs_unsorted);

      for (bool sorted : {false, true}) {
        CAPTURE(sorted);
        auto rhs = sorted ? rhs_sorted : rhs_unsorted;
        auto out_aligned = gather_qmm(
            x,
            q[0],
            q[1],
            std::nullopt,
            std::nullopt,
            rhs,
            true,
            16,
            4,
            "nvfp4",
            std::nullopt,
            sorted,
            Device::gpu);
        auto out_fallback = gather_qmm(
            x,
            w_mis,
            s_mis,
            std::nullopt,
            std::nullopt,
            rhs,
            true,
            16,
            4,
            "nvfp4",
            std::nullopt,
            sorted,
            Device::gpu);
        auto w_gathered =
            take(dq, squeeze(rhs, 1, Device::cpu), 0, Device::cpu);
        auto ref = matmul(
            reshape(astype(x, float32, Device::cpu), {M, 1, K}, Device::cpu),
            swapaxes(w_gathered, -1, -2, Device::cpu),
            Device::cpu);
        ref = reshape(ref, {M, 1, 1, N}, Device::cpu);
        eval(out_aligned, out_fallback, ref);
        CHECK(allclose(
                  astype(out_aligned, float32, Device::cpu),
                  ref,
                  tol,
                  tol,
                  false,
                  Device::cpu)
                  .item<bool>());
        CHECK(same_bytes(out_aligned, out_fallback));
      }
    }
  }
}
