#include "ops/linear/hif4/hif4_dispatch.h"

#include "core/device.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_output.cuh"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_output.cuh"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_output.cuh"
#include "ops/linear/hif4/hif4_a8_mma.cuh"
#include "ops/linear/hif4/hif4_format.h"
#include "ops/linear_add/fp8/fp8_linear_add_epilogue.cuh"
#include "ops/linear_swiglu/fp8/fp8_linear_swiglu_output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using Hif4SmallTSchedule = Hif4MmaSchedule<16, 32, 1, 4, 3, 2>;
using Hif4LargeTSchedule = Hif4MmaSchedule<64, 128, 2, 4, 2, 2>;

template <int InputRows, int Threads = 256>
__global__ __launch_bounds__(Threads, 2) void hif4_a8_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales) {
    static_assert((InputRows % (Threads * 2)) == 0);
    constexpr int pairs_per_token  = InputRows / 2;
    constexpr int pairs_per_thread = pairs_per_token / Threads;
    constexpr int warps            = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;

    const int token         = static_cast<int>(blockIdx.x);
    const int tid           = static_cast<int>(threadIdx.x);
    const int lane          = tid & 31;
    const int warp          = tid >> 5;
    const auto* input_pairs = reinterpret_cast<const std::uint32_t*>(
        input + static_cast<std::int64_t>(token) * InputRows);
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(
        codes + static_cast<std::int64_t>(token) * InputRows);

    float2 values[pairs_per_thread];
    float maximum = 0.0F;
#pragma unroll
    for (int i = 0; i < pairs_per_thread; ++i) {
        const int pair = tid + i * Threads;
        values[i]      = bf16x2_bits_to_float2(input_pairs[pair]);
        maximum        = fmaxf(maximum, fabsf(values[i].x));
        maximum        = fmaxf(maximum, fabsf(values[i].y));
    }
    maximum = warp_max(maximum);
    if (lane == 0) { warp_maxima[warp] = maximum; }
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) { token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F; }
    }
    __syncthreads();
    const float scale   = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
#pragma unroll
    for (int i = 0; i < pairs_per_thread; ++i) {
        const int pair      = tid + i * Threads;
        const float2 scaled = make_float2(values[i].x * inverse, values[i].y * inverse);
        output_pairs[pair]  = __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) { scales[token] = scale; }
}

void launch_hif4_quantize(const Tensor& x, std::int32_t k, Fp8A8Workspace ws, cudaStream_t stream) {
    const auto* in = static_cast<const __nv_bfloat16*>(x.data);
    const int T    = x.ne[1];
    switch (k) {
    case 5120:  hif4_a8_quantize_kernel<5120><<<T, 256, 0, stream>>>(in, ws.codes, ws.scales); break;
    case 6144:  hif4_a8_quantize_kernel<6144><<<T, 256, 0, stream>>>(in, ws.codes, ws.scales); break;
    case 17408: hif4_a8_quantize_kernel<17408><<<T, 256, 0, stream>>>(in, ws.codes, ws.scales); break;
    default: throw std::invalid_argument("hif4 A8 quantize: unsupported K");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, class Schedule, bool FullTokens, class Epilogue, class Output,
          class RowPolicy = Fp8MmaIdentityRows, bool PairRows = false>
void launch_hif4_mma_sched(const Weight& w, Fp8A8Workspace ws, std::int32_t tokens,
                           Epilogue epilogue, Output output, cudaStream_t stream,
                           RowPolicy row_policy = {}) {
    constexpr int kRowTiles = Geometry::kOutputRows / Schedule::kBlockRows;
    const int token_tiles   = (tokens + Schedule::kBlockTokens - 1) / Schedule::kBlockTokens;
    const int blocks        = kRowTiles * token_tiles;
    if constexpr (Schedule::kSharedBytes > 48 * 1024) {
        static const cudaError_t attr = cudaFuncSetAttribute(
            hif4_mma_kernel<Geometry, Schedule, FullTokens, Epilogue, Output, RowPolicy, PairRows>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, Schedule::kSharedBytes);
        CUDA_CHECK(attr);
    }
    hif4_mma_kernel<Geometry, Schedule, FullTokens, Epilogue, Output, RowPolicy, PairRows>
        <<<blocks, Schedule::kThreads, Schedule::kSharedBytes, stream>>>(
            ws.codes, ws.scales, static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint32_t*>(w.scales), tokens, epilogue, output, row_policy);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, class Epilogue, class Output>
void launch_hif4_mma(const Weight& w, Fp8A8Workspace ws, std::int32_t tokens, Epilogue epilogue,
                     Output output, cudaStream_t stream) {
    if (tokens <= 16) {
        constexpr int kWarps  = 2;
        constexpr int kBlocks = Geometry::kOutputRows / (kWarps * 8);
        hif4_mma_decode_kernel<Geometry, kWarps, Epilogue, Output><<<kBlocks, kWarps * 32, 0, stream>>>(
            ws.codes, ws.scales, static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint32_t*>(w.scales), tokens, epilogue, output);
        CUDA_CHECK(cudaGetLastError());
    } else {
        if ((tokens % Hif4LargeTSchedule::kBlockTokens) == 0)
            launch_hif4_mma_sched<Geometry, Hif4LargeTSchedule, true>(w, ws, tokens, epilogue, output, stream);
        else
            launch_hif4_mma_sched<Geometry, Hif4LargeTSchedule, false>(w, ws, tokens, epilogue, output, stream);
    }
}

template <class Schedule>
void launch_hif4_swiglu_sched(const Weight& w, Tensor& out, Fp8A8Workspace ws, std::int32_t tokens,
                              cudaStream_t stream) {
    using Geometry        = Fp8MlpGateUpGeometry;
    constexpr int kInterm = Geometry::kOutputRows / 2;
    using Rows            = Fp8SwiGluRows<Schedule::kBlockRows / 2, kInterm>;
    const Fp8SwiGluOutput dst{static_cast<__nv_bfloat16*>(out.data), kInterm};
    if ((tokens % Schedule::kBlockTokens) == 0)
        launch_hif4_mma_sched<Geometry, Schedule, true, Fp8IdentityEpilogue, Fp8SwiGluOutput, Rows, true>(
            w, ws, tokens, Fp8IdentityEpilogue{}, dst, stream, Rows{});
    else
        launch_hif4_mma_sched<Geometry, Schedule, false, Fp8IdentityEpilogue, Fp8SwiGluOutput, Rows, true>(
            w, ws, tokens, Fp8IdentityEpilogue{}, dst, stream, Rows{});
}

} // namespace

bool is_hif4_linear_problem(std::int32_t output_rows, std::int32_t input_rows) noexcept {
    return (output_rows == 14336 && input_rows == 5120) ||
           (output_rows == 16384 && input_rows == 5120) ||
           (output_rows == 34816 && input_rows == 5120) ||
           (output_rows == 5120 && input_rows == 6144) ||
           (output_rows == 5120 && input_rows == 17408);
}

std::size_t hif4_a8_workspace_capacity_bytes(std::int32_t max_tokens, std::int32_t input_rows) {
    return fp8_a8_workspace_capacity_bytes(max_tokens, input_rows);
}

void hif4_linear_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy,
                          WorkspaceArena* workspace, cudaStream_t stream) {
    validate_hif4_weight(weight, "hif4 linear");
    if (workspace == nullptr) { throw std::invalid_argument("hif4 linear: workspace required"); }
    auto scope    = workspace->scope();
    const auto ws = allocate_fp8_a8_workspace(*workspace, x.ne[1], weight.k);
    launch_hif4_quantize(x, weight.k, ws, stream);
    auto* dst = static_cast<__nv_bfloat16*>(out.data);
    switch (resolve_fp8_problem(weight.n, weight.k)) {
    case Fp8Problem::AttnInput:     launch_hif4_mma<Fp8AttnInputGeometry>(weight, ws, x.ne[1], Fp8IdentityEpilogue{}, Fp8ContiguousOutput{dst, 14336}, stream); return;
    case Fp8Problem::GdnInput:      launch_hif4_mma<Fp8GdnInputGeometry>(weight, ws, x.ne[1], Fp8IdentityEpilogue{}, Fp8ContiguousOutput{dst, 16384}, stream); return;
    case Fp8Problem::MlpGateUp:     launch_hif4_mma<Fp8MlpGateUpGeometry>(weight, ws, x.ne[1], Fp8IdentityEpilogue{}, Fp8ContiguousOutput{dst, 34816}, stream); return;
    case Fp8Problem::Residual6144:  launch_hif4_mma<Fp8Residual6144Geometry>(weight, ws, x.ne[1], Fp8IdentityEpilogue{}, Fp8ContiguousOutput{dst, 5120}, stream); return;
    case Fp8Problem::Residual17408: launch_hif4_mma<Fp8Residual17408Geometry>(weight, ws, x.ne[1], Fp8IdentityEpilogue{}, Fp8ContiguousOutput{dst, 5120}, stream); return;
    default: break;
    }
    throw std::invalid_argument("hif4 linear: unsupported problem");
}

void hif4_linear_add_dispatch(const Tensor& x, const Weight& weight, Tensor& residual,
                              LinearPolicy, WorkspaceArena& workspace, cudaStream_t stream) {
    validate_hif4_weight(weight, "hif4 linear_add");
    auto scope    = workspace.scope();
    const auto ws = allocate_fp8_a8_workspace(workspace, x.ne[1], weight.k);
    launch_hif4_quantize(x, weight.k, ws, stream);
    auto* dst = static_cast<__nv_bfloat16*>(residual.data);
    const Fp8AddResidualEpilogue ep{dst, 5120};
    const Fp8ContiguousOutput out{dst, 5120};
    if (weight.n == 5120 && weight.k == 6144)  { launch_hif4_mma<Fp8Residual6144Geometry>(weight, ws, x.ne[1], ep, out, stream); return; }
    if (weight.n == 5120 && weight.k == 17408) { launch_hif4_mma<Fp8Residual17408Geometry>(weight, ws, x.ne[1], ep, out, stream); return; }
    throw std::invalid_argument("hif4 linear_add: unsupported shape");
}

void hif4_linear_swiglu_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy,
                                 WorkspaceArena& workspace, cudaStream_t stream) {
    validate_hif4_weight(weight, "hif4 linear_swiglu");
    auto scope    = workspace.scope();
    const auto ws = allocate_fp8_a8_workspace(workspace, x.ne[1], 5120);
    launch_hif4_quantize(x, 5120, ws, stream);
    if (x.ne[1] <= 16) {
        constexpr int kWarps  = 2;
        constexpr int kInterm = Fp8MlpGateUpGeometry::kOutputRows / 2;
        constexpr int kBlocks = kInterm / (kWarps * 8);
        using Rows = Fp8SwiGluRows<kWarps * 8, kInterm>;
        const Fp8SwiGluOutput dst{static_cast<__nv_bfloat16*>(out.data), kInterm};
        hif4_mma_decode_kernel<Fp8MlpGateUpGeometry, kWarps, Fp8IdentityEpilogue, Fp8SwiGluOutput, Rows, true>
            <<<kBlocks, kWarps * 32, 0, stream>>>(
                ws.codes, ws.scales, static_cast<const std::uint8_t*>(weight.qdata),
                static_cast<const std::uint32_t*>(weight.scales), x.ne[1], Fp8IdentityEpilogue{}, dst, Rows{});
        CUDA_CHECK(cudaGetLastError());
    }
    else               launch_hif4_swiglu_sched<Hif4LargeTSchedule>(weight, out, ws, x.ne[1], stream);
}

void hif4_gdn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                             LinearPolicy, WorkspaceArena& workspace, cudaStream_t stream) {
    validate_hif4_weight(weight, "hif4 gdn_input_proj");
    auto scope    = workspace.scope();
    const auto ws = allocate_fp8_a8_workspace(workspace, x.ne[1], 5120);
    launch_hif4_quantize(x, 5120, ws, stream);
    const Fp8GdnInputOutput out{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    launch_hif4_mma<Fp8GdnInputGeometry>(weight, ws, x.ne[1], Fp8IdentityEpilogue{}, out, stream);
}

void hif4_attn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& k,
                              Tensor& gate, Tensor& v, LinearPolicy, WorkspaceArena& workspace,
                              cudaStream_t stream) {
    validate_hif4_weight(weight, "hif4 attn_input_proj");
    auto scope    = workspace.scope();
    const auto ws = allocate_fp8_a8_workspace(workspace, x.ne[1], 5120);
    launch_hif4_quantize(x, 5120, ws, stream);
    const Fp8AttentionInputOutput out{static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
                                      static_cast<__nv_bfloat16*>(gate.data), static_cast<__nv_bfloat16*>(v.data)};
    launch_hif4_mma<Fp8AttnInputGeometry>(weight, ws, x.ne[1], Fp8IdentityEpilogue{}, out, stream);
}

} // namespace ninfer::ops::detail
