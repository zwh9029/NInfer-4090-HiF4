#pragma once

// SM89 HiFloat4 (HiF4, G=64) weight x per-token FP8 E4M3 activation Tensor Core GEMM.
// Unpacks (S1P2, E1_8, E1_16) -> bit-exact FP8 E4M3 in registers (4 integer ops / 4 weights),
// executes 2x mma.sync.m16n8k32 per K=64 HiF4 block, and folds E6M2 scale (2 integer ops) in FP32.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/fp8/fp8_a8_mma.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail {

__device__ __forceinline__ std::uint32_t hif4_unpack_4x_e4m3(std::uint32_t nib4,
                                                             std::uint32_t e23) {
    const std::uint32_t mag = __byte_perm(0x34302800u, 0x3E3C3A38u, nib4 & 0x7777u);
    std::uint32_t p1;
    asm("prmt.b32 %0, %1, %2, %3;"
        : "=r"(p1)
        : "r"(0x80808080u), "r"(0x80808080u), "r"(nib4));
    const std::uint32_t sgn  = (p1 & 0x01010101u) << 7;
    const std::uint32_t exp1 = (mag & 0x20202020u) >> 2;
    return (mag | sgn) + e23 * exp1;
}

__device__ __forceinline__ float hif4_e6m2_to_fp32(std::uint32_t e6m2) {
    return __uint_as_float((e6m2 << 21) + 0x27800000u);
}

template <int BlockTokens, int BlockRows, int WarpsTokens, int WarpsRows, int Stages,
          int MinBlocksPerSm>
struct Hif4MmaSchedule {
    static constexpr int kBlockTokens    = BlockTokens;
    static constexpr int kBlockRows      = BlockRows;
    static constexpr int kBlockK         = 64;
    static constexpr int kWarpsTokens    = WarpsTokens;
    static constexpr int kWarpsRows      = WarpsRows;
    static constexpr int kStages         = Stages;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kWarps          = kWarpsTokens * kWarpsRows;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kWarpTokens     = kBlockTokens / kWarpsTokens;
    static constexpr int kWarpRows       = kBlockRows / kWarpsRows;
    static constexpr int kMmaTokens      = kWarpTokens / 16;
    static constexpr int kMmaRows        = kWarpRows / 8;
    static constexpr int kAStride        = 64;
    static constexpr int kWStride        = 48; // 32B payload + 8B pad (16B-aligned rows, 0 bank conflicts)
    static constexpr int kStageABytes    = kBlockTokens * kAStride;
    static constexpr int kStageWBytes    = kBlockRows * kWStride;
    static constexpr int kStageMBytes    = kBlockRows * 4;
    static constexpr int kStageBytes     = ((kStageABytes + kStageWBytes + kStageMBytes + 15) / 16) * 16;
    static constexpr int kOutputBytes    = kBlockTokens * (kBlockRows + 8) * sizeof(__nv_bfloat16);
    static constexpr int kSharedBytes    =
        (kStages * kStageBytes > kOutputBytes) ? (kStages * kStageBytes) : kOutputBytes;
};

template <class Geometry, class Schedule, bool FullTokens, class Epilogue, class Output,
          class RowPolicy = Fp8MmaIdentityRows, bool PairRows = false>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void hif4_mma_kernel(
    const std::uint8_t* __restrict__ activation_codes, const float* __restrict__ activation_scales,
    const std::uint8_t* __restrict__ weight_codes, const std::uint32_t* __restrict__ weight_meta,
    std::int32_t tokens, Epilogue epilogue, Output output, RowPolicy row_policy = {}) {
    constexpr int TILES_K = Geometry::kInputRows / 64;
    constexpr int BM      = Schedule::kBlockTokens;
    constexpr int BN      = Schedule::kBlockRows;
    constexpr int S       = Schedule::kStages;
    constexpr int THREADS = Schedule::kThreads;
    static_assert((Geometry::kInputRows % 64) == 0);
    static_assert((Geometry::kOutputRows % BN) == 0);
    static_assert(TILES_K >= S);

    extern __shared__ __align__(16) unsigned char shared_raw[];
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int warp_token = warp / Schedule::kWarpsRows;
    const int warp_row   = warp - warp_token * Schedule::kWarpsRows;

    const int token_tiles        = (tokens + BM - 1) / BM;
    const int row_tile           = static_cast<int>(blockIdx.x) / token_tiles;
    const int token_tile         = static_cast<int>(blockIdx.x) - row_tile * token_tiles;
    constexpr int rows_per_block = PairRows ? BN / 2 : BN;
    const int row_begin          = row_tile * rows_per_block;
    const int token_begin        = token_tile * BM;

    auto stage_a = [&](int s) -> std::uint8_t* {
        return reinterpret_cast<std::uint8_t*>(shared_raw + s * Schedule::kStageBytes);
    };
    auto stage_w = [&](int s) -> std::uint8_t* { return stage_a(s) + Schedule::kStageABytes; };
    auto stage_m = [&](int s) -> std::uint32_t* {
        return reinterpret_cast<std::uint32_t*>(stage_w(s) + Schedule::kStageWBytes);
    };

    auto stage_inputs = [&](int s, int k_tile) {
        const int k0 = k_tile * 64;
        auto* sA     = stage_a(s);
        auto* sW     = stage_w(s);
        auto* sM     = stage_m(s);

        for (int task = tid; task < BM * 4; task += THREADS) {
            const int r   = task >> 2;
            const int seg = task & 3;
            const int tok = token_begin + r;
            auto* dst     = sA + r * Schedule::kAStride + seg * 16;
            if constexpr (FullTokens) {
                cp_async<16, Cache::cg>(
                    dst, activation_codes + static_cast<std::int64_t>(tok) * Geometry::kInputRows +
                             k0 + seg * 16);
            } else {
                const bool valid = tok < tokens;
                cp_async_zfill<16, Cache::cg>(
                    dst,
                    activation_codes +
                        static_cast<std::int64_t>(valid ? tok : 0) * Geometry::kInputRows + k0 +
                        seg * 16,
                    valid ? 16 : 0);
            }
        }
        for (int task = tid; task < BN * 2; task += THREADS) {
            const int r    = task >> 1;
            const int seg  = task & 1;
            const int wrow = row_policy.weight_row(row_begin, r);
            cp_async<16, Cache::cg>(
                sW + r * Schedule::kWStride + seg * 16,
                weight_codes + static_cast<std::int64_t>(wrow) * (Geometry::kInputRows / 2) +
                    (k0 / 2) + seg * 16);
        }
        for (int r = tid; r < BN; r += THREADS) {
            const int wrow = row_policy.weight_row(row_begin, r);
            cp_async<4, Cache::ca>(sM + r, weight_meta + static_cast<std::int64_t>(wrow) * TILES_K + k_tile);
        }
    };

#pragma unroll
    for (int s = 0; s < S; ++s) {
        stage_inputs(s, s);
        cp_commit();
    }

    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    const int grp = lane >> 2;
    const int tig = lane & 3;

#pragma unroll 1
    for (int k_tile = 0; k_tile < TILES_K; ++k_tile) {
        const int s = k_tile % S;
        if (k_tile + S <= TILES_K) { cp_wait<S - 1>(); } else { cp_wait<0>(); }
        __syncthreads();

        const auto* sA = stage_a(s);
        const auto* sW = stage_w(s);
        const auto* sM = stage_m(s);
        float block_acc[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};

#pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            unsigned a_frag[Schedule::kMmaTokens][4];
            unsigned b_frag[Schedule::kMmaRows][2];
#pragma unroll
            for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
                const int r0  = warp_token * Schedule::kWarpTokens + mt * 16 + grp;
                const int r1  = r0 + 8;
                const int c0  = k_step * 32 + tig * 4;
                const int c1  = c0 + 16;
                a_frag[mt][0] = *reinterpret_cast<const unsigned*>(sA + r0 * Schedule::kAStride + c0);
                a_frag[mt][1] = *reinterpret_cast<const unsigned*>(sA + r1 * Schedule::kAStride + c0);
                a_frag[mt][2] = *reinterpret_cast<const unsigned*>(sA + r0 * Schedule::kAStride + c1);
                a_frag[mt][3] = *reinterpret_cast<const unsigned*>(sA + r1 * Schedule::kAStride + c1);
            }
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                const int r            = warp_row * Schedule::kWarpRows + mr * 8 + grp;
                const auto meta        = sM[r];
                const int mb0          = k_step * 8 + tig;
                const int mb1          = mb0 + 4;
                const std::uint32_t e0 = ((meta >> (8 + (mb0 >> 1))) & 1u) + ((meta >> (16 + mb0)) & 1u);
                const std::uint32_t e1 = ((meta >> (8 + (mb1 >> 1))) & 1u) + ((meta >> (16 + mb1)) & 1u);
                const auto nib0 = *reinterpret_cast<const std::uint16_t*>(sW + r * Schedule::kWStride + mb0 * 2);
                const auto nib1 = *reinterpret_cast<const std::uint16_t*>(sW + r * Schedule::kWStride + mb1 * 2);
                b_frag[mr][0]   = hif4_unpack_4x_e4m3(nib0, e0);
                b_frag[mr][1]   = hif4_unpack_4x_e4m3(nib1, e1);
            }
#pragma unroll
            for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
#pragma unroll
                for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                    mma_fp8_e4m3(block_acc[mt][mr][0], block_acc[mt][mr][1], block_acc[mt][mr][2],
                                 block_acc[mt][mr][3], a_frag[mt][0], a_frag[mt][1], a_frag[mt][2],
                                 a_frag[mt][3], b_frag[mr][0], b_frag[mr][1]);
                }
            }
        }

#pragma unroll
        for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
            const int n0   = warp_row * Schedule::kWarpRows + mr * 8 + 2 * tig;
            const float s0 = hif4_e6m2_to_fp32(sM[n0] & 0xFFu);
            const float s1 = hif4_e6m2_to_fp32(sM[n0 + 1] & 0xFFu);
#pragma unroll
            for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
                accumulators[mt][mr][0] = fmaf(block_acc[mt][mr][0], s0, accumulators[mt][mr][0]);
                accumulators[mt][mr][1] = fmaf(block_acc[mt][mr][1], s1, accumulators[mt][mr][1]);
                accumulators[mt][mr][2] = fmaf(block_acc[mt][mr][2], s0, accumulators[mt][mr][2]);
                accumulators[mt][mr][3] = fmaf(block_acc[mt][mr][3], s1, accumulators[mt][mr][3]);
            }
        }

        __syncthreads();
        const int next_k_tile = k_tile + S;
        if (next_k_tile < TILES_K) {
            stage_inputs(s, next_k_tile);
            cp_commit();
        }
    }

    constexpr int output_stride = BN + 8;
    auto* shared_output         = reinterpret_cast<__nv_bfloat16*>(shared_raw);
#pragma unroll
    for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
        const int token0 = token_begin + warp_token * Schedule::kWarpTokens + mt * 16 + grp;
        const int token1 = token0 + 8;
        const float sa0  = (FullTokens || token0 < tokens) ? activation_scales[token0] : 0.0F;
        const float sa1  = (FullTokens || token1 < tokens) ? activation_scales[token1] : 0.0F;
#pragma unroll
        for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
            const int local_row0  = warp_row * Schedule::kWarpRows + mr * 8 + 2 * tig;
            const int parent_row0 = row_policy.weight_row(row_begin, local_row0);
            const int parent_row1 = row_policy.weight_row(row_begin, local_row0 + 1);
            float v00 = accumulators[mt][mr][0] * sa0;
            float v01 = accumulators[mt][mr][1] * sa0;
            float v10 = accumulators[mt][mr][2] * sa1;
            float v11 = accumulators[mt][mr][3] * sa1;
            if constexpr (FullTokens) {
                v00 = epilogue.apply(parent_row0, token0, v00);
                v01 = epilogue.apply(parent_row1, token0, v01);
                v10 = epilogue.apply(parent_row0, token1, v10);
                v11 = epilogue.apply(parent_row1, token1, v11);
            } else {
                if (token0 < tokens) {
                    v00 = epilogue.apply(parent_row0, token0, v00);
                    v01 = epilogue.apply(parent_row1, token0, v01);
                }
                if (token1 < tokens) {
                    v10 = epilogue.apply(parent_row0, token1, v10);
                    v11 = epilogue.apply(parent_row1, token1, v11);
                }
            }
            *reinterpret_cast<__nv_bfloat162*>(shared_output + (token0 - token_begin) * output_stride + local_row0) =
                __floats2bfloat162_rn(v00, v01);
            *reinterpret_cast<__nv_bfloat162*>(shared_output + (token1 - token_begin) * output_stride + local_row0) =
                __floats2bfloat162_rn(v10, v11);
        }
    }
    __syncthreads();

    constexpr int stored_rows       = PairRows ? BN / 2 : BN;
    constexpr int vectors_per_token = stored_rows / 8;
    constexpr int output_vectors    = BM * vectors_per_token;
    for (int task = tid; task < output_vectors; task += THREADS) {
        const int token_local = task / vectors_per_token;
        const int row_vector  = task - token_local * vectors_per_token;
        const int token       = token_begin + token_local;
        if constexpr (FullTokens) {
            const uint4 vals = load_vec<uint4>(shared_output + token_local * output_stride + row_vector * 8);
            if constexpr (PairRows) {
                const uint4 paired = load_vec<uint4>(shared_output + token_local * output_stride + stored_rows + row_vector * 8);
                output.store_pair_vector(row_begin + row_vector * 8, token, vals, paired);
            } else {
                output.store_vector(row_begin + row_vector * 8, token, vals);
            }
        } else if (token < tokens) {
            const uint4 vals = load_vec<uint4>(shared_output + token_local * output_stride + row_vector * 8);
            if constexpr (PairRows) {
                const uint4 paired = load_vec<uint4>(shared_output + token_local * output_stride + stored_rows + row_vector * 8);
                output.store_pair_vector(row_begin + row_vector * 8, token, vals, paired);
            } else {
                output.store_vector(row_begin + row_vector * 8, token, vals);
            }
        }
    }
}


template <class Geometry, int WarpsPerBlock, class Epilogue, class Output,
          class RowPolicy = Fp8MmaIdentityRows, bool PairRows = false>
__global__ __launch_bounds__(WarpsPerBlock * 32, 4) void hif4_mma_decode_kernel(
    const std::uint8_t* __restrict__ activation_codes, const float* __restrict__ activation_scales,
    const std::uint8_t* __restrict__ weight_codes, const std::uint32_t* __restrict__ weight_meta,
    std::int32_t tokens, Epilogue epilogue, Output output, RowPolicy row_policy = {}) {
    constexpr int TILES_K        = Geometry::kInputRows / 64;
    constexpr int rows_per_block = WarpsPerBlock * 8;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, tig = lane & 3;
    const int row_begin = static_cast<int>(blockIdx.x) * rows_per_block;

    constexpr int kMmaRows = PairRows ? 2 : 1;
    const int r0 = row_policy.weight_row(row_begin, warp * 8 + grp);
    const int r1 = PairRows ? row_policy.weight_row(row_begin, rows_per_block + warp * 8 + grp) : r0;

    const std::uint8_t* w_ptr0  = weight_codes + static_cast<std::int64_t>(r0) * (Geometry::kInputRows / 2);
    const std::uint32_t* m_ptr0 = weight_meta + static_cast<std::int64_t>(r0) * TILES_K;
    const std::uint8_t* w_ptr1  = PairRows ? (weight_codes + static_cast<std::int64_t>(r1) * (Geometry::kInputRows / 2)) : w_ptr0;
    const std::uint32_t* m_ptr1 = PairRows ? (weight_meta + static_cast<std::int64_t>(r1) * TILES_K) : m_ptr0;

    float acc[kMmaRows][4]     = {};
    const bool tok0_valid      = grp < tokens;
    const bool tok1_valid      = (grp + 8) < tokens;
    const std::uint8_t* a_ptr0 = tok0_valid ? (activation_codes + static_cast<std::int64_t>(grp) * Geometry::kInputRows) : nullptr;
    const std::uint8_t* a_ptr1 = tok1_valid ? (activation_codes + static_cast<std::int64_t>(grp + 8) * Geometry::kInputRows) : nullptr;

#pragma unroll 2
    for (int kt = 0; kt < TILES_K; ++kt) {
        const int k0 = kt * 64, base_byte = k0 >> 1, gbase = grp * 4;
        const std::uint32_t meta0 = __ldg(m_ptr0 + kt);
        const std::uint32_t meta1 = PairRows ? __ldg(m_ptr1 + kt) : 0u;
        const uint2 w0 = __ldg(reinterpret_cast<const uint2*>(w_ptr0 + base_byte + tig * 8));
        const uint2 w1 = PairRows ? __ldg(reinterpret_cast<const uint2*>(w_ptr1 + base_byte + tig * 8)) : make_uint2(0, 0);
        float blk[kMmaRows][4]    = {};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c0      = k0 + ks * 32 + tig * 4;
            const unsigned a0 = tok0_valid ? __ldg(reinterpret_cast<const unsigned*>(a_ptr0 + c0)) : 0u;
            const unsigned a1 = tok1_valid ? __ldg(reinterpret_cast<const unsigned*>(a_ptr1 + c0)) : 0u;
            const unsigned a2 = tok0_valid ? __ldg(reinterpret_cast<const unsigned*>(a_ptr0 + c0 + 16)) : 0u;
            const unsigned a3 = tok1_valid ? __ldg(reinterpret_cast<const unsigned*>(a_ptr1 + c0 + 16)) : 0u;
            const int mb0 = ks * 8 + tig, mb1 = mb0 + 4, sh = (tig & 1) * 16;
            const std::uint32_t e00 = ((meta0 >> (8 + (mb0 >> 1))) & 1u) + ((meta0 >> (16 + mb0)) & 1u);
            const std::uint32_t e01 = ((meta0 >> (8 + (mb1 >> 1))) & 1u) + ((meta0 >> (16 + mb1)) & 1u);
            const unsigned x00 = __shfl_sync(0xFFFFFFFFu, w0.x, gbase + ks * 2);
            const unsigned y00 = __shfl_sync(0xFFFFFFFFu, w0.y, gbase + ks * 2);
            const unsigned x01 = __shfl_sync(0xFFFFFFFFu, w0.x, gbase + ks * 2 + 1);
            const unsigned y01 = __shfl_sync(0xFFFFFFFFu, w0.y, gbase + ks * 2 + 1);
            const unsigned b00 = hif4_unpack_4x_e4m3((((tig & 2) ? y00 : x00) >> sh) & 0xFFFFu, e00);
            const unsigned b01 = hif4_unpack_4x_e4m3((((tig & 2) ? y01 : x01) >> sh) & 0xFFFFu, e01);
            mma_fp8_e4m3(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0, a1, a2, a3, b00, b01);
            if constexpr (PairRows) {
                const std::uint32_t e10 = ((meta1 >> (8 + (mb0 >> 1))) & 1u) + ((meta1 >> (16 + mb0)) & 1u);
                const std::uint32_t e11 = ((meta1 >> (8 + (mb1 >> 1))) & 1u) + ((meta1 >> (16 + mb1)) & 1u);
                const unsigned x10 = __shfl_sync(0xFFFFFFFFu, w1.x, gbase + ks * 2);
                const unsigned y10 = __shfl_sync(0xFFFFFFFFu, w1.y, gbase + ks * 2);
                const unsigned x11 = __shfl_sync(0xFFFFFFFFu, w1.x, gbase + ks * 2 + 1);
                const unsigned y11 = __shfl_sync(0xFFFFFFFFu, w1.y, gbase + ks * 2 + 1);
                const unsigned b10 = hif4_unpack_4x_e4m3((((tig & 2) ? y10 : x10) >> sh) & 0xFFFFu, e10);
                const unsigned b11 = hif4_unpack_4x_e4m3((((tig & 2) ? y11 : x11) >> sh) & 0xFFFFu, e11);
                mma_fp8_e4m3(blk[1][0], blk[1][1], blk[1][2], blk[1][3], a0, a1, a2, a3, b10, b11);
            }
        }
        const float s0 = hif4_e6m2_to_fp32(meta0 & 0xFFu);
        const float sw00 = __shfl_sync(0xFFFFFFFFu, s0, (2 * tig) * 4), sw01 = __shfl_sync(0xFFFFFFFFu, s0, (2 * tig + 1) * 4);
        acc[0][0] = fmaf(blk[0][0], sw00, acc[0][0]); acc[0][1] = fmaf(blk[0][1], sw01, acc[0][1]);
        acc[0][2] = fmaf(blk[0][2], sw00, acc[0][2]); acc[0][3] = fmaf(blk[0][3], sw01, acc[0][3]);
        if constexpr (PairRows) {
            const float s1 = hif4_e6m2_to_fp32(meta1 & 0xFFu);
            const float sw10 = __shfl_sync(0xFFFFFFFFu, s1, (2 * tig) * 4), sw11 = __shfl_sync(0xFFFFFFFFu, s1, (2 * tig + 1) * 4);
            acc[1][0] = fmaf(blk[1][0], sw10, acc[1][0]); acc[1][1] = fmaf(blk[1][1], sw11, acc[1][1]);
            acc[1][2] = fmaf(blk[1][2], sw10, acc[1][2]); acc[1][3] = fmaf(blk[1][3], sw11, acc[1][3]);
        }
    }
    const float sa0 = tok0_valid ? activation_scales[grp] : 0.0F, sa1 = tok1_valid ? activation_scales[grp + 8] : 0.0F;
    const int out_row0 = row_begin + warp * 8 + 2 * tig, out_row1 = out_row0 + 1;
    if constexpr (PairRows) {
        if (tok0_valid) { output.store_pair(out_row0, grp, acc[0][0] * sa0, acc[1][0] * sa0); output.store_pair(out_row1, grp, acc[0][1] * sa0, acc[1][1] * sa0); }
        if (tok1_valid) { output.store_pair(out_row0, grp + 8, acc[0][2] * sa1, acc[1][2] * sa1); output.store_pair(out_row1, grp + 8, acc[0][3] * sa1, acc[1][3] * sa1); }
    } else {
        if (tok0_valid) { output.store(out_row0, grp, epilogue.apply(out_row0, grp, acc[0][0] * sa0)); output.store(out_row1, grp, epilogue.apply(out_row1, grp, acc[0][1] * sa0)); }
        if (tok1_valid) { output.store(out_row0, grp + 8, epilogue.apply(out_row0, grp + 8, acc[0][2] * sa1)); output.store(out_row1, grp + 8, epilogue.apply(out_row1, grp + 8, acc[0][3] * sa1)); }
    }
}

} // namespace ninfer::ops::detail
