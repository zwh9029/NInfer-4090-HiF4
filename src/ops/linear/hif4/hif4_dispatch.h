#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

bool is_hif4_linear_problem(std::int32_t output_rows, std::int32_t input_rows) noexcept;

std::size_t hif4_a8_workspace_capacity_bytes(std::int32_t max_tokens, std::int32_t input_rows);

void hif4_linear_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                          WorkspaceArena* workspace, cudaStream_t stream);

void hif4_linear_add_dispatch(const Tensor& x, const Weight& weight, Tensor& residual,
                              LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream);

void hif4_linear_swiglu_dispatch(const Tensor& x, const Weight& weight, Tensor& out,
                                 LinearPolicy policy, WorkspaceArena& workspace,
                                 cudaStream_t stream);

void hif4_gdn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                             LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream);

void hif4_attn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& k,
                              Tensor& gate, Tensor& v, LinearPolicy policy,
                              WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
