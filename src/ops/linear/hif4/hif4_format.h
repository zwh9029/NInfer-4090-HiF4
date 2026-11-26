#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace ninfer::ops::detail {

struct Hif4WeightGeometry {
    std::uint64_t code_plane_bytes       = 0;
    std::uint64_t meta_plane_offset      = 0;
    std::uint64_t meta_plane_bytes       = 0;
    std::uint64_t required_payload_bytes = 0;
};

Hif4WeightGeometry validate_hif4_weight(const Weight& weight, const char* operation);

} // namespace ninfer::ops::detail
