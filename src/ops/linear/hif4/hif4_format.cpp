#include "ops/linear/hif4/hif4_format.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return ((v + a - 1) / a) * a; }

} // namespace

Hif4WeightGeometry validate_hif4_weight(const Weight& weight, const char* operation) {
    if (weight.n <= 0 || weight.k <= 0 || (weight.k % 64) != 0) {
        throw std::invalid_argument(std::string(operation) + ": HiF4 shape must have K % 64 == 0");
    }
    const auto n = static_cast<std::uint64_t>(weight.n);
    const auto k = static_cast<std::uint64_t>(weight.k);
    Hif4WeightGeometry g{};
    g.code_plane_bytes       = n * (k / 2);
    g.meta_plane_offset      = align_up(g.code_plane_bytes, 256);
    g.meta_plane_bytes       = n * (k / 64) * 4;
    g.required_payload_bytes = g.meta_plane_offset + g.meta_plane_bytes;

    if (weight.qtype != QType::HIF4_G64 || weight.layout != QuantLayout::Hif4G64 ||
        weight.group_size != 64 || weight.group != 64 || weight.ndim != 2 ||
        weight.shape[0] != weight.n || weight.shape[1] != weight.k ||
        weight.payload == nullptr || weight.qdata == nullptr || weight.scales == nullptr ||
        weight.qhigh != nullptr || weight.high_plane_bytes != 0 ||
        weight.payload_bytes < g.required_payload_bytes ||
        !aligned_to(weight.qdata, 16) || !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string(operation) + ": invalid HiF4 weight");
    }
    const auto* payload = static_cast<const std::byte*>(weight.payload);
    if (weight.qdata != payload || weight.scales != payload + g.meta_plane_offset) {
        throw std::invalid_argument(std::string(operation) + ": invalid HiF4 plane geometry");
    }
    return g;
}

} // namespace ninfer::ops::detail
