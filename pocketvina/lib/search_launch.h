// One work-item per independent search in kernel2. No OpenCL runtime needed for the geometry.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace pocketvina {
struct SearchLaunch {
    std::array<std::size_t, 2> global;
    std::array<std::size_t, 2> local;
};

inline SearchLaunch search_launch(int thread) {
    if (thread < 1000) throw std::invalid_argument("thread must be at least 1000");
    constexpr std::size_t width = 512, rows = 32, local_rows = 2;
    // Keep the original geometry through 16384. Round up by whole groups of rows
    // without adding padding to a possibly INT_MAX request.
    const auto blocks = 1 + (static_cast<std::size_t>(thread) - 1) / (width * local_rows);
    const auto height = blocks * local_rows;
    return {{width, height < rows ? rows : height}, {16, local_rows}};
}

// Keep the full row width so that global IDs (and the search seeds) are
// independent of dispatch boundaries. 8 rows = 4096 searches on AMD.
template<class Submit>
inline void submit_searches(const SearchLaunch& launch, bool amd, Submit submit) {
    const std::size_t rows = amd ? 8 : launch.global[1];
    for (std::size_t y = 0; y < launch.global[1]; y += rows) {
        const std::array<std::size_t, 2> offset{0, y};
        const std::array<std::size_t, 2> size{launch.global[0], std::min(rows, launch.global[1] - y)};
        submit(offset, size);
    }
}

inline void check_search_buffer(int thread, std::size_t item_bytes, std::uint64_t max_bytes) {
    if (static_cast<std::uint64_t>(thread) > max_bytes / item_bytes)
        throw std::runtime_error("thread exceeds the OpenCL buffer allocation limit");
}

inline void check_search_energy(float energy, int index) {
    if (!std::isfinite(energy))
        throw std::runtime_error("no finite minimum for search " + std::to_string(index));
}
}  // namespace pocketvina
