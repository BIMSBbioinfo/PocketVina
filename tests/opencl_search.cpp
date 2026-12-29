// Exercise the real kernel entry point with host IDs and a deterministic stand-in
// for the optimizer. This checks indexing, not GPU code generation or scoring.
#include "search_launch.h"
#include "kernel2.h"
#include <cassert>
#include <climits>
#include <cmath>
#include <vector>

static std::size_t x, y, width;
static std::size_t get_global_id(int d) { return d ? y : x; }
static std::size_t get_global_size(int d) { assert(d == 0); return width; }

static std::vector<int> visits;
static int expected_map;
static bool invalid;
static void visited_init(visited_cl* v) { v->p = 0; }
template<class... Args>
static void mutate_conf_cl(int map, output_type_cl* pose, Args&&...) {
    assert(map == expected_map);
    ++visits.at(static_cast<std::size_t>(pose->position[0]));
    pose->e = invalid ? NAN : pose->position[0];
}
template<class... Args> static void bfgs(Args&&...) {}
template<class... Args> static void rilc_bfgs(Args&&...) {}
template<class... Args> static void set(Args&&...) {}

#define __kernel
#define __global
#define __private
#include "code_head.cl"
#define ulong std::uint64_t
#include "kernel2.cl"
static_assert(sizeof(search_state) < sizeof(lig_pairs_cl), "do not copy the pair table per search");
#undef ulong

static void exercise(int count) {
    const auto launch = pocketvina::search_launch(count);
    width = launch.global[0];
    const auto height = launch.global[1];
    assert(width == 512 && (count > 16384 || height == 32));
    assert(width % launch.local[0] == 0 && height % launch.local[1] == 0);
    assert(count <= 16384 || width * height < static_cast<std::size_t>(count) + 1024);
    mis_cl mis{};
    mis.thread = count;
    mis.total_wi = 1024 * 1024; // old device limit must not control coverage
    random_maps maps{};
    m_cl model{};
    std::vector<output_type_cl> input(count), output(width * height);
    std::vector<ligand_atom_coords_cl> coords(width * height);
    visits.assign(count, 0);
    for (int i = 0; i < count; ++i) input[i].position[0] = static_cast<float>(i);
    for (auto& pose : output) pose.e = -1;
    for (bool amd : {false, true}) {
        std::fill(visits.begin(), visits.end(), 0);
        std::size_t next = 0;
        pocketvina::submit_searches(launch, amd, [&](const auto& offset, const auto& size) {
            assert(offset[0] == 0 && size[0] == width && offset[1] == next);
            assert(size[1] && size[1] % launch.local[1] == 0);
            if (amd) assert(size[0] * size[1] <= 4096);
            else assert(size == launch.global);
            next += size[1];
            for (y = offset[1]; y < next; ++y) {
                for (x = 0; x < width; ++x) {
                    expected_map = (y * width + x) % MAX_NUM_OF_RANDOM_MAP;
                    kernel2_single(input.data(), &model, nullptr, nullptr, &maps, coords.data(),
                                   output.data(), &mis, 0, 1, 1, 1);
                }
            }
        });
        assert(next == height);
        for (int i = 0; i < count; ++i) {
            assert(visits[i] == 1);
            assert(output.at(i).e == static_cast<float>(i));
        }
        for (std::size_t i = count; i < output.size(); ++i) assert(output[i].e == -1);
    }

    invalid = true;
    x = y = expected_map = 0;
    kernel2_single(input.data(), &model, nullptr, nullptr, &maps, coords.data(),
                   output.data(), &mis, 0, 1, 1, 0);
    try {
        pocketvina::check_search_energy(output[0].e, 0);
        assert(false);
    } catch (const std::runtime_error&) {}
    pocketvina::check_search_energy(output[1].e, 1);
    invalid = false;
}

int main() {
    try {
        pocketvina::search_launch(999);
        assert(false);
    } catch (const std::invalid_argument&) {}
    for (int n : {1000, 4095, 4096, 4097, 8000, 16383, 16384, 16385, 17408, 17409, 20000, 32769})
        exercise(n);
    const auto largest = pocketvina::search_launch(INT_MAX);
    assert(largest.global[0] * largest.global[1] == std::size_t(INT_MAX) + 1);
    // Independent modular arithmetic, including products that overflow a 32-bit index.
    for (int depth : {1, 2, 131073, INT_MAX}) {
        constexpr int m = MAX_NUM_OF_RANDOM_MAP;
        const int expected = (((INT_MAX - 1) % m) * (depth % m) + (depth - 1) % m) % m;
        assert(search_map_index(INT_MAX - 1, depth, depth - 1) == expected);
    }
    pocketvina::check_search_buffer(1000, 16, 16000);
    try {
        pocketvina::check_search_buffer(INT_MAX, sizeof(ligand_atom_coords_cl), UINT32_MAX);
        assert(false);
    } catch (const std::runtime_error&) {}
}
