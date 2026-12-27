// SPDX-License-Identifier: Apache-2.0
// ple_u8_tilize_mt_compute.cpp: Hardware tilize_block(cb_in, HT_BLK=4, cb_out) for 80/110-core PLE u8->bf16.
// Compile-time args: [NT, HT_BLK, NC]
// Common runtime args: [MT]
// Per-core runtime args: [me]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in  = 0;
constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT      = get_compile_time_arg_val(0);
    constexpr uint32_t HT_BLK  = get_compile_time_arg_val(1);
    constexpr uint32_t NC      = get_compile_time_arg_val(2);
    constexpr uint32_t NSTRIPS = NT / HT_BLK;

    const uint32_t MT = get_common_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(0);

    const uint32_t njobs = MT * NSTRIPS;
    const uint32_t per   = njobs / NC;
    const uint32_t rem   = njobs - per * NC;
    const uint32_t nj    = per + (me < rem ? 1u : 0u);
    if (nj == 0u) return;

    CircularBuffer cin(cb_in), cout(cb_out);
    compute_kernel_hw_startup(cb_in, cb_out);
    tilize_init(cb_in, HT_BLK, cb_out);
    for (uint32_t j = 0u; j < nj; j++) {
        cin.wait_front(HT_BLK);
        cout.reserve_back(HT_BLK);
        tilize_block(cb_in, HT_BLK, cb_out);
        cout.push_back(HT_BLK);
        cin.pop_front(HT_BLK);
    }
    tilize_uninit(cb_in, cb_out);
}
