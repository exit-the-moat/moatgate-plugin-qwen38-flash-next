// SPDX-License-Identifier: Apache-2.0
// ag4_edm_mt_bf8_compute.cpp: Opt-in Q4_HC2MT_AG4_BF8=1 on-the-fly bf16 -> bfloat8_b wire packer on idle EDM TRISCs (9,0)..(9,3).
// Reads 4 bf16 tiles from CB0, copies through DST, and packs 4 bfloat8_b tiles (4 * 1088 = 4352 B) into CB3.
// Per-core runtime args: [tx_range] (returns immediately when tx_range == 0 on open-line endpoints!).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    const uint32_t tx_range = get_arg_val<uint32_t>(0);
    if (tx_range == 0u) {
        return;
    }
    constexpr uint32_t N_BATCH = MT * 10u;  // 40 tiles/mt per EDM core / 4 tiles per batch = 10 batches/mt

    compute_kernel_hw_startup(0, 3);
    copy_tile_to_dst_init_short(0);

    for (uint32_t b = 0u; b < N_BATCH; b++) {
        cb_wait_front(0, 4);
        cb_reserve_back(3, 4);
        tile_regs_acquire();
        for (uint32_t k = 0u; k < 4u; k++) {
            copy_tile(0, k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0u; k < 4u; k++) {
            pack_tile(k, 3);
        }
        tile_regs_release();
        cb_push_back(3, 4);
        cb_pop_front(0, 4);
    }
}
