// SPDX-License-Identifier: Apache-2.0
// df2_lmh_compute.cpp: Multi-tile (LMH_MT = 1..4 or 8) DFlash2 LMHead compute kernel.
// For LMH_MT <= 4: 1 pass over cb_w (4 FP32 DST regs).
// For LMH_MT == 8: 2x 4-tile passes while cb_w stays resident in L1 (1 DRAM weight load for all 256 rows!).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_out = 16;

#ifndef LMH_AF
#define LMH_AF 88
#endif
#ifndef LMH_MT
#define LMH_MT 4
#endif

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t BK = get_compile_time_arg_val(1);
    (void)BK;
    const uint32_t nn = get_arg_val<uint32_t>(0);
    constexpr uint32_t J = KT / 8;
    constexpr uint32_t CHUNK = (LMH_MT > 4) ? 4 : LMH_MT;
    constexpr uint32_t NPASS = (LMH_MT > 4) ? 2 : 1;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    CircularBuffer cx(cb_x), cw(cb_w), cw2(cb_w2), co(cb_out);
    cx.wait_front(KT * LMH_MT);
    reconfig_data_format(cb_w, cb_x);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_x, cb_w, 0);

    const uint32_t na = (((nn * LMH_AF + 50) / 100) > (nn + 1) / 2 ? ((nn * LMH_AF + 50) / 100) : (nn + 1) / 2);
    const uint32_t nb = nn - na;
    for (uint32_t m = 0; m < nn; m++) {
        const bool fromB = (m < 2 * nb) && ((m & 1u) == 1u);
        CircularBuffer& c = fromB ? cw2 : cw;
        const uint32_t cid = fromB ? cb_w2 : cb_w;
        c.wait_front(KT);
        for (uint32_t pass = 0; pass < NPASS; pass++) {
            tile_regs_acquire();
            for (uint32_t mt = 0; mt < CHUNK; mt++) {
                const uint32_t x_off = (pass * CHUNK + mt) * KT;
                for (uint32_t k = 0; k < KT; k++) {
                    matmul_tiles(cb_x, cid, x_off + k, (k & 7u) * J + (k >> 3), mt);
                }
            }
            tile_regs_commit();
            co.reserve_back(CHUNK);
            tile_regs_wait();
            for (uint32_t mt = 0; mt < CHUNK; mt++) {
                pack_tile(mt, cb_out);
            }
            tile_regs_release();
            co.push_back(CHUNK);
        }
        c.pop_front(KT);
    }
}
