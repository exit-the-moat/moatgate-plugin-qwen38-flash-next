// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ple_conv_fuse_mt_compute.cpp: 80-core fused DevPLE 4-tap conv + silu + gv4 + h in FP32 DEST!
//   h_out[s, mt, c] = h[s, mt, c] + gv4[s, mt, c] + silu(sum_{k=0..3} tap_k * cw[s, k, c])
//   Single FP32 DEST pass per (s, mt), zero intermediate CB round-trips!
// CTAs: [MT_S]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_taps = 0;
constexpr uint32_t cb_cw   = 1;
constexpr uint32_t cb_gv   = 2;
constexpr uint32_t cb_h    = 3;
constexpr uint32_t cb_out  = 16;

void kernel_main() {
    constexpr uint32_t MT_S = get_compile_time_arg_val(0);

    compute_kernel_hw_startup(cb_taps, cb_cw, cb_out);
    CircularBuffer ctaps(cb_taps), ccw(cb_cw), cgv(cb_gv), ch(cb_h), cout(cb_out);

    ccw.wait_front(16);
    for (uint32_t s = 0; s < 4u; s++) {
        const uint32_t cw0 = s * 4u;
        for (uint32_t mt = 0; mt < MT_S; mt++) {
            ctaps.wait_front(4);
            cgv.wait_front(1);
            ch.wait_front(1);
            cout.reserve_back(1);

            tile_regs_acquire();
            mul_tiles_init(cb_taps, cb_cw);
            for (uint32_t k = 0; k < 4u; k++) {
                mul_tiles(cb_taps, cb_cw, k, cw0 + k, k);
            }
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 3, 2);
            add_binary_tile(0, 2, 0);
            silu_tile_init();
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (false, 8), 0, VectorMode::RC));
            copy_tile_to_dst_init_short(cb_gv);
            copy_tile(cb_gv, 0, 1);
            copy_tile_to_dst_init_short(cb_h);
            copy_tile(cb_h, 0, 2);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(0, 2, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();

            cout.push_back(1);
            ctaps.pop_front(4);
            cgv.pop_front(1);
            ch.pop_front(1);
        }
    }
    ccw.pop_front(16);
}
