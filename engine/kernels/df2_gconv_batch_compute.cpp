// SPDX-License-Identifier: Apache-2.0
// df2_gconv_batch_compute.cpp: fp32-accumulated grouped_conv (+ optional 4-shard TP4 sum & residual add) over NT_M tiles per core.
// out[tm] = (base0 + d0[tm]) * sum(x0[tm]) + (base1 + d1[tm]) * sum(x1[tm]) (+ res[tm])
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef DF2_SWIGLU_MODE
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#endif
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x0 = 0, cb_x1 = 1, cb_b0 = 2, cb_d0 = 3, cb_b1 = 4, cb_d1 = 5, cb_res = 6, cb_out = 16;

void kernel_main() {
#ifdef DF2_SWIGLU_MODE
    // 1-op fused FP32 SwiGLU: out[tm] = silu(gate[tm]) * up[tm]
    constexpr uint32_t NT_M = get_compile_time_arg_val(0);
    binary_op_init_common(cb_x0, cb_x1, cb_out);
    CircularBuffer cx0(cb_x0), cx1(cb_x1), co(cb_out);
    for (uint32_t tm = 0; tm < NT_M; tm++) {
        cx0.wait_front(1);
        cx1.wait_front(1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_x0);
        copy_tile(cb_x0, 0, 0);
        silu_tile_init();
        silu_tile(0);
        copy_tile_to_dst_init_short(cb_x1);
        copy_tile(cb_x1, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        co.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
        cx0.pop_front(1);
        cx1.pop_front(1);
    }
#else
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(0);
    constexpr uint32_t NT_M    = get_compile_time_arg_val(1);
    constexpr uint32_t SUM_ND  = get_compile_time_arg_val(2);
    binary_op_init_common(cb_b0, cb_d0, cb_out);

    CircularBuffer cx0(cb_x0), cx1(cb_x1), cb0(cb_b0), cd0(cb_d0), cb1(cb_b1), cd1(cb_d1), co(cb_out);
    cb0.wait_front(1);
    cb1.wait_front(1);

    for (uint32_t tm = 0; tm < NT_M; tm++) {
        cx0.wait_front(SUM_ND);
        cx1.wait_front(SUM_ND);
        cd0.wait_front(1);
        cd1.wait_front(1);

        tile_regs_acquire();
        // DST1 = sum(x0), DST3 = sum(x1) using ONLY DST0..3 (fp32_dest_acc_en limits DST to 0..3!)
#ifdef DF2_GCONV_FAST
        if constexpr (SUM_ND == 4) {
            // FPU 2-call FP32 sum4 (replaces 4 copy_tile + 3 SFPU add_binary_tile + 7 inits!)
            add_tiles_init(cb_x0, cb_x0, true);
            add_tiles(cb_x0, cb_x0, 0, 1, 1);
            add_tiles(cb_x0, cb_x0, 2, 3, 1);
            add_tiles_init(cb_x1, cb_x1, true);
            add_tiles(cb_x1, cb_x1, 0, 1, 3);
            add_tiles(cb_x1, cb_x1, 2, 3, 3);
        } else {
            copy_tile_to_dst_init_short(cb_x0);
            copy_tile(cb_x0, 0, 1);
            copy_tile_to_dst_init_short(cb_x1);
            copy_tile(cb_x1, 0, 3);
        }
        // DST0 = base0 + d0 (fp32), DST2 = base1 + d1 (fp32)
        add_tiles_init(cb_b0, cb_d0, false);
        add_tiles(cb_b0, cb_d0, 0, 0, 0);
        add_tiles_init(cb_b1, cb_d1, false);
        add_tiles(cb_b1, cb_d1, 0, 0, 2);
#else
        copy_tile_to_dst_init_short(cb_x0);
        copy_tile(cb_x0, 0, 1);
        if constexpr (SUM_ND > 1) {
            for (uint32_t rk = 1; rk < SUM_ND; rk++) {
                copy_tile_to_dst_init_short(cb_x0);
                copy_tile(cb_x0, rk, 0);
                add_binary_tile_init();
                add_binary_tile(1, 0, 1);
            }
        }
        copy_tile_to_dst_init_short(cb_x1);
        copy_tile(cb_x1, 0, 3);
        if constexpr (SUM_ND > 1) {
            for (uint32_t rk = 1; rk < SUM_ND; rk++) {
                copy_tile_to_dst_init_short(cb_x1);
                copy_tile(cb_x1, rk, 0);
                add_binary_tile_init();
                add_binary_tile(3, 0, 3);
            }
        }
        // DST0 = base0 + d0 (fp32), DST2 = base1 + d1 (fp32)
        add_tiles_init(cb_b0, cb_d0);
        add_tiles(cb_b0, cb_d0, 0, 0, 0);
        add_tiles_init(cb_b1, cb_d1);
        add_tiles(cb_b1, cb_d1, 0, 0, 2);
#endif

        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        mul_binary_tile(2, 3, 2);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);

        if constexpr (HAS_RES) {
            CircularBuffer cres(cb_res);
            cres.wait_front(1);
            copy_tile_to_dst_init_short(cb_res);
            copy_tile(cb_res, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            cres.pop_front(1);
        }

        tile_regs_commit();
        co.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);

        cx0.pop_front(SUM_ND);
        cx1.pop_front(SUM_ND);
        cd0.pop_front(1);
        cd1.pop_front(1);
    }

    cb0.pop_front(1);
    cb1.pop_front(1);
#endif
}
