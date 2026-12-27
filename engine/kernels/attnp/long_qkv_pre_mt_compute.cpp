// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// long_qkv_pre_mt_compute.cpp: Multi-iteration RMSNorm + 64-dim HF partial RoPE (loads w & ones ONCE!).
// Compile-time args: [INV_D, NORM_EPS_BITS, NT, M_ROWS, ROW_STRIDE]
// Per-core runtime args: [srow0]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_cs = 2, cb_ones = 3, cb_out = 16, cb_sq = 24, cb_r = 25, cb_t = 26, cb_n = 27;

void kernel_main() {
    constexpr uint32_t INV_D         = get_compile_time_arg_val(0);
    constexpr uint32_t NORM_EPS_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t NT            = get_compile_time_arg_val(2);
    constexpr uint32_t M_ROWS        = get_compile_time_arg_val(3);
    constexpr uint32_t ROW_STRIDE    = get_compile_time_arg_val(4);
    const uint32_t srow0             = get_arg_val<uint32_t>(0);
    if (srow0 >= M_ROWS) return;

    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    CircularBuffer x(cb_x), w(cb_w), cs(cb_cs), ones(cb_ones), out(cb_out), sq(cb_sq), r(cb_r), t(cb_t), n(cb_n);
    w.wait_front(NT);
    ones.wait_front(1);

    for (uint32_t srow = srow0; srow < M_ROWS; srow += ROW_STRIDE) {
        x.wait_front(NT);
        cs.wait_front(4);

        sq.reserve_back(NT);
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_sq);
        mul_tiles_init(cb_x, cb_x);
        for (uint32_t j = 0; j < NT; j++) {
            tile_regs_acquire();
            mul_tiles(cb_x, cb_x, j, j, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sq);
            tile_regs_release();
        }
        sq.push_back(NT);
        sq.wait_front(NT);

        r.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
        pack_reconfig_data_format(cb_r);
        matmul_init(cb_sq, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t j = 0; j < NT; j++) {
            matmul_tiles(cb_sq, cb_ones, j, 0, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_D);
        add_unary_tile(0, NORM_EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_r);
        tile_regs_release();
        r.push_back(1);
        sq.pop_front(NT);
        r.wait_front(1);

        t.reserve_back(NT);
        reconfig_data_format(cb_x, cb_r);
        pack_reconfig_data_format(cb_t);
        mul_tiles_init(cb_x, cb_r);
        for (uint32_t j = 0; j < NT; j++) {
            tile_regs_acquire();
            mul_tiles(cb_x, cb_r, j, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_t);
            tile_regs_release();
        }
        t.push_back(NT);
        t.wait_front(NT);

        n.reserve_back(NT);
        reconfig_data_format(cb_t, cb_w);
        pack_reconfig_data_format(cb_n);
        mul_bcast_rows_init_short(cb_t, cb_w);
        for (uint32_t j = 0; j < NT; j++) {
            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_t, cb_w, j, j, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_n);
            tile_regs_release();
        }
        n.push_back(NT);
        t.pop_front(NT);
        x.pop_front(NT);
        r.pop_front(1);
        n.wait_front(NT);

        out.reserve_back(NT);
        pack_reconfig_data_format(cb_out);
        for (uint32_t k = 0; k < 2; k++) {
            tile_regs_acquire();
            reconfig_data_format(cb_n, cb_cs);
            mul_bcast_rows_init_short(cb_n, cb_cs);
            mul_tiles_bcast_rows(cb_n, cb_cs, k, k, 0);
            mul_tiles_bcast_rows(cb_n, cb_cs, 1 - k, 2 + k, 1);
            if (k == 0) {
                sub_binary_tile_init();
                sub_binary_tile(0, 1, 0);
            } else {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        reconfig_data_format_srca(cb_n);
        copy_tile_to_dst_init_short(cb_n);
        for (uint32_t j = 2; j < NT; j++) {
            tile_regs_acquire();
            copy_tile(cb_n, j, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        out.push_back(NT);
        n.pop_front(NT);
        cs.pop_front(4);
    }

    w.pop_front(NT);
    ones.pop_front(1);
}
