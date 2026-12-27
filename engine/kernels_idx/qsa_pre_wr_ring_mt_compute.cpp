// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_pre_wr_ring_mt_compute.cpp: R2-2c Fused pre_tiled + kv_write_mt + ring_pack_mt Compute Kernel!
//   MODE_C == 0 (Q / QI cores): Full-tile HiFi4 FP32-DEST RMSNorm + 64-dim HF Partial RoPE -> cb_out (bf16).
//   MODE_C == 1 (K + K-write cores): Full-tile RMSNorm + RoPE -> cb_out (bf16) -> bit-exact bfloat8_b pack -> cb_pk (bf8)!
//   MODE_C == 2 (V-write / V+Ring cores): Bit-exact 8-tile cb_x (bf16) -> cb_pk (bfloat8_b) packer!
//
// Compile-time args: [MODE_C, INV_D, NORM_EPS_BITS, NT]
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

namespace {
constexpr uint32_t cb_x    = 0u;
constexpr uint32_t cb_w    = 1u;
constexpr uint32_t cb_cs   = 2u;
constexpr uint32_t cb_ones = 3u;
constexpr uint32_t cb_out  = 16u;
constexpr uint32_t cb_pk   = 17u;
constexpr uint32_t cb_sq   = 24u;
constexpr uint32_t cb_r    = 25u;
constexpr uint32_t cb_t    = 26u;
constexpr uint32_t cb_n    = 27u;
} // namespace

template <uint32_t MODE_C, uint32_t INV_D, uint32_t NORM_EPS_BITS, uint32_t NT>
FORCE_INLINE void run_pre_wr_ring_compute() {

    if constexpr (MODE_C == 2u) {
        // V-write / V+Ring cores: exact 8-tile bf16 -> bfloat8_b pack (matches qsa_write_decode_blk4_compute.cpp)
        CircularBuffer x(cb_x), pk(cb_pk);
        compute_kernel_hw_startup(cb_x, cb_pk);
        copy_tile_to_dst_init_short(cb_x);

        x.wait_front(NT);
        pk.reserve_back(NT);
        for (uint32_t d = 0u; d < NT; d += 4u) {
            tile_regs_acquire();
            for (uint32_t k = 0u; k < 4u; ++k) {
                copy_tile(cb_x, d + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0u; k < 4u; ++k) {
                pack_tile(k, cb_pk);
            }
            tile_regs_release();
        }
        x.pop_front(NT);
        pk.push_back(NT);
    } else {
        compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    CircularBuffer x(cb_x), w(cb_w), cs(cb_cs), ones(cb_ones), out(cb_out);
    CircularBuffer sq(cb_sq), r(cb_r), t(cb_t), n(cb_n);

    w.wait_front(NT);
    ones.wait_front(1);
    x.wait_front(NT);
    cs.wait_front(4);

    // 1) sq[0..NT-1] = x * x (bf16 * bf16 -> fp32, 4 tiles/acquire!)
    sq.reserve_back(NT);
    reconfig_data_format(cb_x, cb_x);
    pack_reconfig_data_format(cb_sq);
    mul_tiles_init(cb_x, cb_x);
    for (uint32_t j0 = 0; j0 < NT; j0 += 4u) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4u; ++i) {
            mul_tiles(cb_x, cb_x, j0 + i, j0 + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4u; ++i) {
            pack_tile(i, cb_sq);
        }
        tile_regs_release();
    }
    sq.push_back(NT);
    sq.wait_front(NT);

    // 2) r = rsqrt(rowsum(sq) * INV_D + eps) (fp32 @ bf16 -> fp32, broadcast across all 32 cols!)
    r.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
    pack_reconfig_data_format(cb_r);
    matmul_init(cb_sq, cb_ones, 0);
    tile_regs_acquire();
    for (uint32_t j = 0; j < NT; ++j) {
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

    // 3) t[0..NT-1] = x * r (bf16 * fp32 -> fp32, 4 tiles/acquire!)
    t.reserve_back(NT);
    reconfig_data_format(cb_x, cb_r);
    pack_reconfig_data_format(cb_t);
    mul_tiles_init(cb_x, cb_r);
    for (uint32_t j0 = 0; j0 < NT; j0 += 4u) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4u; ++i) {
            mul_tiles(cb_x, cb_r, j0 + i, 0, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4u; ++i) {
            pack_tile(i, cb_t);
        }
        tile_regs_release();
    }
    t.push_back(NT);
    x.pop_front(NT);
    r.pop_front(1);
    t.wait_front(NT);

    // 4) n[0..1] = t[0..1] * w[0..1] (fp32 * bf16 -> fp32; only first 2 tiles need RoPE!)
    n.reserve_back(2);
    reconfig_data_format(cb_t, cb_w);
    pack_reconfig_data_format(cb_n);
    mul_bcast_rows_init_short(cb_t, cb_w);
    tile_regs_acquire();
    mul_tiles_bcast_rows(cb_t, cb_w, 0, 0, 0);
    mul_tiles_bcast_rows(cb_t, cb_w, 1, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_n);
    pack_tile(1, cb_n);
    tile_regs_release();
    n.push_back(2);
    n.wait_front(2);

    // 5) Fused 64-dim RoPE for j=0,1 in ONE acquire + direct t[2..NT-1]*w[2..NT-1] -> cb_out (bf16)!
    out.reserve_back(NT);
    reconfig_data_format(cb_n, cb_cs);
    pack_reconfig_data_format(cb_out);
    mul_tiles_init(cb_n, cb_cs);
    tile_regs_acquire();
    mul_tiles(cb_n, cb_cs, 0, 0, 0); // n0 * cos0
    mul_tiles(cb_n, cb_cs, 1, 2, 1); // n1 * sin0
    mul_tiles(cb_n, cb_cs, 1, 1, 2); // n1 * cos1
    mul_tiles(cb_n, cb_cs, 0, 3, 3); // n0 * sin1
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);        // out0 = n0*cos0 - n1*sin0
    add_binary_tile_init();
    add_binary_tile(2, 3, 2);        // out1 = n1*cos1 + n0*sin1
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    pack_tile(2, cb_out);
    tile_regs_release();
    n.pop_front(2);
    cs.pop_front(4);

    mul_bcast_rows_init_short(cb_t, cb_w);
    for (uint32_t j0 = 2u; j0 < NT; j0 += 4u) {
        const uint32_t cnt = (NT - j0 < 4u) ? (NT - j0) : 4u;
        tile_regs_acquire();
        for (uint32_t i = 0; i < cnt; ++i) {
            mul_tiles_bcast_rows(cb_t, cb_w, j0 + i, j0 + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < cnt; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
    }
    out.push_back(NT);
    t.pop_front(NT);
    w.pop_front(NT);
    ones.pop_front(1);

    if constexpr (MODE_C == 1u) {
        // K + K-write cores: bit-exact bf16 -> bfloat8_b repack in L1 (0 DRAM round-trip for k_all!)
        CircularBuffer pk(cb_pk);
        out.wait_front(NT);
        pk.reserve_back(NT);
        reconfig_data_format(cb_out, cb_out);
        pack_reconfig_data_format(cb_pk);
        copy_tile_to_dst_init_short(cb_out);
        for (uint32_t d = 0u; d < NT; d += 4u) {
            tile_regs_acquire();
            for (uint32_t i = 0u; i < 4u; ++i) {
                copy_tile(cb_out, d + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0u; i < 4u; ++i) {
                pack_tile(i, cb_pk);
            }
            tile_regs_release();
        }
        out.pop_front(NT);
        pk.push_back(NT);
    }
    }
}

void kernel_main() {
    constexpr uint32_t MODE_C        = get_compile_time_arg_val(0);
    constexpr uint32_t INV_D         = get_compile_time_arg_val(1);
    constexpr uint32_t NORM_EPS_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t NT            = get_compile_time_arg_val(3);
    run_pre_wr_ring_compute<MODE_C, INV_D, NORM_EPS_BITS, NT>();
}
