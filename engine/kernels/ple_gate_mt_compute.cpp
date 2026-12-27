// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ple_gate_mt_compute.cpp: 80-core (10x8) fused DevPLE gate + rms_norm(gv4)*nc compute (FP32 DEST)!
//   Exact math matching _run_dev_ple_mt:
//     g = sum_d(h * pk * wkq) / sqrt(H) * rsqrt(mean(h^2) + eps) * rsqrt(mean(pk^2) + eps)
//     gate = sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))
//     gv4  = gate * pv
//     gvn4 = pv * (gate * rsqrt(gate^2 * mean(pv^2) + eps)) * nc
//   Blackhole A0 HW Guard: STRICTLY uses v_if (ag < eps) (NEVER sfpi::max / sfpswap!).
//
// CTAs: [MT_S, INV_H_BITS, INV_SQRT_H_BITS, EPS_BITS]
// Per-core RTAs: [cx, cy]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Runs with VectorMode::RC across all 4 faces.
// Input: DEST[2] = g. Output: DEST[2] = max(|g|, 1e-6), DEST[1] = sign(g).
// STRICTLY uses v_if (NEVER sfpi::max / sfpswap!).
FORCE_INLINE void ple_signed_sqrt_clamp_d2_to_d1() {
    const sfpi::vFloat eps  = sfpi::vFloat(1e-6f);
    const sfpi::vFloat zero = sfpi::vFloat(0.0f);
    const sfpi::vFloat one  = sfpi::vFloat(1.0f);
    const sfpi::vFloat none = sfpi::vFloat(-1.0f);
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat g  = sfpi::dst_reg[64 + d];
        sfpi::vFloat ag = sfpi::abs(g);
        v_if (ag < eps) { ag = eps; } v_endif;
        sfpi::vFloat sgn = zero;
        v_if (g > zero) { sgn = one; }
        v_elseif (g < zero) { sgn = none; }
        v_endif;
        sfpi::dst_reg[64 + d] = ag;
        sfpi::dst_reg[32 + d] = sgn;
    }
}
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_wkq     = 0;
constexpr uint32_t cb_nc      = 1;
constexpr uint32_t cb_pv      = 2;
constexpr uint32_t cb_h       = 3;
constexpr uint32_t cb_pk      = 4;
constexpr uint32_t cb_ones_c  = 5;
constexpr uint32_t cb_ones_r  = 6;
constexpr uint32_t cb_sq      = 7;   // 4 f32
constexpr uint32_t cb_p       = 8;   // 4 f32
constexpr uint32_t cb_st1     = 9;   // 8 f32
constexpr uint32_t cb_r1      = 10;  // 4 f32
constexpr uint32_t cb_st2     = 11;  // 8 f32
constexpr uint32_t cb_mv2     = 12;  // 1 f32 (UnpackToDestFp32!)
constexpr uint32_t cb_bcast   = 13;  // 2 bf16
constexpr uint32_t cb_gate_b  = 14;  // 2 bf16
constexpr uint32_t cb_scv_b   = 15;  // 2 bf16
constexpr uint32_t cb_gv_out  = 16;  // 2 bf16
constexpr uint32_t cb_gvn_out = 17;  // 2 bf16

void kernel_main() {
    constexpr uint32_t MT_S            = get_compile_time_arg_val(0);
    constexpr uint32_t INV_H_BITS      = get_compile_time_arg_val(1);
    constexpr uint32_t INV_SQRT_H_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t EPS_BITS        = get_compile_time_arg_val(3);

    const uint32_t cx = get_arg_val<uint32_t>(0);
    const uint32_t cy = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_h, cb_pk, cb_sq);
    CircularBuffer cwkq(cb_wkq), cnc(cb_nc), cpv(cb_pv), ch(cb_h), cpk(cb_pk);
    CircularBuffer cones_c(cb_ones_c), cones_r(cb_ones_r);
    CircularBuffer csq(cb_sq), cp(cb_p), cst1(cb_st1), cr1(cb_r1), cst2(cb_st2), cmv2(cb_mv2);
    CircularBuffer cbcast(cb_bcast), cgb(cb_gate_b), csb(cb_scv_b);
    CircularBuffer cgv_out(cb_gv_out), cgvn_out(cb_gvn_out);

    cwkq.wait_front(4);
    cnc.wait_front(4);
    cones_c.wait_front(1);
    if (cx == 0u) cones_r.wait_front(2);

    for (uint32_t mt = 0; mt < MT_S; mt++) {
        cpv.wait_front(1);
        for (uint32_t s = 0; s < 4u; s++) {
            const uint32_t n_stat = (s == 0u) ? 4u : 3u;

            // 1. Local elementwise squares & weighted dot: h^2, pk^2, h*pk*wkq[s], [pv^2] -> cb_sq (FP32)
            ch.wait_front(1);
            cpk.wait_front(1);
            csq.reserve_back(n_stat);
            reconfig_data_format(cb_h, cb_h);
            pack_reconfig_data_format(cb_sq);
            tile_regs_acquire();
            mul_tiles_init(cb_h, cb_h);
            mul_tiles(cb_h, cb_h, 0, 0, 0);
            mul_tiles(cb_pk, cb_pk, 0, 0, 1);
            mul_tiles(cb_h, cb_pk, 0, 0, 2);
            copy_tile_to_dst_init_short(cb_wkq);
            copy_tile(cb_wkq, s, 3);
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2);
            if (s == 0u) {
                mul_tiles_init(cb_pv, cb_pv);
                mul_tiles(cb_pv, cb_pv, 0, 0, 3);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n_stat; k++) pack_tile(k, cb_sq);
            tile_regs_release();
            csq.push_back(n_stat);
            ch.pop_front(1);
            cpk.pop_front(1);

            // 2. Local 32-col row-sums via FP32 matmul_tiles(cb_sq, cb_ones_c) -> cb_p (FP32)
            csq.wait_front(n_stat);
            cp.reserve_back(n_stat);
            reconfig_data_format(cb_ones_c, cb_sq);
            pack_reconfig_data_format(cb_p);
            matmul_init(cb_sq, cb_ones_c, cb_p);
            tile_regs_acquire();
            for (uint32_t k = 0; k < n_stat; k++) {
                matmul_tiles(cb_sq, cb_ones_c, k, 0, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n_stat; k++) pack_tile(k, cb_p);
            tile_regs_release();
            cp.push_back(n_stat);
            csq.pop_front(n_stat);

            // 3. Stage 1 row-reduce on x == 0 (10 rows -> row 0)
            if (cx == 0u) {
                cst1.wait_front(4);
                cr1.reserve_back(n_stat);
                reconfig_data_format(cb_st1, cb_ones_r);
                pack_reconfig_data_format(cb_r1);
                matmul_init(cb_ones_r, cb_st1, cb_r1);
                tile_regs_acquire();
                for (uint32_t k = 0; k < n_stat; k++) {
                    matmul_tiles(cb_ones_r, cb_st1, 0, k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < n_stat; k++) pack_tile(k, cb_r1);
                tile_regs_release();
                cr1.push_back(n_stat);
                cst1.pop_front(4);

                // 4. Stage 2 col-reduce + gate + scale_v on global leader (0, 0)
                if (cy == 0u) {
                    cst2.wait_front(4);
                    if (s > 0u) cmv2.wait_front(1);
                    cbcast.reserve_back(2);
                    if (s == 0u) cmv2.reserve_back(1);

                    reconfig_data_format(cb_st2, cb_ones_r);
                    matmul_init(cb_ones_r, cb_st2, cb_mv2);
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < n_stat; k++) {
                        matmul_tiles(cb_ones_r, cb_st2, 1, k, k);
                    }
                    if (s > 0u) {
                        reconfig_data_format_srca(cb_mv2);
                        copy_tile_to_dst_init_short(cb_mv2);
                        copy_tile(cb_mv2, 0, 3);  // DEST[3] = mean_v2
                    }
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, INV_H_BITS);
                    add_unary_tile(0, EPS_BITS);
                    mul_unary_tile(1, INV_H_BITS);
                    add_unary_tile(1, EPS_BITS);
                    mul_unary_tile(2, INV_SQRT_H_BITS);
                    if (s == 0u) {
                        mul_unary_tile(3, INV_H_BITS);  // DEST[3] = mean_v2
                    }
                    rsqrt_tile_init();
                    rsqrt_tile(0);  // inv_h
                    rsqrt_tile(1);  // inv_k
                    mul_binary_tile_init();
                    mul_binary_tile(2, 0, 2);
                    mul_binary_tile(2, 1, 2);  // DEST[2] = g
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ckernel::sfpu::ple_signed_sqrt_clamp_d2_to_d1, 0, VectorMode::RC)));
                    sqrt_tile_init();
                    sqrt_tile(2);  // sqrt(max(|g|, 1e-6))
                    mul_binary_tile_init();
                    mul_binary_tile(2, 1, 2);  // sign(g) * sqrt(...)
                    sigmoid_tile_init();
                    sigmoid_tile(2);  // DEST[2] = gate

                    // scale_v = gate * rsqrt(gate^2 * mean_v2 + eps) in DEST[0]
                    mul_binary_tile_init();
                    mul_binary_tile(2, 2, 0);
                    mul_binary_tile(0, 3, 0);
                    binop_with_scalar_tile_init();
                    add_unary_tile(0, EPS_BITS);
                    rsqrt_tile_init();
                    rsqrt_tile(0);
                    mul_binary_tile_init();
                    mul_binary_tile(2, 0, 0);  // DEST[0] = scale_v

                    tile_regs_commit();
                    tile_regs_wait();
                    if (s == 0u) {
                        pack_reconfig_data_format(cb_mv2);
                        pack_tile(3, cb_mv2);
                        cmv2.push_back(1);
                    }
                    pack_reconfig_data_format(cb_bcast);
                    pack_tile(2, cb_bcast);  // cb_bcast[0] = gate
                    pack_tile(0, cb_bcast);  // cb_bcast[1] = scale_v
                    tile_regs_release();

                    cbcast.push_back(2);
                    cst2.pop_front(4);
                    if (s == 3u) cmv2.pop_front(1);
                }
            }

            // 5. All 80 cores compute gv4 = pv * gate and gvn4 = (pv * scale_v) * nc[s]
            cgb.wait_front(1);
            csb.wait_front(1);
            cgv_out.reserve_back(1);
            cgvn_out.reserve_back(1);
            reconfig_data_format(cb_gate_b, cb_pv);
            pack_reconfig_data_format(cb_gv_out);
            tile_regs_acquire();
            mul_tiles_init(cb_pv, cb_gate_b);
            mul_tiles(cb_pv, cb_gate_b, 0, 0, 0);  // DEST[0] = gv4
            mul_tiles(cb_pv, cb_scv_b,  0, 0, 1);  // DEST[1] = pv * scale_v
            copy_tile_to_dst_init_short(cb_nc);
            copy_tile(cb_nc, s, 2);                // DEST[2] = nc[s]
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);              // DEST[1] = gvn4
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_gv_out);
            pack_tile(1, cb_gvn_out);
            tile_regs_release();
            cgv_out.push_back(1);
            cgvn_out.push_back(1);
            cgb.pop_front(1);
            csb.pop_front(1);
        }
        cpv.pop_front(1);
    }

    cwkq.pop_front(4);
    cnc.pop_front(4);
    cones_c.pop_front(1);
    if (cx == 0u) cones_r.pop_front(2);
}
