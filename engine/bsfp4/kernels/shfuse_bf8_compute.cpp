// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// shfuse_bf8_compute.cpp: 1-Program Generalized Fused BF8 TPShared Compute (SwiGLU + sigmoid gate).
// Supports H=2048 & H=2560, arbitrary IT (4, 5, 8, 10, 11, 16, 20...), and MT=1..4 (M=1..128).
//
// CTAs: [IT, KS, KS_SG, N_KRED_CB, MT]
// Per-core RTA: [has_p1, is_sg, has_p2, k_cnt, is_red]

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

template <MathFidelity F, uint32_t TR = 0>
inline void mmfb_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t rt, uint32_t kt) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR, ct, rt)));
}

template <MathFidelity F>
inline void mmfb(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, ct, rt)));
}

constexpr uint32_t cb_x       = 0;
constexpr uint32_t cb_w1      = 1;
constexpr uint32_t cb_p1      = 2;
constexpr uint32_t cb_kred    = 3;
constexpr uint32_t cb_a_out   = 4;
constexpr uint32_t cb_act_all = 5;
constexpr uint32_t cb_w2      = 6;
constexpr uint32_t cb_out     = 16;

void kernel_main() {
    constexpr uint32_t IT        = get_compile_time_arg_val(0);
    constexpr uint32_t KS        = get_compile_time_arg_val(1);
    constexpr uint32_t KS_SG     = get_compile_time_arg_val(2);
    constexpr uint32_t N_KRED_CB = get_compile_time_arg_val(3);
    constexpr uint32_t MT        = get_compile_time_arg_val(4);

    const uint32_t has_p1 = get_arg_val<uint32_t>(0);
    const uint32_t is_sg  = get_arg_val<uint32_t>(1);
    const uint32_t has_p2 = get_arg_val<uint32_t>(2);
    const uint32_t k_cnt  = get_arg_val<uint32_t>(3);
    const uint32_t is_red = get_arg_val<uint32_t>(4);

#ifdef SHFUSE_BF8_LOFI
    constexpr MathFidelity MF = MathFidelity::LoFi;
#elif defined(SHFUSE_BF8_HIFI2)
    constexpr MathFidelity MF = MathFidelity::HiFi2;
#else
    constexpr MathFidelity MF = MathFidelity::HiFi4;
#endif

    CircularBuffer cx(cb_x), cw1(cb_w1), cp1(cb_p1), ckred(cb_kred);
    CircularBuffer caout(cb_a_out), cact(cb_act_all), cw2(cb_w2), cout(cb_out);

    compute_kernel_hw_startup(cb_x, cb_w1);

    // =========================================================================
    // PHASE 1: K-split partial matmul x[0..MT-1, k_start..+k_cnt] @ W_p1[col, k_start..+k_cnt]
    // All MT<=4 accumulators stay resident in FP32 DST 0..MT-1 -> W_p1 streamed ONCE!
    // =========================================================================
    if (has_p1) {
        reconfig_data_format(cb_w1, cb_x);
        mmfb_init<MF, 0>(cb_x, cb_w1, 1, 1, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < k_cnt; ) {
            const uint32_t c = (k_cnt - k >= 4u) ? 4u : (k_cnt - k);
            const uint32_t cx_n = c * MT;
            cx.wait_front(cx_n);
            cw1.wait_front(c);
            for (uint32_t j = 0; j < c; j++) {
                for (uint32_t mt = 0; mt < MT; mt++) {
                    mmfb<MF>(cb_x, cb_w1, j * MT + mt, j, mt, 1, 1, 1);
                }
            }
            cx.pop_front(cx_n);
            cw1.pop_front(c);
            k += c;
        }
        tile_regs_commit();
        cp1.reserve_back(MT);
        tile_regs_wait();
        pack_reconfig_data_format(cb_p1);
        for (uint32_t mt = 0; mt < MT; mt++) {
            pack_tile(mt, cb_p1);
        }
        tile_regs_release();
        cp1.push_back(MT);

        // =====================================================================
        // PHASE 1 REDUCTION + SwiGLU (R_i) or Sigmoid (S_0) ALL IN FP32 DEST
        // =====================================================================
        if (is_red) {
            cp1.wait_front(MT);
            ckred.wait_front(N_KRED_CB * MT);
            reconfig_data_format(cb_p1, cb_p1);
            caout.reserve_back(MT);
            for (uint32_t mt = 0; mt < MT; mt++) {
                tile_regs_acquire();
                copy_tile_init(cb_p1);
                copy_tile(cb_p1, mt, 0);

                if (is_sg) {
                    for (uint32_t s = 0; s < KS_SG - 1u; s++) {
                        copy_tile_init(cb_kred);
                        copy_tile(cb_kred, s * MT + mt, 1);
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);
                    }
                    sigmoid_tile_init();
                    sigmoid_tile(0);
                } else {
                    for (uint32_t s = 0; s < KS - 1u; s++) {
                        copy_tile_init(cb_kred);
                        copy_tile(cb_kred, s * MT + mt, 1);
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);
                    }
                    silu_tile_init();
                    silu_tile(0);

                    copy_tile_init(cb_kred);
                    copy_tile(cb_kred, (KS - 1u) * MT + mt, 1);
                    for (uint32_t s = 1u; s < KS; s++) {
                        copy_tile_init(cb_kred);
                        copy_tile(cb_kred, (KS - 1u + s) * MT + mt, 2);
                        add_binary_tile_init();
                        add_binary_tile(1, 2, 1);
                    }
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                }

                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_a_out);
                pack_tile(0, cb_a_out);
                tile_regs_release();
            }
            caout.push_back(MT);
            cp1.pop_front(MT);
            ckred.pop_front(N_KRED_CB * MT);
        }
    }

    if (!has_p2) {
        return;
    }

    // =========================================================================
    // PHASE 2 (HT spread10 cores): (a[0..IT-1, m] @ W_p2[:, ht]) * s[m] -> out[m, ht]
    // MT<=4 (DST_SYNC_HALF, 4 FP32 regs): 2 M-tiles/acquire (DST 0..1 acc, 2..3 s).
    // MT=5..8 (DST_SYNC_FULL, 8 FP32 regs): 4 M-tiles/acquire (DST 0..3 acc, 4..7 s).
    // =========================================================================
    constexpr uint32_t ACT_TILES = (IT + 1u) * MT;
    constexpr uint32_t M2_STEP   = (MT > 4u) ? 4u : 2u;
    cact.wait_front(ACT_TILES);
    cw2.wait_front(IT);
    for (uint32_t m0 = 0; m0 < MT; m0 += M2_STEP) {
        const uint32_t m_cnt = (MT - m0 >= M2_STEP) ? M2_STEP : (MT - m0);
        reconfig_data_format(cb_w2, cb_act_all);
        mmfb_init<MF, 0>(cb_act_all, cb_w2, 1, 1, 1);
        tile_regs_acquire();
        for (uint32_t i = 0; i < IT; i++) {
            for (uint32_t dm = 0; dm < m_cnt; dm++) {
                mmfb<MF>(cb_act_all, cb_w2, i * MT + (m0 + dm), i, dm, 1, 1, 1);
            }
        }
        reconfig_data_format(cb_act_all, cb_act_all);
        copy_tile_init(cb_act_all);
        for (uint32_t dm = 0; dm < m_cnt; dm++) {
            copy_tile(cb_act_all, IT * MT + (m0 + dm), M2_STEP + dm);
        }
        mul_binary_tile_init();
        for (uint32_t dm = 0; dm < m_cnt; dm++) {
            mul_binary_tile(dm, M2_STEP + dm, dm);
        }
        tile_regs_commit();
        cout.reserve_back(m_cnt);
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        for (uint32_t dm = 0; dm < m_cnt; dm++) {
            pack_tile(dm, cb_out);
        }
        tile_regs_release();
        cout.push_back(m_cnt);
    }
    cact.pop_front(ACT_TILES);
    cw2.pop_front(IT);
}
