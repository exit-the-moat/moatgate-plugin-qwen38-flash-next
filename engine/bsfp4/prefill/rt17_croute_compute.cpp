// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// rt17_croute_compute.cpp: 80-core (16 N-tiles x 5 K-splits) Fused Router17 + CRoute Compute
// for M in {32, 64, 128, 256} (MT in {1, 2, 4, 8}), H=2560 (KT=80, HALF=8), E=512 (NT=16).
// Phase 1: Dual-RISC K-split matmul in FP32 DEST (MT<=4: DST_SYNC_HALF 4 regs; MT=8: DST_SYNC_FULL 8 regs,
//          so native bf8 W_pk is streamed ONCE!) -> exact FP32 K-reduction on ks==0 -> cb_sum.
//
// CTAs: [MT, KS, HALF]
// Per-core RTA: [nt, ks]
// Defines: RT17_CROUTE_LOFI (optional; default HiFi2)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

#ifndef FORCE_INLINE
#define FORCE_INLINE __attribute__((always_inline)) inline
#endif

template <MathFidelity F, uint32_t TR = 0>
FORCE_INLINE void mmfb_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t rt, uint32_t kt) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR, ct, rt)));
}

template <MathFidelity F>
FORCE_INLINE void mmfb(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, ct, rt)));
}

constexpr uint32_t cb_a0   = 0;
constexpr uint32_t cb_a1   = 1;
constexpr uint32_t cb_w0   = 2;
constexpr uint32_t cb_w1   = 3;
constexpr uint32_t cb_p    = 4;
constexpr uint32_t cb_kred = 5;
constexpr uint32_t cb_sum  = 6;

#ifdef RT17_CROUTE_LOFI
constexpr MathFidelity MF = MathFidelity::LoFi;
#else
constexpr MathFidelity MF = MathFidelity::HiFi2;
#endif

void kernel_main() {
    constexpr uint32_t MT   = get_compile_time_arg_val(0);
    constexpr uint32_t KS   = get_compile_time_arg_val(1);
    constexpr uint32_t HALF = get_compile_time_arg_val(2);

    const uint32_t ks = get_arg_val<uint32_t>(1);

    CircularBuffer ca0(cb_a0), ca1(cb_a1), cw0(cb_w0), cw1(cb_w1);
    CircularBuffer cp(cb_p), ckred(cb_kred), csum(cb_sum);

    compute_kernel_hw_startup(cb_a0, cb_w0);
    reconfig_data_format(cb_w0, cb_a0);
    mmfb_init<MF, 0>(cb_a0, cb_w0, 1, 1, 1);

    ca0.wait_front(MT * HALF);
    cw0.wait_front(HALF);
    tile_regs_acquire();
    for (uint32_t i = 0; i < HALF; i++) {
        for (uint32_t mt = 0; mt < MT; mt++) {
            mmfb<MF>(cb_a0, cb_w0, mt * HALF + i, i, mt, 1, 1, 1);
        }
    }
    ca1.wait_front(MT * HALF);
    cw1.wait_front(HALF);
    for (uint32_t i = 0; i < HALF; i++) {
        for (uint32_t mt = 0; mt < MT; mt++) {
            mmfb<MF>(cb_a1, cb_w1, mt * HALF + i, i, mt, 1, 1, 1);
        }
    }
    tile_regs_commit();

    cp.reserve_back(MT);
    tile_regs_wait();
    pack_reconfig_data_format(cb_p);
    for (uint32_t mt = 0; mt < MT; mt++) {
        pack_tile(mt, cb_p);
    }
    tile_regs_release();
    cp.push_back(MT);

    ca0.pop_front(MT * HALF);
    cw0.pop_front(HALF);
    ca1.pop_front(MT * HALF);
    cw1.pop_front(HALF);

    if (ks > 0u) {
        return;
    }

    // ks == 0: exact FP32 K-reduction across KS partials -> cb_sum (MT FP32 tiles)
    cp.wait_front(MT);
    ckred.wait_front((KS - 1u) * MT);
    reconfig_data_format(cb_p, cb_p);
    csum.reserve_back(MT);
    for (uint32_t mt = 0; mt < MT; mt++) {
        tile_regs_acquire();
        copy_tile_init(cb_p);
        copy_tile(cb_p, mt, 0);
        for (uint32_t s = 0; s < KS - 1u; s++) {
            copy_tile_init(cb_kred);
            copy_tile(cb_kred, s * MT + mt, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sum);
        pack_tile(0, cb_sum);
        tile_regs_release();
    }
    csum.push_back(MT);
    cp.pop_front(MT);
    ckred.pop_front((KS - 1u) * MT);
}
