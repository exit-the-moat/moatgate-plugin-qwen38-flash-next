// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hc2mt_h2560_red_compute.cpp: Multi-Tile (MT = 1..8) H=2560 HC reducer compute!
// Default: 4-core reducer (SR[0..3]).
// Opt-in -DHC2MT_FAST=1: 8-core split pipelined reducer (SR_A grp=0 nt=0..5, SR_B grp=1 nt=6..10)!
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#ifdef TRISC_MATH
#ifndef Q4_SFPU_RSQRT_COMPAT_DEFINED
#define Q4_SFPU_RSQRT_COMPAT_DEFINED
namespace ckernel::sfpu {
template <bool A, int IT, bool FP32, bool FAST, typename = void>
struct _q4_rsqrt_dispatch {
    ALWI static void run() { calculate_rsqrt<A, IT, FP32, FAST, false>(); }
};
template <bool A, int IT, bool FP32, bool FAST>
struct _q4_rsqrt_dispatch<A, IT, FP32, FAST, decltype(calculate_rsqrt<A, IT, FP32, FAST>(), void())> {
    ALWI static void run() { calculate_rsqrt<A, IT, FP32, FAST>(); }
};
template <bool A, int IT, bool FP32, bool FAST>
ALWI void q4_calculate_rsqrt() { _q4_rsqrt_dispatch<A, IT, FP32, FAST>::run(); }
}  // namespace ckernel::sfpu
#endif
#endif

#include "api/compute/eltwise_unary/binop_with_scalar.h"
#ifdef TRISC_MATH
#ifndef Q4_SFPU_BINOP_SCALAR_COMPAT_DEFINED
#define Q4_SFPU_BINOP_SCALAR_COMPAT_DEFINED
namespace ckernel::sfpu {
template <bool A, int MODE, int IT, bool FP32, typename = void>
struct _q4_binop_scalar_dispatch {
    ALWI static void run(uint32_t p) { calculate_binop_with_scalar<A, MODE, IT>(p); }
};
template <bool A, int MODE, int IT, bool FP32>
struct _q4_binop_scalar_dispatch<A, MODE, IT, FP32, decltype(calculate_binop_with_scalar<A, MODE, IT, FP32>(0u), void())> {
    ALWI static void run(uint32_t p) { calculate_binop_with_scalar<A, MODE, IT, FP32>(p); }
};
template <bool A, int MODE, int IT, bool FP32>
ALWI void q4_calculate_binop_with_scalar(uint32_t p) { _q4_binop_scalar_dispatch<A, MODE, IT, FP32>::run(p); }
}  // namespace ckernel::sfpu
#endif
#endif

#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_ones = 2, cb_st = 8, cb_r = 9, cb_sum = 10, cb_rrow = 11;
constexpr uint32_t cb_q = 12, cb_q123 = 13, cb_zl_out = 14;
#ifdef HC2MT_FAST
constexpr uint32_t cb_st_ss = 30, cb_st_4 = 31;
#endif

ALWI void rsqrt_row0_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, q4_calculate_rsqrt, (APPROX, 2, DST_ACCUM_MODE, false), idst, VectorMode::R));
}
ALWI void mul_unary_row0_tile(uint32_t idst, uint32_t param1) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, q4_calculate_binop_with_scalar, (APPROX, MUL_UNARY, 2, DST_ACCUM_MODE), idst, VectorMode::R, param1));
}
ALWI void add_unary_row0_tile(uint32_t idst, uint32_t param1) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, q4_calculate_binop_with_scalar, (APPROX, ADD_UNARY, 2, DST_ACCUM_MODE), idst, VectorMode::R, param1));
}

template <uint32_t CB_IN>
static inline void sum_20_workers(CircularBuffer& csum, uint32_t nt0, uint32_t ncnt) {
    csum.reserve_back(ncnt);
#ifndef HC2MT_FAST
    reconfig_data_format(CB_IN, CB_IN);
    pack_reconfig_data_format(cb_sum);
#endif
    add_tiles_init(CB_IN, CB_IN, true);
    tile_regs_acquire();
    for (uint32_t t = 0; t < ncnt; t++) {
        const uint32_t base = (nt0 + t) * 20u;
        for (uint32_t k = 0; k < 20u; k += 2u) add_tiles(CB_IN, CB_IN, base + k, base + k + 1u, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < ncnt; t++) pack_tile(t, cb_sum);
    tile_regs_release();
    csum.push_back(ncnt);
}

static inline void scale_by_r(CircularBuffer& csum, CircularBuffer& cq, uint32_t ncnt) {
    csum.wait_front(ncnt);
    cq.reserve_back(ncnt);
#ifndef HC2MT_FAST
    reconfig_data_format(cb_rrow, cb_sum);
    pack_reconfig_data_format(cb_q);
#endif
    mul_tiles_init(cb_sum, cb_rrow);
    tile_regs_acquire();
    for (uint32_t t = 0; t < ncnt; t++) mul_tiles(cb_sum, cb_rrow, t, 0, t);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < ncnt; t++) pack_tile(t, cb_q);
    tile_regs_release();
    cq.push_back(ncnt);
    csum.pop_front(ncnt);
}

void kernel_main() {
    constexpr uint32_t INV_N    = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(2);
    constexpr uint32_t MT       = get_compile_time_arg_val(3);
    const uint32_t rid = get_arg_val<uint32_t>(0);

#ifdef HC2MT_FAST
    const uint32_t grp = get_arg_val<uint32_t>(1);  // 0 = SR_A (nt=0..5), 1 = SR_B (nt=6..10)
    compute_kernel_hw_startup(cb_ones, cb_st_ss, cb_r);
    CircularBuffer c1(cb_ones), cst(cb_st), cst_ss(cb_st_ss), cst4(cb_st_4);
    CircularBuffer cr(cb_r), csum(cb_sum), crrow(cb_rrow), cq(cb_q);
    c1.wait_front(1);

    for (uint32_t mt = 0; mt < MT; mt++) {
        // 1. EARLY R[rid] = rsqrt(sum_20(ss) * (1/H) + eps)
        cst_ss.wait_front(1);
        {
            cr.reserve_back(1);
            matmul_init(cb_ones, cb_st_ss, 0);
            tile_regs_acquire();
            matmul_tiles(cb_ones, cb_st_ss, 0, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_row0_tile(0, INV_N);
            add_unary_row0_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_row0_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_r);
            tile_regs_release();
            cr.push_back(1);
        }
        cst_ss.pop_front(1);

        // 2. Batch 0
#ifdef HC2MT_V3_RED12
        if (grp < 2u) {
            cst.wait_front(80);
            crrow.wait_front(1);
            sum_20_workers<cb_st>(csum, 0, 4);
            cst.pop_front(80);
            scale_by_r(csum, cq, 4);
            crrow.pop_front(1);

            if (rid == 0u) {
                CircularBuffer cq123(cb_q123), czlo(cb_zl_out);
                cq.wait_front(4);
                cq123.wait_front(12);
                czlo.reserve_back(4);
                add_tiles_init(cb_q, cb_q123, true);
                tile_regs_acquire();
                for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q, cb_q123, t, t, t);
                for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q123, cb_q123, 4u + t, 8u + t, t);
                silu_tile_init();
#ifdef HC2MT_V3_APPROX
                for (uint32_t t = 0; t < 4; t++) silu_tile<false>(t);
#else
                for (uint32_t t = 0; t < 4; t++) silu_tile(t);
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < 4; t++) pack_tile(t, cb_zl_out);
                tile_regs_release();
                czlo.push_back(4);
                cq.pop_front(4);
                cq123.pop_front(12);
            }
        } else {
            // grp == 2 (G2): 2 tiles A1 (nt=4..5 in cb_st[0..39]) + 1 tile B1 (nt=10 in cb_st_4[0..19])
            cst.wait_front(80);
            crrow.wait_front(1);
            sum_20_workers<cb_st>(csum, 0, 2);
            cst.pop_front(80);
            scale_by_r(csum, cq, 2);
            csum.reserve_back(2); csum.push_back(2); csum.wait_front(2); csum.pop_front(2);

            if (rid == 0u) {
                CircularBuffer cq123(cb_q123), czlo(cb_zl_out);
                // Overlap G2[0]'s own B1 (1-tile) reduction with G2[1..3]'s A1 NoC transfer!
                cst4.wait_front(20);
                sum_20_workers<cb_st_4>(csum, 0, 1);
                cst4.pop_front(20);
                cst4.wait_front(20); cst4.pop_front(20);
                scale_by_r(csum, cq, 1);
                csum.reserve_back(3); csum.push_back(3); csum.wait_front(3); csum.pop_front(3);
                crrow.pop_front(1);

                cq.wait_front(2);
                cq123.wait_front(6);
                czlo.reserve_back(2);
                add_tiles_init(cb_q, cb_q123, true);
                tile_regs_acquire();
                for (uint32_t t = 0; t < 2; t++) add_tiles(cb_q, cb_q123, t, t, t);
                for (uint32_t t = 0; t < 2; t++) add_tiles(cb_q123, cb_q123, 2u + t, 4u + t, t);
                silu_tile_init();
#ifdef HC2MT_V3_APPROX
                for (uint32_t t = 0; t < 2; t++) silu_tile<false>(t);
#else
                for (uint32_t t = 0; t < 2; t++) silu_tile(t);
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < 2; t++) pack_tile(t, cb_zl_out);
                tile_regs_release();
                czlo.push_back(2);
                cq.pop_front(2);
                cq123.pop_front(6);

                cq.wait_front(1);
                cq123.wait_front(6);  // 3 valid + 3 pad -> aligns cb_q123 (12)
                if constexpr (COMBINE > 0) {
                    czlo.reserve_back(1);
                    add_tiles_init(cb_q, cb_q123, true);
                    tile_regs_acquire();
                    add_tiles(cb_q, cb_q123, 0, 0, 0);
                    add_tiles(cb_q123, cb_q123, 1, 2, 0);
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, 0x3E800000u);  // 0.25
#ifdef HC2MT_V3_APPROX
                    sigmoid_tile_init<false>();
                    sigmoid_tile<VectorMode::RC, false, false>(0);
#else
                    sigmoid_tile_init();
                    sigmoid_tile(0);
#endif
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, 0x40000000u);  // 2.0
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_zl_out);
                    tile_regs_release();
                    czlo.push_back(1);
                    // Align cb_zl_out (4): 2 + 1 + 1 = 4
                    czlo.reserve_back(1); czlo.push_back(1);
                } else {
                    czlo.reserve_back(2); czlo.push_back(2);
                }
                // Align cb_q (4): 2 + 1 + 1 = 4
                cq.pop_front(1);
                cq.reserve_back(1); cq.push_back(1); cq.wait_front(1); cq.pop_front(1);
                cq123.pop_front(6);
            } else {
                cst4.wait_front(20);
                sum_20_workers<cb_st_4>(csum, 0, 1);
                cst4.pop_front(20);
                cst4.wait_front(20); cst4.pop_front(20);
                scale_by_r(csum, cq, 1);
                csum.reserve_back(3); csum.push_back(3); csum.wait_front(3); csum.pop_front(3);
                // Align cb_q (4): +1 popped by DM ROLE 1
                cq.reserve_back(1); cq.push_back(1);
                crrow.pop_front(1);
            }
        }
        continue;
#endif
        // 2. Batch 0: 4 tiles in cb_st (SR_A: nt=0..3; SR_B: nt=6..9)
        cst.wait_front(80);
        crrow.wait_front(1);
        sum_20_workers<cb_st>(csum, 0, 4);
#ifdef HC2MT_V3
        cst.pop_front(80);
        scale_by_r(csum, cq, 4);
#else
        scale_by_r(csum, cq, 4);
        cst.pop_front(80);
#endif

        if (grp == 0u) {
            if (rid == 0u) {
                CircularBuffer cq123(cb_q123), czlo(cb_zl_out);
#ifdef HC2MT_V2
                // Overlap SR_A[0]'s own Batch-1 reduction with SR_A[1..3]'s 24KB Batch-0 NoC transfer!
                cst4.wait_front(40);
                sum_20_workers<cb_st_4>(csum, 0, 2);
                scale_by_r(csum, cq, 2);
                csum.reserve_back(2); csum.push_back(2); csum.wait_front(2); csum.pop_front(2);
                crrow.pop_front(1);
                cst4.pop_front(40);
#endif
                cq.wait_front(4);
                cq123.wait_front(12);
                czlo.reserve_back(4);
                add_tiles_init(cb_q, cb_q123, true);
                tile_regs_acquire();
                for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q, cb_q123, t, t, t);
                for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q123, cb_q123, 4u + t, 8u + t, t);
                silu_tile_init();
#ifdef HC2MT_V3_APPROX
                for (uint32_t t = 0; t < 4; t++) silu_tile<false>(t);
#else
                for (uint32_t t = 0; t < 4; t++) silu_tile(t);
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < 4; t++) pack_tile(t, cb_zl_out);
                tile_regs_release();
                czlo.push_back(4);
                cq.pop_front(4);
                cq123.pop_front(12);

#ifndef HC2MT_V2
                cst4.wait_front(40);
                sum_20_workers<cb_st_4>(csum, 0, 2);
                scale_by_r(csum, cq, 2);
                // Reset cb_sum (size 4) ptrs: 4 + 2 + 2 = 8 (mod 4 == 0)
                csum.reserve_back(2); csum.push_back(2); csum.wait_front(2); csum.pop_front(2);
                crrow.pop_front(1);
                cst4.pop_front(40);
#endif

                cq.wait_front(2);
                cq123.wait_front(6);
                czlo.reserve_back(2);
                add_tiles_init(cb_q, cb_q123, true);
                tile_regs_acquire();
                for (uint32_t t = 0; t < 2; t++) add_tiles(cb_q, cb_q123, t, t, t);
                for (uint32_t t = 0; t < 2; t++) add_tiles(cb_q123, cb_q123, 2u + t, 4u + t, t);
                silu_tile_init();
#ifdef HC2MT_V3_APPROX
                for (uint32_t t = 0; t < 2; t++) silu_tile<false>(t);
#else
                for (uint32_t t = 0; t < 2; t++) silu_tile(t);
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < 2; t++) pack_tile(t, cb_zl_out);
                tile_regs_release();
                czlo.push_back(2);
                cq.pop_front(2);
                cq123.pop_front(6);
            } else {
                cst4.wait_front(40);
                sum_20_workers<cb_st_4>(csum, 0, 2);
#ifdef HC2MT_V3
                cst4.pop_front(40);
                scale_by_r(csum, cq, 2);
                csum.reserve_back(2); csum.push_back(2); csum.wait_front(2); csum.pop_front(2);
                crrow.pop_front(1);
#else
                scale_by_r(csum, cq, 2);
                csum.reserve_back(2); csum.push_back(2); csum.wait_front(2); csum.pop_front(2);
                crrow.pop_front(1);
                cst4.pop_front(40);
#endif
            }
        } else {
            if (rid == 0u) {
                CircularBuffer cq123(cb_q123), czlo(cb_zl_out);
#ifdef HC2MT_V2
                // Overlap SR_B[0]'s own 1-tile Batch-1 reduction with SR_B[1..3]'s 24KB Batch-0 NoC transfer!
                cst4.wait_front(20);
                sum_20_workers<cb_st_4>(csum, 0, 1);
                scale_by_r(csum, cq, 1);
                csum.reserve_back(3); csum.push_back(3); csum.wait_front(3); csum.pop_front(3);
                crrow.pop_front(1);
                cst4.pop_front(20);
                cst4.wait_front(20); cst4.pop_front(20);
#endif
                cq.wait_front(4);
                cq123.wait_front(12);
                czlo.reserve_back(4);
                add_tiles_init(cb_q, cb_q123, true);
                tile_regs_acquire();
                for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q, cb_q123, t, t, t);
                for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q123, cb_q123, 4u + t, 8u + t, t);
                silu_tile_init();
#ifdef HC2MT_V3_APPROX
                for (uint32_t t = 0; t < 4; t++) silu_tile<false>(t);
#else
                for (uint32_t t = 0; t < 4; t++) silu_tile(t);
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < 4; t++) pack_tile(t, cb_zl_out);
                tile_regs_release();
                czlo.push_back(4);
                cq.pop_front(4);
                cq123.pop_front(12);

#ifndef HC2MT_V2
                cst4.wait_front(20);
                sum_20_workers<cb_st_4>(csum, 0, 1);
                scale_by_r(csum, cq, 1);
                // Align cb_sum (4): 4 + 1 + 3 = 8; align cb_st_4 (40): 20 + 20 = 40
                csum.reserve_back(3); csum.push_back(3); csum.wait_front(3); csum.pop_front(3);
                crrow.pop_front(1);
                cst4.pop_front(20);
                cst4.wait_front(20); cst4.pop_front(20);
#endif

                cq.wait_front(1);
                cq123.wait_front(6);  // 3 valid + 3 pad to align cb_q123 (18)
                if constexpr (COMBINE > 0) {
                    czlo.reserve_back(1);
                    add_tiles_init(cb_q, cb_q123, true);
                    tile_regs_acquire();
                    add_tiles(cb_q, cb_q123, 0, 0, 0);
                    add_tiles(cb_q123, cb_q123, 1, 2, 0);
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, 0x3E800000u);  // 0.25
#ifdef HC2MT_V3_APPROX
                    sigmoid_tile_init<false>();
                    sigmoid_tile<VectorMode::RC, false, false>(0);
#else
                    sigmoid_tile_init();
                    sigmoid_tile(0);
#endif
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, 0x40000000u);  // 2.0
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_zl_out);
                    tile_regs_release();
                    czlo.push_back(1);
                    // Align cb_zl_out (6): 4 + 1 + 1 = 6
                    czlo.reserve_back(1); czlo.push_back(1);
                } else {
                    // Align cb_zl_out (6): 4 + 2 = 6
                    czlo.reserve_back(2); czlo.push_back(2);
                }
                // Align cb_q (6): 4 + 1 + 1 = 6
                cq.pop_front(1);
                cq.reserve_back(1); cq.push_back(1); cq.wait_front(1); cq.pop_front(1);
                cq123.pop_front(6);
            } else {
                cst4.wait_front(20);
                sum_20_workers<cb_st_4>(csum, 0, 1);
#ifdef HC2MT_V3
                cst4.pop_front(20);
                cst4.wait_front(20); cst4.pop_front(20);
                scale_by_r(csum, cq, 1);
                // Align cb_sum (4): +3, cb_q (6): +1 (popped by DM ROLE 1)
                csum.reserve_back(3); csum.push_back(3); csum.wait_front(3); csum.pop_front(3);
                cq.reserve_back(1); cq.push_back(1);
                crrow.pop_front(1);
#else
                scale_by_r(csum, cq, 1);
                // Align cb_sum (4): +3, cb_st_4 (40): +20, cb_q (6): +1 (popped by DM ROLE 1)
                csum.reserve_back(3); csum.push_back(3); csum.wait_front(3); csum.pop_front(3);
                cq.reserve_back(1); cq.push_back(1);
                crrow.pop_front(1);
                cst4.pop_front(20);
                cst4.wait_front(20); cst4.pop_front(20);
#endif
            }
        }
    }
    c1.pop_front(1);
#else
    compute_kernel_hw_startup(cb_ones, cb_st, cb_r);
    CircularBuffer c1(cb_ones), cst(cb_st), cr(cb_r), csum(cb_sum), crrow(cb_rrow), cq(cb_q);
    c1.wait_front(1);

    for (uint32_t mt = 0; mt < MT; mt++) {
        cst.wait_front(221);
        {
            cr.reserve_back(1);
            reconfig_data_format(cb_st, cb_ones);
            pack_reconfig_data_format(cb_r);
            matmul_init(cb_ones, cb_st, 0);
            tile_regs_acquire();
            matmul_tiles(cb_ones, cb_st, 0, 220, 0);
            binop_with_scalar_tile_init();
            mul_unary_row0_tile(0, INV_N);
            add_unary_row0_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_row0_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_r);
            tile_regs_release();
            cr.push_back(1);
        }

        sum_20_workers<cb_st>(csum, 0, 4);
        crrow.wait_front(1);
        scale_by_r(csum, cq, 4);

        sum_20_workers<cb_st>(csum, 4, 4);
        scale_by_r(csum, cq, 4);

        sum_20_workers<cb_st>(csum, 8, 2);
        scale_by_r(csum, cq, 2);

        if constexpr (COMBINE > 0) {
            sum_20_workers<cb_st>(csum, 10, 1);
            scale_by_r(csum, cq, 1);
            // Reset cb_sum (size 4) ptrs: 4+4+2+1 = 11 -> +1 = 12 (mod 4 == 0) so pack_tile never wraps past end!
            csum.reserve_back(1); csum.push_back(1); csum.wait_front(1); csum.pop_front(1);
        } else {
            // Reset cb_sum (size 4) ptrs: 4+4+2 = 10 -> +2 = 12 (mod 4 == 0)
            csum.reserve_back(2); csum.push_back(2); csum.wait_front(2); csum.pop_front(2);
            // Reset cb_q (size 11) ptrs: 10 -> +1 = 11
            cq.reserve_back(1); cq.push_back(1);
        }
        crrow.pop_front(1);
        cst.pop_front(221);

        if (rid == 0) {
            constexpr uint32_t NQ = (COMBINE > 0) ? 11u : 10u;
            CircularBuffer cq123(cb_q123), czlo(cb_zl_out);
            cq.wait_front(NQ);
            cq123.wait_front(33);

            czlo.reserve_back(4);
            reconfig_data_format(cb_q123, cb_q);
            add_tiles_init(cb_q, cb_q123, true);
            pack_reconfig_data_format(cb_zl_out);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q, cb_q123, t, t, t);
            for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q123, cb_q123, 11u + t, 22u + t, t);
            silu_tile_init();
            for (uint32_t t = 0; t < 4; t++) silu_tile(t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 4; t++) pack_tile(t, cb_zl_out);
            tile_regs_release();
            czlo.push_back(4);

            czlo.reserve_back(4);
            add_tiles_init(cb_q, cb_q123, true);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q, cb_q123, 4u + t, 4u + t, t);
            for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q123, cb_q123, 15u + t, 26u + t, t);
            silu_tile_init();
            for (uint32_t t = 0; t < 4; t++) silu_tile(t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 4; t++) pack_tile(t, cb_zl_out);
            tile_regs_release();
            czlo.push_back(4);

            czlo.reserve_back(2);
            add_tiles_init(cb_q, cb_q123, true);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 2; t++) add_tiles(cb_q, cb_q123, 8u + t, 8u + t, t);
            for (uint32_t t = 0; t < 2; t++) add_tiles(cb_q123, cb_q123, 19u + t, 30u + t, t);
            silu_tile_init();
            for (uint32_t t = 0; t < 2; t++) silu_tile(t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 2; t++) pack_tile(t, cb_zl_out);
            tile_regs_release();
            czlo.push_back(2);

            if constexpr (COMBINE > 0) {
                czlo.reserve_back(1);
                add_tiles_init(cb_q, cb_q123, true);
                tile_regs_acquire();
                add_tiles(cb_q, cb_q123, 10, 10, 0);
                add_tiles(cb_q123, cb_q123, 21, 32, 0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, 0x3E800000u);
                sigmoid_tile_init();
                sigmoid_tile(0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, 0x40000000u);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_zl_out);
                tile_regs_release();
                czlo.push_back(1);
                cq.pop_front(11);
            } else {
                // Keep cb_zl_out (11) & cb_q (11) aligned to 0 on next mt!
                czlo.reserve_back(1); czlo.push_back(1);
                cq.wait_front(11); cq.pop_front(11);
            }
            cq123.pop_front(33);
        }
    }
    c1.pop_front(1);
#endif
}
