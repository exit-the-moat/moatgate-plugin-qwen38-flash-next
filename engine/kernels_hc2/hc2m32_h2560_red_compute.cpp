// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hcfuse2 M<=32 H=2560 reducer compute (4 stream-reducer cores rid = 0..3, full 32x32 tiles):
//   1. R[rid, 0..31] = rsqrt((ones @ st_ss) * (1/H) + eps) in ONE matmul (row 0 across faces 0 & 1!)
//   2. Q_rid[nt] = (sum_{k=0..19} p1[k, nt]) * cb_rrow[rid] using fp32-accumulated add_tiles + mul_tiles
//   3. SR[0]: zl[0..9] = silu(Q_0 + Q_1 + Q_2 + Q_3), v = 2*sigmoid(0.25*(sum Q[10])) across all 32 rows!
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

ALWI void rsqrt_row0_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        q4_calculate_rsqrt,
        (APPROX, 2, DST_ACCUM_MODE, false),
        idst,
        VectorMode::R));
}

ALWI void mul_unary_row0_tile(uint32_t idst, uint32_t param1) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        q4_calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, 2, DST_ACCUM_MODE),
        idst,
        VectorMode::R,
        param1));
}

ALWI void add_unary_row0_tile(uint32_t idst, uint32_t param1) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        q4_calculate_binop_with_scalar,
        (APPROX, ADD_UNARY, 2, DST_ACCUM_MODE),
        idst,
        VectorMode::R,
        param1));
}

static inline void sum_20_workers(CircularBuffer& csum, uint32_t nt0, uint32_t ncnt) {
    csum.reserve_back(ncnt);
    reconfig_data_format(cb_st, cb_st);
    add_tiles_init(cb_st, cb_st, true);
    pack_reconfig_data_format(cb_sum);
    tile_regs_acquire();
    for (uint32_t t = 0; t < ncnt; t++) {
        const uint32_t base = (nt0 + t) * 20u;
        for (uint32_t k = 0; k < 20u; k += 2u) {
            add_tiles(cb_st, cb_st, base + k, base + k + 1u, t);
        }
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
    reconfig_data_format(cb_rrow, cb_sum);
    mul_tiles_init(cb_sum, cb_rrow);
    pack_reconfig_data_format(cb_q);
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
    const uint32_t rid = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_ones, cb_st, cb_r);
    CircularBuffer c1(cb_ones), cst(cb_st), cr(cb_r), csum(cb_sum), crrow(cb_rrow), cq(cb_q);

    c1.wait_front(1);
    cst.wait_front(221);

    // 1. Compute R[rid, 0..31] in row 0 across face 0 (0..15) and face 1 (16..31) of cb_r
    {
        cr.reserve_back(1);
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
    c1.pop_front(1);

    // 2. Sum nt = 0..3 immediately (overlapped with NCRISC building cb_rrow!), then scale 4 + 4 + 2 (+ 1)
    sum_20_workers(csum, 0, 4);
    crrow.wait_front(1);
    scale_by_r(csum, cq, 4);

    sum_20_workers(csum, 4, 4);
    scale_by_r(csum, cq, 4);

    sum_20_workers(csum, 8, 2);
    scale_by_r(csum, cq, 2);

    if constexpr (COMBINE > 0) {
        sum_20_workers(csum, 10, 1);
        scale_by_r(csum, cq, 1);
    }
    crrow.pop_front(1);
    cst.pop_front(221);

    // 3. SR[0] only: sum 4 streams Q_0 + Q_1 + Q_2 + Q_3 -> full-tile silu (0..9) and 2*sigmoid(0.25*l) (10)
    if (rid == 0) {
        constexpr uint32_t NQ = (COMBINE > 0) ? 11u : 10u;
        CircularBuffer cq123(cb_q123), czlo(cb_zl_out);
        cq.wait_front(NQ);
        cq123.wait_front(33);

        // t = 0..3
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

        // t = 4..7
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

        // t = 8..9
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

        // t = 10 (inject logits across all 32 rows!)
        if constexpr (COMBINE > 0) {
            czlo.reserve_back(1);
            add_tiles_init(cb_q, cb_q123, true);
            tile_regs_acquire();
            add_tiles(cb_q, cb_q123, 10, 10, 0);
            add_tiles(cb_q123, cb_q123, 21, 32, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, 0x3E800000u);  // 0.25
            sigmoid_tile_init();
            sigmoid_tile(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, 0x40000000u);  // 2.0
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_zl_out);
            tile_regs_release();
            czlo.push_back(1);
        }
        cq.pop_front(NQ);
        cq123.pop_front(33);
    }
}
