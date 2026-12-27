// SPDX-License-Identifier: Apache-2.0
// gdnq6c_bt_compute.cpp: High-batch (B=1..64, R=8) 110-core CS=1 multi-item GDN verify compute
// with 1-shot Rank-K Fused Lazy-Commit, tk=NT-1 Step-4 skip, amortized cones/onw,
// and opt-in Q4_GDN_VSPLIT=2|4 (default 1/OFF) V-column splitting with batched KI_BATCH=4/NC DST fills!
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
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

#include "api/compute/eltwise_unary/softplus.h"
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

#ifdef GDN_BT_OPT3
#include "api/compute/transpose.h"
#endif
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t cb_ones = 0, cb_q = 1, cb_w = 2, cb_z = 3, cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_sn = 8,
                   cb_onw = 9, cb_smm = 12, cb_ypk = 13, cb_y = 14, cb_qn8 = 15, cb_out = 16, cb_state = 17,
                   cb_kn8 = 18, cb_kqn = 19, cb_vrow = 20, cb_kc = 21, cb_dq = 22, cb_gates8 = 23, cb_ot = 24,
                   cb_kqs = 25, cb_u = 26, cb_scal = 27, cb_o = 28, cb_tmp = 29, cb_c0 = 30, cb_beta = 31,
                   cb_ss_in = 32, cb_ss_out = 33;
#ifdef GDN_BT_V2
constexpr uint32_t cb_wy = 19, cb_eye = 20, cb_kt = 21, cb_mat = 22, cb_qs0 = 24, cb_m = 34, cb_m2 = 35;
#ifdef GDN_BT_FUSE_KQ
constexpr uint32_t cb_kq = 36;
#endif
#endif

ALWI void add_bin_r6(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::ADD, 6, true),
                           d0, d1, od, VectorMode::R)));
}
ALWI void silu_r6(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_silu, (true, 6), d, VectorMode::R));
}
ALWI void add_bin_r4(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::ADD, 4, true),
                           d0, d1, od, VectorMode::R)));
}
ALWI void mul_bin_r4(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, 4, true), d0, d1, od, VectorMode::R)));
}
ALWI void mul_unary_r4(uint32_t d, uint32_t p) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, q4_calculate_binop_with_scalar, (APPROX, MUL_UNARY, 4, true), d, VectorMode::R, p));
}
ALWI void add_unary_r4(uint32_t d, uint32_t p) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, q4_calculate_binop_with_scalar, (APPROX, ADD_UNARY, 4, true), d, VectorMode::R, p));
}
ALWI void rsqrt_r4(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, q4_calculate_rsqrt, (APPROX, 4, true, true), d, VectorMode::R));
}
ALWI void sigmoid_r4(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_sigmoid, (false, true, 4), d, VectorMode::R));
}
ALWI void softplus_r(uint32_t d, uint32_t b, uint32_t br, uint32_t th) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_softplus, (APPROX, true), d, VectorMode::R, b, br, th));
}
ALWI void exp_r4(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_exponential, (false, true, false, 4, true), d, VectorMode::R,
                         p_sfpu::kCONST_1_FP16B));
}
ALWI void mul_bin_r2(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, 2, true), d0, d1, od, VectorMode::R)));
}
ALWI void sub_bin_r2(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::SUB, 2, true),
                           d0, d1, od, VectorMode::R)));
}
#ifdef GDN_BT_V2
ALWI void sub_bin_r4(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::SUB, 4, true),
                           d0, d1, od, VectorMode::R)));
}
#endif

ALWI void copy_in(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, idx, dst);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t QSCALE   = get_compile_time_arg_val(0);
    constexpr uint32_t L2_EPS   = get_compile_time_arg_val(1);
    constexpr uint32_t ONE_F32  = get_compile_time_arg_val(2);
    constexpr uint32_t INV_V    = get_compile_time_arg_val(3);
    constexpr uint32_t NORM_EPS = get_compile_time_arg_val(4);
    constexpr uint32_t SP_TH    = get_compile_time_arg_val(5);
    constexpr uint32_t NT       = get_compile_time_arg_val(6);  // 1, 2, 4, 8
    constexpr uint32_t VSPLIT   = get_compile_time_arg_val(7);  // 1, 2, or 4
    constexpr uint32_t NC       = 4u / VSPLIT;                  // 4, 2, or 1
    constexpr uint32_t KI_BATCH = 4u / NC;                      // 1, 2, or 4 (always KI_BATCH*NC == 4 DST regs!)
    constexpr uint32_t S_TILES  = 4u * NC;                      // 16, 8, or 4
    constexpr uint32_t C0_TILES = 6u + NC;                      // 10, 8, or 7
    constexpr uint32_t C0_DTOT  = 4u + NC;                      // 8, 6, or 5
    constexpr uint32_t C0_G     = 5u + NC;                      // 9, 7, or 6
    constexpr uint32_t NY       = 12u;

    const uint32_t n_items = get_arg_val<uint32_t>(0);
#ifdef GDN_BT_V2
    const uint32_t v_start = get_arg_val<uint32_t>(1) * NC;
#endif
#ifdef GDN_BT_W4_VSPLIT
    const uint32_t w4_half = get_arg_val<uint32_t>(2);
#endif

    CircularBuffer cones(cb_ones), q(cb_q), w(cb_w), z(cb_z), a(cb_a), b(cb_b), dtb(cb_dtb), aneg(cb_aneg);
    CircularBuffer sn(cb_sn), onw(cb_onw), smm(cb_smm), ypk(cb_ypk), y(cb_y), qn8(cb_qn8), out(cb_out), st(cb_state);
    CircularBuffer kn8(cb_kn8), kqn(cb_kqn), vrow(cb_vrow), kc(cb_kc), dq(cb_dq), g8(cb_gates8), ot(cb_ot);
    CircularBuffer kqs(cb_kqs), u(cb_u), scal(cb_scal), o(cb_o), tmp(cb_tmp), c0(cb_c0), bet(cb_beta);
#ifdef GDN_BT_V2
    CircularBuffer wy(cb_wy), eye(cb_eye), kt(cb_kt), mat(cb_mat), qs0(cb_qs0), mm(cb_m), m2(cb_m2);
#ifdef GDN_BT_FUSE_KQ
    CircularBuffer kq(cb_kq);
#endif
#endif

    // Wait ONCE for core-constant cb_ones and cb_onw (amortized across all items!)
    cones.wait_front(1);
    onw.wait_front(NC);
#ifdef GDN_BT_V2
    eye.wait_front(1);
#endif
#ifdef GDN_BT_FAST
    binary_op_init_common(cb_a, cb_dtb, cb_gates8);
#endif

    for (uint32_t it = 0; it < n_items; it++) {
#ifdef GDN_BT_W4_VSPLIT
        const bool is_w4 = (w4_half < 2u) && (it == n_items - 1u);
        const uint32_t nc_eff = is_w4 ? 2u : NC;
        const uint32_t s_tiles_eff = is_w4 ? 8u : S_TILES;
        const uint32_t vs_eff = is_w4 ? (w4_half * 2u) : v_start;
#else
        constexpr uint32_t nc_eff = NC;
        constexpr uint32_t s_tiles_eff = S_TILES;
#ifdef GDN_BT_V2
        const uint32_t vs_eff = v_start;
#endif
#endif
#ifndef GDN_BT_FAST
        binary_op_init_common(cb_a, cb_dtb, cb_gates8);
#endif
        // =====================================================================
        // Phase B1: ONE batched 8-row Gates pass -> cb_gates8[0..1]
        // =====================================================================
        a.wait_front(1);
        b.wait_front(1);
        dtb.wait_front(1);
        aneg.wait_front(1);
        g8.reserve_back(2);
        reconfig_data_format(cb_a, cb_dtb);
        pack_reconfig_data_format(cb_gates8);
        add_tiles_init(cb_a, cb_dtb);
        tile_regs_acquire();
        add_tiles(cb_a, cb_dtb, 0, 0, 0);
        softplus_tile_init();
        softplus_r(0, ONE_F32, ONE_F32, SP_TH);
        copy_in(cb_aneg, 0, 1);
        mul_binary_tile_init();
        mul_bin_r4(0, 1, 0);
        exp_tile_init();
        exp_r4(0);
        copy_in(cb_b, 0, 1);
        sigmoid_tile_init();
        sigmoid_r4(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gates8);
        pack_tile(1, cb_gates8);
        tile_regs_release();
        g8.push_back(2);
        a.pop_front(1);
        b.pop_front(1);
        dtb.pop_front(1);
        aneg.pop_front(1);

        // =====================================================================
        // Phase A: Back-to-back NT Conv+SiLU (ALL 12 rows: Q[0..3], K[4..7], V[8..11]!)
        // =====================================================================
        w.wait_front(4);
        reconfig_data_format(cb_q, cb_w);
        pack_reconfig_data_format(cb_ypk);
        mul_tiles_init(cb_q, cb_w);
        for (uint32_t tk = 0; tk < NT; tk++) {
            q.wait_front(4 + tk);
            ypk.reserve_back(1);
            tile_regs_acquire();
            mul_tiles(cb_q, cb_w, tk + 0, 0, 0);
            mul_tiles(cb_q, cb_w, tk + 1, 1, 1);
            mul_tiles(cb_q, cb_w, tk + 2, 2, 2);
            mul_tiles(cb_q, cb_w, tk + 3, 3, 3);
            add_binary_tile_init();
            add_bin_r6(0, 1, 0);
            add_bin_r6(2, 3, 2);
            add_bin_r6(0, 2, 0);
            silu_tile_init();
            silu_r6(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ypk);
            tile_regs_release();
            ypk.push_back(1);
        }
        q.pop_front(3 + NT);
        w.pop_front(4);

        // =====================================================================
        // Phase B2: ONE batched 8-row L2-norm (Q8 -> QN8, K8 -> KN8) + ONE qk8 pass
        // =====================================================================
        y.wait_front(NY);
#ifdef GDN_BT_FAST
        // Fuse Q^2 + K^2 DST reduction -> 2 tiles in cb_tmp -> 1 batched matmul+rsqrt pass (saves 2 reconfigs, 6 packs, 6 matmuls!)
        tmp.reserve_back(4);
        reconfig_data_format(cb_y, cb_y);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_y, cb_y);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_y, cb_y, c, c, c);
        add_binary_tile_init();
        add_bin_r4(0, 1, 0);
        add_bin_r4(2, 3, 2);
        add_bin_r4(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();

        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_y, cb_y, 4 + c, 4 + c, c);
        add_binary_tile_init();
        add_bin_r4(0, 1, 0);
        add_bin_r4(2, 3, 2);
        add_bin_r4(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

        tmp.wait_front(4);
        scal.reserve_back(2);
        reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
        pack_reconfig_data_format(cb_scal);
        matmul_init(cb_tmp, cb_ones, 0);
        tile_regs_acquire();
        matmul_tiles(cb_tmp, cb_ones, 0, 0, 0);
        matmul_tiles(cb_tmp, cb_ones, 1, 0, 1);
        binop_with_scalar_tile_init();
        add_unary_r4(0, L2_EPS);
        add_unary_r4(1, L2_EPS);
        rsqrt_tile_init();
        rsqrt_r4(0);
        rsqrt_r4(1);
        binop_with_scalar_tile_init();
        mul_unary_r4(0, QSCALE);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_scal);
        pack_tile(1, cb_scal);
        tile_regs_release();
        tmp.pop_front(4);
        scal.push_back(2);
#else
        tmp.reserve_back(4);
        reconfig_data_format(cb_y, cb_y);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_y, cb_y);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_y, cb_y, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

        tmp.wait_front(4);
        scal.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
        pack_reconfig_data_format(cb_scal);
        matmul_init(cb_tmp, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) matmul_tiles(cb_tmp, cb_ones, c, 0, 0);
        binop_with_scalar_tile_init();
        add_unary_r4(0, L2_EPS);
        rsqrt_tile_init();
        rsqrt_r4(0);
        binop_with_scalar_tile_init();
        mul_unary_r4(0, QSCALE);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_scal);
        tile_regs_release();
        tmp.pop_front(4);
        scal.push_back(1);

        tmp.reserve_back(4);
        reconfig_data_format(cb_y, cb_y);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_y, cb_y);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_y, cb_y, 4 + c, 4 + c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

        tmp.wait_front(4);
        scal.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
        pack_reconfig_data_format(cb_scal);
        matmul_init(cb_tmp, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) matmul_tiles(cb_tmp, cb_ones, c, 0, 0);
        binop_with_scalar_tile_init();
        add_unary_r4(0, L2_EPS);
        rsqrt_tile_init();
        rsqrt_r4(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_scal);
        tile_regs_release();
        tmp.pop_front(4);
        scal.push_back(1);
#endif

        scal.wait_front(2);
        qn8.reserve_back(4);
        kn8.reserve_back(4);
        reconfig_data_format(cb_y, cb_scal);
        pack_reconfig_data_format(cb_qn8);
        mul_tiles_init(cb_y, cb_scal);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_y, cb_scal, c, 0, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_qn8);
        tile_regs_release();
        qn8.push_back(4);

        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_y, cb_scal, 4 + c, 1, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_kn8);
        tile_regs_release();
        kn8.push_back(4);
        scal.pop_front(2);
#ifndef GDN_BT_V2
        y.pop_front(NY);

        qn8.wait_front(4);
        kn8.wait_front(4);
        tmp.reserve_back(4);
        reconfig_data_format(cb_qn8, cb_kn8);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_qn8, cb_kn8);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_qn8, cb_kn8, c, c, c);
#ifdef GDN_BT_FAST
        add_binary_tile_init();
        add_bin_r4(0, 1, 0);
        add_bin_r4(2, 3, 2);
        add_bin_r4(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

        tmp.wait_front(4);
        g8.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
        pack_reconfig_data_format(cb_gates8);
        matmul_init(cb_tmp, cb_ones, 0);
        tile_regs_acquire();
        matmul_tiles(cb_tmp, cb_ones, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gates8);
        tile_regs_release();
        tmp.pop_front(4);
        g8.push_back(1);
#else
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

        tmp.wait_front(4);
        g8.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
        pack_reconfig_data_format(cb_gates8);
        matmul_init(cb_tmp, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) matmul_tiles(cb_tmp, cb_ones, c, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gates8);
        tile_regs_release();
        tmp.pop_front(4);
        g8.push_back(1);
#endif
#endif

        // =====================================================================
        // Phase C0: ZERO-soft-float 1-Shot Rank-K Fused Lazy-Commit (nc_eff cols!):
        //   0) (OPT3) Hardware transpose K_in[0..3] (cb_c0) -> K_in^T[0..3] (cb_kt)
        //   1) U_scaled[0..nc_eff-1] = U_in[0..nc_eff-1] * bcast_cols(g[0..7]) -> cb_tmp[0..nc_eff-1]
        //   2) S_0[0..4*nc_eff-1]    = D_tot * S_prev + K_T[0..3] @ U_scaled[0..nc_eff-1] -> cb_sn
        // =====================================================================
        smm.wait_front(s_tiles_eff);
        c0.wait_front(C0_TILES);

#ifdef GDN_BT_OPT3
        kt.reserve_back(4);
        reconfig_data_format_srca(cb_c0);
        pack_reconfig_data_format(cb_kt);
        transpose_init(cb_c0);
        tile_regs_acquire();
        for (uint32_t ki = 0; ki < 4u; ki++) transpose_tile(cb_c0, ki, ki);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t ki = 0; ki < 4u; ki++) pack_tile(ki, cb_kt);
        tile_regs_release();
        kt.push_back(4);
#endif

        tmp.reserve_back(4);
        reconfig_data_format(cb_c0, cb_c0);
        pack_reconfig_data_format(cb_tmp);
        mul_bcast_cols_init_short(cb_c0, cb_c0);
        tile_regs_acquire();
        for (uint32_t col = 0; col < nc_eff; col++) mul_tiles_bcast_cols(cb_c0, cb_c0, 4 + col, C0_G, col);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t col = 0; col < nc_eff; col++) pack_tile(col, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

#ifdef GDN_BT_OPT3
        kt.wait_front(4);
        constexpr uint32_t C0K_CB = cb_kt;
#else
        constexpr uint32_t C0K_CB = cb_c0;
#endif
        tmp.wait_front(4);
        sn.reserve_back(s_tiles_eff);
        pack_reconfig_data_format(cb_sn);
#ifdef GDN_BT_W4_VSPLIT
        if (is_w4) {
            for (uint32_t k0 = 0; k0 < 4u; k0 += 2u) {
                tile_regs_acquire();
                reconfig_data_format(cb_smm, cb_c0);
                mul_tiles_bcast_scalar_init_short(cb_smm, cb_c0);
                for (uint32_t dki = 0; dki < 2u; dki++) {
                    const uint32_t ki = k0 + dki;
                    for (uint32_t j = 0; j < 2u; j++) {
                        mul_tiles_bcast_scalar(cb_smm, cb_c0, ki * 2u + j, C0_DTOT, dki * 2u + j);
                    }
                }
                reconfig_data_format<SrcOrder::Reverse>(C0K_CB, cb_tmp);
                matmul_init(C0K_CB, cb_tmp, 0);
                for (uint32_t dki = 0; dki < 2u; dki++) {
                    const uint32_t ki = k0 + dki;
                    for (uint32_t j = 0; j < 2u; j++) {
                        matmul_tiles(C0K_CB, cb_tmp, ki, j, dki * 2u + j);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < 4u; t++) pack_tile(t, cb_sn);
                tile_regs_release();
            }
        } else
#endif
        {
            for (uint32_t k0 = 0; k0 < 4u; k0 += KI_BATCH) {
                tile_regs_acquire();
                reconfig_data_format(cb_smm, cb_c0);
                mul_tiles_bcast_scalar_init_short(cb_smm, cb_c0);
                for (uint32_t dki = 0; dki < KI_BATCH; dki++) {
                    const uint32_t ki = k0 + dki;
                    for (uint32_t j = 0; j < NC; j++) {
                        mul_tiles_bcast_scalar(cb_smm, cb_c0, ki * NC + j, C0_DTOT, dki * NC + j);
                    }
                }
                reconfig_data_format<SrcOrder::Reverse>(C0K_CB, cb_tmp);
                matmul_init(C0K_CB, cb_tmp, 0);
                for (uint32_t dki = 0; dki < KI_BATCH; dki++) {
                    const uint32_t ki = k0 + dki;
                    for (uint32_t j = 0; j < NC; j++) {
                        matmul_tiles(C0K_CB, cb_tmp, ki, j, dki * NC + j);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < 4u; t++) pack_tile(t, cb_sn);
                tile_regs_release();
            }
        }
        sn.push_back(s_tiles_eff);
        st.reserve_back(1);
        st.push_back(1);  // Wake Writer to write S_0 -> base_rec on NOC1 (overlaps Phase C1!)
#ifdef GDN_BT_OPT3
        kt.pop_front(4);
#endif
        tmp.pop_front(4);
        smm.pop_front(s_tiles_eff);
        c0.pop_front(C0_TILES);

        // =====================================================================
        // Phase C1: WY-Chunked Exact Recurrence (V2) vs Serial Recurrent Loop
        // =====================================================================
#ifdef GDN_BT_V2
        // 1) Batch KS0 = K @ S_0 & QS0 = Q @ S_0 (FUSE_KQ: ONE 16-matmul [K;Q] @ S_0 pass!)
        sn.wait_front(s_tiles_eff);
#ifdef GDN_BT_FUSE_KQ
        kq.wait_front(4);
        kqs.reserve_back(nc_eff);
        reconfig_data_format<SrcOrder::Reverse>(cb_kq, cb_sn);
        pack_reconfig_data_format(cb_kqs);
        matmul_init(cb_kq, cb_sn, 0);
        tile_regs_acquire();
        for (uint32_t ki = 0; ki < 4u; ki++) {
            for (uint32_t j = 0; j < nc_eff; j++) {
                matmul_tiles(cb_kq, cb_sn, ki, ki * nc_eff + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < nc_eff; j++) pack_tile(j, cb_kqs);
        tile_regs_release();
        kqs.push_back(nc_eff);
        sn.pop_front(s_tiles_eff);
        kq.pop_front(4);

        kn8.wait_front(4);
        qn8.wait_front(4);
#else
        kn8.wait_front(4);
        qn8.wait_front(4);

        kqs.reserve_back(nc_eff);
        reconfig_data_format<SrcOrder::Reverse>(cb_kn8, cb_sn);
        pack_reconfig_data_format(cb_kqs);
        matmul_init(cb_kn8, cb_sn, 0);
        tile_regs_acquire();
        for (uint32_t ki = 0; ki < 4u; ki++) {
            for (uint32_t j = 0; j < nc_eff; j++) {
                matmul_tiles(cb_kn8, cb_sn, ki, ki * nc_eff + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < nc_eff; j++) pack_tile(j, cb_kqs);
        tile_regs_release();
        kqs.push_back(nc_eff);

        qs0.reserve_back(nc_eff);
        tile_regs_acquire();
        for (uint32_t ki = 0; ki < 4u; ki++) {
            for (uint32_t j = 0; j < nc_eff; j++) {
                matmul_tiles(cb_qn8, cb_sn, ki, ki * nc_eff + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < nc_eff; j++) pack_tile(j, cb_qs0);
        tile_regs_release();
        qs0.push_back(nc_eff);
        sn.pop_front(s_tiles_eff);
#endif

        // 2) Gram matrices KKt = K @ K^T, QKt = Q @ K^T -> N = G_N * KKt, B = G_B * QKt (cb_mat[0..1])
#ifndef GDN_BT_OPT3
        kt.wait_front(4);
#endif
        wy.wait_front(3);
#if defined(GDN_BT_V3) || defined(GDN_BT_OPT3)
        bet.wait_front(1);
#endif
        tmp.reserve_back(4);
#ifdef GDN_BT_OPT3
        reconfig_data_format<SrcOrder::Reverse>(cb_kn8, cb_kn8);
        pack_reconfig_data_format(cb_tmp);
        matmul_init(cb_kn8, cb_kn8, 1);
        tile_regs_acquire();
        for (uint32_t ki = 0; ki < 4u; ki++) matmul_tiles(cb_kn8, cb_kn8, ki, ki, 0);
        for (uint32_t ki = 0; ki < 4u; ki++) matmul_tiles(cb_qn8, cb_kn8, ki, ki, 1);
#else
        reconfig_data_format<SrcOrder::Reverse>(cb_kn8, cb_kt);
        pack_reconfig_data_format(cb_tmp);
        matmul_init(cb_kn8, cb_kt, 0);
        tile_regs_acquire();
        for (uint32_t ki = 0; ki < 4u; ki++) matmul_tiles(cb_kn8, cb_kt, ki, ki, 0);
        for (uint32_t ki = 0; ki < 4u; ki++) matmul_tiles(cb_qn8, cb_kt, ki, ki, 1);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        pack_tile(1, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);
        kn8.pop_front(4);
        qn8.pop_front(4);
#ifndef GDN_BT_OPT3
        kt.pop_front(4);
#endif

        tmp.wait_front(4);
        mat.reserve_back(2);
        reconfig_data_format(cb_tmp, cb_wy);
        pack_reconfig_data_format(cb_mat);
        mul_tiles_init(cb_tmp, cb_wy);
        tile_regs_acquire();
        mul_tiles(cb_tmp, cb_wy, 0, 1, 0);  // N = KKt * G_N (V3/OPT3: KKt * (-G_B_strict))
        mul_tiles(cb_tmp, cb_wy, 1, 2, 1);  // B = QKt * G_B
#if defined(GDN_BT_V3) || defined(GDN_BT_OPT3)
        copy_in(cb_beta, 0, 2);
        mul_binary_tile_init();
        mul_bin_r4(0, 2, 0);                // N = beta * (-G_B_strict * KKt), saves 50% soft-float on Reader!
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mat);
        pack_tile(1, cb_mat);
        tile_regs_release();
        mat.push_back(2);
        tmp.pop_front(4);

        // 3) Exact finite Neumann inversion M = (I - N)^{-1} -> cb_m2[0] (0/2/4 matmuls for T=2/4/8!)
        mat.wait_front(2);
        if constexpr (NT == 2u) {
            m2.reserve_back(1);
            reconfig_data_format(cb_eye, cb_mat);
            pack_reconfig_data_format(cb_m2);
            add_tiles_init(cb_eye, cb_mat);
            tile_regs_acquire();
            add_tiles(cb_eye, cb_mat, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_m2);
            tile_regs_release();
            m2.push_back(1);
        } else if constexpr (NT == 4u) {
            mm.reserve_back(2);
            pack_reconfig_data_format(cb_m);
            tile_regs_acquire();
            reconfig_data_format(cb_eye, cb_mat);
            add_tiles_init(cb_eye, cb_mat);
            add_tiles(cb_eye, cb_mat, 0, 0, 0);  // A1 = I + N
            copy_in(cb_eye, 0, 1);               // I
            reconfig_data_format<SrcOrder::Reverse>(cb_mat, cb_mat);
            matmul_init(cb_mat, cb_mat, 0);
            matmul_tiles(cb_mat, cb_mat, 0, 0, 1);  // A2 = I + N^2
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_m);
            pack_tile(1, cb_m);
            tile_regs_release();
            mm.push_back(2);

            mm.wait_front(2);
            m2.reserve_back(1);
            reconfig_data_format<SrcOrder::Reverse>(cb_m, cb_m);
            pack_reconfig_data_format(cb_m2);
            matmul_init(cb_m, cb_m, 0);
            tile_regs_acquire();
            matmul_tiles(cb_m, cb_m, 0, 1, 0);  // M = A1 @ A2
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_m2);
            tile_regs_release();
            m2.push_back(1);
            mm.pop_front(2);
        } else if constexpr (NT == 8u) {
            tmp.reserve_back(4);
            pack_reconfig_data_format(cb_tmp);
            tile_regs_acquire();
            reconfig_data_format(cb_eye, cb_mat);
            add_tiles_init(cb_eye, cb_mat);
            add_tiles(cb_eye, cb_mat, 0, 0, 0);  // A1 = I + N
            reconfig_data_format<SrcOrder::Reverse>(cb_mat, cb_mat);
            matmul_init(cb_mat, cb_mat, 0);
            matmul_tiles(cb_mat, cb_mat, 0, 0, 1);  // N2 = N @ N
            copy_in(cb_eye, 0, 2);
            add_binary_tile_init();
            add_bin_r4(1, 2, 2);  // A2 = I + N2
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_tmp);
            pack_tile(1, cb_tmp);
            pack_tile(2, cb_tmp);
            tile_regs_release();
            tmp.push_back(4);

            tmp.wait_front(4);
            mm.reserve_back(2);
            pack_reconfig_data_format(cb_m);
            tile_regs_acquire();
            copy_in(cb_eye, 0, 1);
            reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_tmp);
            matmul_init(cb_tmp, cb_tmp, 0);
            matmul_tiles(cb_tmp, cb_tmp, 0, 2, 0);  // M12 = A1 @ A2
            matmul_tiles(cb_tmp, cb_tmp, 1, 1, 1);  // A4  = I + N2 @ N2
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_m);
            pack_tile(1, cb_m);
            tile_regs_release();
            mm.push_back(2);
            tmp.pop_front(4);

            mm.wait_front(2);
            m2.reserve_back(1);
            reconfig_data_format<SrcOrder::Reverse>(cb_m, cb_m);
            pack_reconfig_data_format(cb_m2);
            matmul_init(cb_m, cb_m, 0);
            tile_regs_acquire();
            matmul_tiles(cb_m, cb_m, 0, 1, 0);  // M = M12 @ A4
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_m2);
            tile_regs_release();
            m2.push_back(1);
            mm.pop_front(2);
        }

        // 4) W = beta * (V - D_{1:T} * KS0) -> cb_tmp (or directly cb_u when NT == 1)
        kqs.wait_front(nc_eff);
#if !defined(GDN_BT_V3) && !defined(GDN_BT_OPT3)
        bet.wait_front(1);
#endif
        constexpr uint32_t W_DST_CB = (NT == 1u) ? cb_u : cb_tmp;
        if constexpr (NT == 1u) {
            u.reserve_back(nc_eff);
        } else {
            tmp.reserve_back(4);
        }
        pack_reconfig_data_format(W_DST_CB);
        if constexpr (NC == 1u) {
            tile_regs_acquire();
            reconfig_data_format(cb_kqs, cb_wy);
            mul_bcast_cols_init_short(cb_kqs, cb_wy);
            mul_tiles_bcast_cols(cb_kqs, cb_wy, 0, 0, 2);
            copy_in(cb_y, 8u + vs_eff, 0);
            sub_binary_tile_init();
            sub_bin_r4(0, 2, 0);
            copy_in(cb_beta, 0, 2);
            mul_binary_tile_init();
            mul_bin_r4(0, 2, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, W_DST_CB);
            tile_regs_release();
        } else {
            for (uint32_t j0 = 0; j0 < nc_eff; j0 += 2u) {
                tile_regs_acquire();
                reconfig_data_format(cb_kqs, cb_wy);
                mul_bcast_cols_init_short(cb_kqs, cb_wy);
                mul_tiles_bcast_cols(cb_kqs, cb_wy, j0 + 0u, 0, 2);
                mul_tiles_bcast_cols(cb_kqs, cb_wy, j0 + 1u, 0, 3);
                copy_in(cb_y, 8u + vs_eff + j0 + 0u, 0);
                copy_tile(cb_y, 8u + vs_eff + j0 + 1u, 1);
                sub_binary_tile_init();
                sub_bin_r4(0, 2, 0);
                sub_bin_r4(1, 3, 1);
                copy_in(cb_beta, 0, 2);
                mul_binary_tile_init();
                mul_bin_r4(0, 2, 0);
                mul_bin_r4(1, 2, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, W_DST_CB);
                pack_tile(1, W_DST_CB);
                tile_regs_release();
            }
        }
        if constexpr (NT == 1u) {
            u.push_back(nc_eff);
        } else {
            tmp.push_back(4);
        }
        y.pop_front(NY);
#ifndef GDN_BT_FUSE_KQ
        kqs.pop_front(nc_eff);
#endif
        bet.pop_front(1);

        // 5) U = M @ W -> cb_u[0..nc_eff-1] (when NT >= 2)
        if constexpr (NT >= 2u) {
            tmp.wait_front(4);
            m2.wait_front(1);
            u.reserve_back(nc_eff);
            reconfig_data_format<SrcOrder::Reverse>(cb_m2, cb_tmp);
            pack_reconfig_data_format(cb_u);
            matmul_init(cb_m2, cb_tmp, 0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < nc_eff; j++) matmul_tiles(cb_m2, cb_tmp, 0, j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nc_eff; j++) pack_tile(j, cb_u);
            tile_regs_release();
            u.push_back(nc_eff);
            tmp.pop_front(4);
            m2.pop_front(1);
        }
        // Signal Writer that U[0..nc_eff-1] is finalized in cb_u (overlaps O + Phase D!)
        st.reserve_back(1);
        st.push_back(1);

        // 6) O = D_{1:T} * QS0 + B @ U -> cb_o[0..nc_eff-1] (directly in place, ZERO scatter_o!)
        qs0.wait_front(nc_eff);
        u.wait_front(nc_eff);
        o.reserve_back(nc_eff);
        pack_reconfig_data_format(cb_o);
        tile_regs_acquire();
        reconfig_data_format(cb_qs0, cb_wy);
        mul_bcast_cols_init_short(cb_qs0, cb_wy);
        for (uint32_t j = 0; j < nc_eff; j++) mul_tiles_bcast_cols(cb_qs0, cb_wy, j, 0, j);
        reconfig_data_format<SrcOrder::Reverse>(cb_mat, cb_u);
        matmul_init(cb_mat, cb_u, 0);
        for (uint32_t j = 0; j < nc_eff; j++) matmul_tiles(cb_mat, cb_u, 1, j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < nc_eff; j++) pack_tile(j, cb_o);
        tile_regs_release();
        o.push_back(nc_eff);
        qs0.pop_front(nc_eff);
#ifdef GDN_BT_FUSE_KQ
        kqs.pop_front(nc_eff);
#endif
        u.pop_front(nc_eff);
        wy.pop_front(3);
        mat.pop_front(2);
#else
        for (uint32_t tk = 0; tk < NT; tk++) {
            sn.wait_front(S_TILES);

            // 1) Fused [kS; qS] = cb_kqn @ S (ALL NC cols in ONE acquire!)
            kqn.wait_front(4);
            kqs.reserve_back(NC);
            reconfig_data_format<SrcOrder::Reverse>(cb_kqn, cb_sn);
            pack_reconfig_data_format(cb_kqs);
            matmul_init(cb_kqn, cb_sn, 0);
            tile_regs_acquire();
            for (uint32_t ki = 0; ki < 4; ki++) {
                for (uint32_t j = 0; j < NC; j++) {
                    matmul_tiles(cb_kqn, cb_sn, ki, ki * NC + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < NC; j++) pack_tile(j, cb_kqs);
            tile_regs_release();
            kqs.push_back(NC);
            kqn.pop_front(4);

            // 2) u = (v - decay * kS) * beta
            kqs.wait_front(NC);
            vrow.wait_front(NC);
            dq.wait_front(3);
            bet.wait_front(1);
            u.reserve_back(NC);
            pack_reconfig_data_format(cb_u);
            if constexpr (NC == 1u) {
                tile_regs_acquire();
                reconfig_data_format(cb_kqs, cb_dq);
                mul_tiles_bcast_scalar_init_short(cb_kqs, cb_dq);
                mul_tiles_bcast_scalar(cb_kqs, cb_dq, 0, 0, 2);
                copy_in(cb_vrow, 0, 0);
                sub_binary_tile_init();
                sub_bin_r2(0, 2, 0);
                copy_in(cb_beta, 0, 2);
                mul_binary_tile_init();
                mul_bin_r2(0, 2, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_u);
                tile_regs_release();
            } else {
                for (uint32_t j0 = 0; j0 < NC; j0 += 2) {
                    tile_regs_acquire();
                    reconfig_data_format(cb_kqs, cb_dq);
                    mul_tiles_bcast_scalar_init_short(cb_kqs, cb_dq);
                    mul_tiles_bcast_scalar(cb_kqs, cb_dq, j0 + 0, 0, 2);
                    mul_tiles_bcast_scalar(cb_kqs, cb_dq, j0 + 1, 0, 3);
                    copy_in(cb_vrow, j0 + 0, 0);
                    copy_tile(cb_vrow, j0 + 1, 1);
                    sub_binary_tile_init();
                    sub_bin_r2(0, 2, 0);
                    sub_bin_r2(1, 3, 1);
                    copy_in(cb_beta, 0, 2);
                    mul_binary_tile_init();
                    mul_bin_r2(0, 2, 0);
                    mul_bin_r2(1, 2, 1);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_u);
                    pack_tile(1, cb_u);
                    tile_regs_release();
                }
            }
            u.push_back(NC);
            vrow.pop_front(NC);
            bet.pop_front(1);

            // 3) o = qk * u + shift_decay @ kqs (ALL NC cols in ONE acquire!)
            u.wait_front(NC);
            ot.reserve_back(NC);
            pack_reconfig_data_format(cb_ot);
            tile_regs_acquire();
            reconfig_data_format(cb_u, cb_dq);
            mul_tiles_bcast_scalar_init_short(cb_u, cb_dq);
            for (uint32_t j = 0; j < NC; j++) mul_tiles_bcast_scalar(cb_u, cb_dq, j, 1, j);
            reconfig_data_format<SrcOrder::Reverse>(cb_dq, cb_kqs);
            matmul_init(cb_dq, cb_kqs, 0);
            for (uint32_t j = 0; j < NC; j++) matmul_tiles(cb_dq, cb_kqs, 2, j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < NC; j++) pack_tile(j, cb_ot);
            tile_regs_release();
            ot.push_back(NC);
            kqs.pop_front(NC);

            // 4) S' = decay * S + kc @ u -> cb_sn (SKIP on tk == NT - 1!; batched KI_BATCH*NC==4!)
            kc.wait_front(4);
            if (tk < NT - 1) {
                sn.reserve_back(S_TILES);
                pack_reconfig_data_format(cb_sn);
                for (uint32_t k0 = 0; k0 < 4u; k0 += KI_BATCH) {
                    tile_regs_acquire();
                    reconfig_data_format(cb_sn, cb_dq);
                    mul_tiles_bcast_scalar_init_short(cb_sn, cb_dq);
                    for (uint32_t dki = 0; dki < KI_BATCH; dki++) {
                        const uint32_t ki = k0 + dki;
                        for (uint32_t j = 0; j < NC; j++) {
                            mul_tiles_bcast_scalar(cb_sn, cb_dq, ki * NC + j, 0, dki * NC + j);
                        }
                    }
                    reconfig_data_format<SrcOrder::Reverse>(cb_kc, cb_u);
                    matmul_init(cb_kc, cb_u, 0);
                    for (uint32_t dki = 0; dki < KI_BATCH; dki++) {
                        const uint32_t ki = k0 + dki;
                        for (uint32_t j = 0; j < NC; j++) {
                            matmul_tiles(cb_kc, cb_u, ki, j, dki * NC + j);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t t = 0; t < 4u; t++) pack_tile(t, cb_sn);
                    tile_regs_release();
                }
                sn.push_back(S_TILES);
            }
            sn.pop_front(S_TILES);
            u.pop_front(NC);
            kc.pop_front(4);
            dq.pop_front(3);
        }
        // Signal Writer that all NT u[0..NT-1] tiles are finalized in cb_u (overlaps Phase D!)
        st.reserve_back(1);
        st.push_back(1);
#endif

        // =====================================================================
        // Phase D: Batched RMSNorm (+ 1-tile sibling SS reduce when VSPLIT>1 or W4_VSPLIT) + gate(z) * onw -> cb_out[0..nc_eff-1]
        // =====================================================================
        o.wait_front(nc_eff);
        z.wait_front(nc_eff);

        tmp.reserve_back(4);
        reconfig_data_format(cb_o, cb_o);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_o, cb_o);
        tile_regs_acquire();
        for (uint32_t j = 0; j < nc_eff; j++) mul_tiles(cb_o, cb_o, j, j, j);
#ifdef GDN_BT_W4_VSPLIT
        add_binary_tile_init();
        if (is_w4) {
            add_bin_r4(0, 1, 0);
        } else {
            add_bin_r4(0, 1, 0);
            add_bin_r4(2, 3, 2);
            add_bin_r4(0, 2, 0);
        }
#else
        if constexpr (NC == 4u) {
            add_binary_tile_init();
            add_bin_r4(0, 1, 0);
            add_bin_r4(2, 3, 2);
            add_bin_r4(0, 2, 0);
        } else if constexpr (NC == 2u) {
            add_binary_tile_init();
            add_bin_r4(0, 1, 0);
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

#ifdef GDN_BT_W4_VSPLIT
        if (is_w4) {
            CircularBuffer ss_in(cb_ss_in), ss_out(cb_ss_out);
            tmp.wait_front(4);
            ss_out.reserve_back(1);
            reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
            pack_reconfig_data_format(cb_ss_out);
            matmul_init(cb_tmp, cb_ones, 0);
            tile_regs_acquire();
            matmul_tiles(cb_tmp, cb_ones, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ss_out);
            tile_regs_release();
            tmp.pop_front(4);
            ss_out.push_back(1);

            ss_in.wait_front(2);
            scal.reserve_back(2);
            pack_reconfig_data_format(cb_scal);
            tile_regs_acquire();
            copy_in(cb_ss_in, 0, 0);
            copy_in(cb_ss_in, 1, 1);
            add_binary_tile_init();
            add_bin_r4(0, 1, 0);
            binop_with_scalar_tile_init();
            mul_unary_r4(0, INV_V);
            add_unary_r4(0, NORM_EPS);
            rsqrt_tile_init();
            rsqrt_r4(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_scal);
            tile_regs_release();
            ss_in.pop_front(2);
            scal.push_back(2);
        } else {
            tmp.wait_front(4);
            scal.reserve_back(2);
            reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
            pack_reconfig_data_format(cb_scal);
            matmul_init(cb_tmp, cb_ones, 0);
            tile_regs_acquire();
            matmul_tiles(cb_tmp, cb_ones, 0, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_r4(0, INV_V);
            add_unary_r4(0, NORM_EPS);
            rsqrt_tile_init();
            rsqrt_r4(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_scal);
            tile_regs_release();
            tmp.pop_front(4);
            scal.push_back(2);
        }
#else
        if constexpr (VSPLIT == 1u) {
            tmp.wait_front(4);
            scal.reserve_back(2);
            reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
            pack_reconfig_data_format(cb_scal);
            matmul_init(cb_tmp, cb_ones, 0);
            tile_regs_acquire();
            matmul_tiles(cb_tmp, cb_ones, 0, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_r4(0, INV_V);
            add_unary_r4(0, NORM_EPS);
            rsqrt_tile_init();
            rsqrt_r4(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_scal);
            tile_regs_release();
            tmp.pop_front(4);
            scal.push_back(2);
        } else {
            CircularBuffer ss_in(cb_ss_in), ss_out(cb_ss_out);
            tmp.wait_front(4);
            ss_out.reserve_back(1);
            reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
            pack_reconfig_data_format(cb_ss_out);
            matmul_init(cb_tmp, cb_ones, 0);
            tile_regs_acquire();
            matmul_tiles(cb_tmp, cb_ones, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ss_out);
            tile_regs_release();
            tmp.pop_front(4);
            ss_out.push_back(1);

            ss_in.wait_front(VSPLIT);
            scal.reserve_back(2);
            pack_reconfig_data_format(cb_scal);
            tile_regs_acquire();
            copy_in(cb_ss_in, 0, 0);
            for (uint32_t s = 1u; s < VSPLIT; s++) {
                copy_in(cb_ss_in, s, 1);
                add_binary_tile_init();
                add_bin_r4(0, 1, 0);
            }
            binop_with_scalar_tile_init();
            mul_unary_r4(0, INV_V);
            add_unary_r4(0, NORM_EPS);
            rsqrt_tile_init();
            rsqrt_r4(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_scal);
            tile_regs_release();
            ss_in.pop_front(VSPLIT);
            scal.push_back(2);
        }
#endif

        scal.wait_front(2);
        out.reserve_back(nc_eff);
        pack_reconfig_data_format(cb_out);
        if constexpr (NC == 1u) {
            tile_regs_acquire();
            reconfig_data_format(cb_o, cb_scal);
            mul_tiles_init(cb_o, cb_scal);
            mul_tiles(cb_o, cb_scal, 0, 0, 0);
            copy_in(cb_z, 0, 2);
#ifdef GDNQ_SIGMOID_GATE
            sigmoid_tile_init();
            sigmoid_r4(2);
#else
            silu_tile_init();
            silu_tile(2);
#endif
            mul_binary_tile_init();
            mul_bin_r4(0, 2, 0);
            copy_in(cb_onw, 0, 2);
            mul_binary_tile_init();
            mul_bin_r4(0, 2, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        } else {
#ifdef GDN_BT_W4_VSPLIT
            const uint32_t onw_off = is_w4 ? vs_eff : 0u;
#else
            constexpr uint32_t onw_off = 0u;
#endif
            for (uint32_t j0 = 0; j0 < nc_eff; j0 += 2) {
                tile_regs_acquire();
                reconfig_data_format(cb_o, cb_scal);
                mul_tiles_init(cb_o, cb_scal);
                mul_tiles(cb_o, cb_scal, j0 + 0, 0, 0);
                mul_tiles(cb_o, cb_scal, j0 + 1, 0, 1);
                copy_in(cb_z, j0 + 0, 2);
                copy_tile(cb_z, j0 + 1, 3);
#ifdef GDNQ_SIGMOID_GATE
                sigmoid_tile_init();
                sigmoid_r4(2);
                sigmoid_r4(3);
#else
                silu_tile_init();
                silu_tile(2);
                silu_tile(3);
#endif
                mul_binary_tile_init();
                mul_bin_r4(0, 2, 0);
                mul_bin_r4(1, 3, 1);
                copy_in(cb_onw, onw_off + j0 + 0, 2);
                copy_tile(cb_onw, onw_off + j0 + 1, 3);
                mul_binary_tile_init();
                mul_bin_r4(0, 2, 0);
                mul_bin_r4(1, 3, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                pack_tile(1, cb_out);
                tile_regs_release();
            }
        }
        out.push_back(nc_eff);
        scal.pop_front(2);
        o.pop_front(nc_eff);
        z.pop_front(nc_eff);
    }

    cones.pop_front(1);
    onw.pop_front(NC);
#ifdef GDN_BT_V2
    eye.pop_front(1);
#endif
}
