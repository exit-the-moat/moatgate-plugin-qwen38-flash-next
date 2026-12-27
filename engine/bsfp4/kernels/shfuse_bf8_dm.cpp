// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// shfuse_bf8_dm.cpp: 1-Program Generalized Fused BF8 TPShared (SwiGLU + sigmoid gate).
// Supports H=2048 (64 spread10 cores) & H=2560 (80 spread10 cores), arbitrary IT (e.g. 4, 5, 8, 10, 11, 16, 20),
// and MT=1..4 (M=1..128: B=1 M=8, B=4 M=32, B=32 M=64/128) with native bfloat8_b weights (ZERO requantization!).
//
// CTAs: [ROLE, HT, IT, KS, KS_SG, N_KRED_CB, MT, N_MCAST_RECTS] + TensorAccessorArgs(x, w_p1, w_p2, out)
// Common RTAs (21 uint32s):
//   [x_addr, wp1_addr, wp2_addr, out_addr, c0_x, c0_y,
//    r0_x0, r0_y0, r0_x1, r0_y1, r0_nd,
//    r1_x0, r1_y0, r1_x1, r1_y1, r1_nd,
//    r2_x0, r2_y0, r2_x1, r2_y1, r2_nd]
// Per-core RTA (12 uint32s):
//   [has_p1, is_sg, has_p2, p2_cid, col, k_start, k_cnt, is_red, red_x, red_y, kred_slot, ht]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x       = 0;  // 8*MT tiles bf16 (2048 B)
constexpr uint32_t cb_w1      = 1;  // 8 tiles bf8 (1088 B)
constexpr uint32_t cb_p1      = 2;  // MT tiles bf16 (2048 B)
constexpr uint32_t cb_kred    = 3;  // N_KRED_CB*MT tiles bf16 (2048 B)
constexpr uint32_t cb_a_out   = 4;  // MT tiles bf16 (2048 B)
constexpr uint32_t cb_act_all = 5;  // (IT+1)*MT tiles bf16 (2048 B)
constexpr uint32_t cb_w2      = 6;  // IT tiles bf8 (1088 B)
constexpr uint32_t cb_out     = 16; // 2*min(MT,2) tiles bf16 (2048 B)
constexpr uint32_t cb_val     = 17; // 1 page 64B (for mcast semaphore source)

constexpr uint32_t SEM_KRED      = 0;
constexpr uint32_t SEM_P1_DONE   = 1;
constexpr uint32_t SEM_MCAST_RDY = 2;
constexpr uint32_t SEM_ACT_VAL   = 3;
constexpr uint32_t SEM_C0_GO     = 4;
#ifdef SHFUSE_BF8_MCAST_X
constexpr uint32_t SEM_X_RDY     = 5;
constexpr uint32_t SEM_X_VAL     = 6;
#endif

void kernel_main() {
    constexpr uint32_t ROLE          = get_compile_time_arg_val(0); // 0=NCRISC(NOC_0), 1=BRISC(NOC_1)
    constexpr uint32_t HT            = get_compile_time_arg_val(1); // 64 (H=2048) or 80 (H=2560)
    constexpr uint32_t IT            = get_compile_time_arg_val(2); // I_loc / 32 (4, 5, 8, 10, 11, 16, 20...)
    constexpr uint32_t KS            = get_compile_time_arg_val(3); // gate/up K-split
    constexpr uint32_t KS_SG         = get_compile_time_arg_val(4); // sg K-split
    constexpr uint32_t N_KRED_CB     = get_compile_time_arg_val(5); // max(2*KS-1, KS_SG-1, 1)
    constexpr uint32_t MT            = get_compile_time_arg_val(6); // 1..4 (M=1..128)
    constexpr uint32_t N_MCAST_RECTS = get_compile_time_arg_val(7); // 2 (HT=80) or 3 (HT=64)

    constexpr uint32_t TB_BF16   = 2048u;
    constexpr uint32_t TB_BF8    = 1088u;
    constexpr uint32_t ACT_TILES = (IT + 1u) * MT;
    constexpr uint32_t ACT_BYTES = ACT_TILES * TB_BF16;

    constexpr auto x_a   = TensorAccessorArgs<8>();
    constexpr auto wp1_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto wp2_a = TensorAccessorArgs<wp1_a.next_compile_time_args_offset()>();
    constexpr auto out_a = TensorAccessorArgs<wp2_a.next_compile_time_args_offset()>();

    const uint32_t x_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t wp1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wp2_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t c0_x     = get_common_arg_val<uint32_t>(4);
    const uint32_t c0_y     = get_common_arg_val<uint32_t>(5);

    const uint32_t has_p1    = get_arg_val<uint32_t>(0);
    const uint32_t is_sg     = get_arg_val<uint32_t>(1);
    const uint32_t has_p2    = get_arg_val<uint32_t>(2);
    const uint32_t p2_cid    = get_arg_val<uint32_t>(3);
    const uint32_t col       = get_arg_val<uint32_t>(4);
    const uint32_t k_start   = get_arg_val<uint32_t>(5);
    const uint32_t k_cnt     = get_arg_val<uint32_t>(6);
    const uint32_t is_red    = get_arg_val<uint32_t>(7);
    const uint32_t red_x     = get_arg_val<uint32_t>(8);
    const uint32_t red_y     = get_arg_val<uint32_t>(9);
    const uint32_t kred_slot = get_arg_val<uint32_t>(10);
    const uint32_t ht        = get_arg_val<uint32_t>(11);

    const uint32_t act_base  = get_write_ptr(cb_act_all);
    const uint32_t kred_base = get_write_ptr(cb_kred);

    if constexpr (ROLE == 0) {
        // =====================================================================
        // ROLE 0 (NCRISC, NOC_0):
        //   1. Phase-2 cores: reserve cb_act_all + signal Core (0,0) SEM_MCAST_RDY (p2_cid>0)
        //   2. Phase-1 cores: stream W_p1 (k_cnt tiles, bf8) -> cb_w1
        //   3. Phase-2 cores: prefetch ALL IT tiles of W_p2[:, ht] -> cb_w2 (overlapped!)
        //   4. Core (0,0): wait SEM_C0_GO & SEM_MCAST_RDY==(HT-1) -> NOC_0 multicast cb_act_all
        //      Other Phase-2 cores: wait SEM_ACT_VAL==1 -> push cb_act_all
        // =====================================================================
        CircularBuffer cw1(cb_w1), cw2(cb_w2), cact(cb_act_all);
        if (has_p2) {
            cact.reserve_back(ACT_TILES);
            if (p2_cid > 0u) {
                noc_semaphore_inc(get_noc_addr(c0_x, c0_y, get_semaphore(SEM_MCAST_RDY)), 1);
                noc_async_atomic_barrier();
            }
        }

        if (has_p1) {
            const auto wp1T = TensorAccessor(wp1_a, wp1_addr, TB_BF8);
            const uint32_t w1_base = col * HT + k_start;
            for (uint32_t k = 0; k < k_cnt; ) {
                const uint32_t c = (k_cnt - k >= 4u) ? 4u : (k_cnt - k);
                cw1.reserve_back(c);
                const uint32_t dst = cw1.get_write_ptr();
                for (uint32_t j = 0; j < c; j++) {
                    noc_async_read(wp1T.get_noc_addr(w1_base + k + j), dst + j * TB_BF8, TB_BF8);
                }
                noc_async_read_barrier();
                cw1.push_back(c);
                k += c;
            }
        }

        if (!has_p2) {
            return;
        }

        // Prefetch W_p2[:, ht] (IT tiles bf8) IMMEDIATELY while Phase 1 reduction/gather runs!
        const auto wp2T = TensorAccessor(wp2_a, wp2_addr, TB_BF8);
        cw2.reserve_back(IT);
        const uint32_t w2_dst = cw2.get_write_ptr();
        const uint32_t w2_base = ht * IT;
        for (uint32_t i = 0; i < IT; i++) {
            noc_async_read(wp2T.get_noc_addr(w2_base + i), w2_dst + i * TB_BF8, TB_BF8);
        }
        noc_async_read_barrier();
        cw2.push_back(IT);

        if (p2_cid == 0u) {
            volatile tt_l1_ptr uint32_t* go_ptr  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_C0_GO));
            volatile tt_l1_ptr uint32_t* rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_MCAST_RDY));
            noc_semaphore_wait(go_ptr, 1);
            noc_semaphore_set(go_ptr, 0);
            noc_semaphore_wait(rdy_ptr, HT - 1u);
            noc_semaphore_set(rdy_ptr, 0);
            asm volatile("fence" ::: "memory");

            for (uint32_t r = 0; r < N_MCAST_RECTS; r++) {
                const uint32_t b = 6u + r * 5u;
                const uint32_t x0 = get_common_arg_val<uint32_t>(b + 0u);
                const uint32_t y0 = get_common_arg_val<uint32_t>(b + 1u);
                const uint32_t x1 = get_common_arg_val<uint32_t>(b + 2u);
                const uint32_t y1 = get_common_arg_val<uint32_t>(b + 3u);
                const uint32_t nd = get_common_arg_val<uint32_t>(b + 4u);
                noc_async_write_multicast(act_base, get_noc_multicast_addr(x0, y0, x1, y1, act_base), ACT_BYTES, nd, false);
            }
            noc_async_write_barrier();

            const uint32_t val_l1 = get_write_ptr(cb_val);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_l1) = 1u;
            asm volatile("fence" ::: "memory");
            const uint32_t sem_act = get_semaphore(SEM_ACT_VAL);
            for (uint32_t r = 0; r < N_MCAST_RECTS; r++) {
                const uint32_t b = 6u + r * 5u;
                const uint32_t x0 = get_common_arg_val<uint32_t>(b + 0u);
                const uint32_t y0 = get_common_arg_val<uint32_t>(b + 1u);
                const uint32_t x1 = get_common_arg_val<uint32_t>(b + 2u);
                const uint32_t y1 = get_common_arg_val<uint32_t>(b + 3u);
                const uint32_t nd = get_common_arg_val<uint32_t>(b + 4u);
                noc_semaphore_set_multicast(val_l1, get_noc_multicast_addr(x0, y0, x1, y1, sem_act), nd, false);
            }
            noc_async_write_barrier();
            cact.push_back(ACT_TILES);
        } else {
            volatile tt_l1_ptr uint32_t* aval_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ACT_VAL));
            noc_semaphore_wait(aval_ptr, 1);
            noc_semaphore_set(aval_ptr, 0);
            asm volatile("fence" ::: "memory");
            cact.push_back(ACT_TILES);
        }
    } else {
        // =====================================================================
        // ROLE 1 (BRISC, NOC_1):
        //   1. Phase-1 cores: stream x[0..MT-1, k_start..+k_cnt] -> cb_x (overlapped with NOC_0 W_p1!)
        //   2. K-reduction unicasts & SwiGLU/sigmoid gather -> Core (0,0) cb_act_all
        //   3. Phase-2 cores: write output tiles out[0..MT-1, ht]
        // =====================================================================
        CircularBuffer cx(cb_x), cp1(cb_p1), ckred(cb_kred), caout(cb_a_out), cout(cb_out);

        if (has_p1) {
            if (is_red) {
                ckred.reserve_back(N_KRED_CB * MT);
            }

            const auto xT = TensorAccessor(x_a, x_addr, TB_BF16);
#ifdef SHFUSE_BF8_MCAST_X
            const uint32_t xldr_x   = get_arg_val<uint32_t>(12);
            const uint32_t xldr_y   = get_arg_val<uint32_t>(13);
            const uint32_t n_xrects = get_arg_val<uint32_t>(14);
            if (col == 0u) {
                for (uint32_t k = 0; k < k_cnt; ) {
                    const uint32_t c = (k_cnt - k >= 4u) ? 4u : (k_cnt - k);
                    const uint32_t cx_n = c * MT;
                    cx.reserve_back(cx_n);
                    const uint32_t dst = cx.get_write_ptr();
                    for (uint32_t j = 0; j < c; j++) {
                        for (uint32_t mt = 0; mt < MT; mt++) {
                            noc_async_read(xT.get_noc_addr(mt * HT + k_start + k + j), dst + (j * MT + mt) * TB_BF16, TB_BF16);
                        }
                    }
                    noc_async_read_barrier();

                    volatile tt_l1_ptr uint32_t* xrdy = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X_RDY));
                    noc_semaphore_wait(xrdy, 2u * IT);
                    noc_semaphore_set(xrdy, 0);

                    const uint32_t xbytes = cx_n * TB_BF16;
                    for (uint32_t ri = 0; ri < n_xrects; ri++) {
                        const uint32_t b   = 15u + ri * 4u;
                        const uint32_t mx0 = get_arg_val<uint32_t>(b + 0u);
                        const uint32_t my  = get_arg_val<uint32_t>(b + 1u);
                        const uint32_t mx1 = get_arg_val<uint32_t>(b + 2u);
                        const uint32_t mn  = get_arg_val<uint32_t>(b + 3u);
                        const uint32_t sx0 = (noc_index == 0) ? mx0 : mx1;
                        const uint32_t sx1 = (noc_index == 0) ? mx1 : mx0;
                        noc_async_write_multicast(dst, get_noc_multicast_addr(sx0, my, sx1, my, dst), xbytes, mn, false);
                    }
                    noc_async_write_barrier();

                    const uint32_t xval_l1 = get_write_ptr(cb_val) + 16u;
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xval_l1) = 1u;
                    asm volatile("fence" ::: "memory");
                    const uint32_t sem_xv = get_semaphore(SEM_X_VAL);
                    for (uint32_t ri = 0; ri < n_xrects; ri++) {
                        const uint32_t b   = 15u + ri * 4u;
                        const uint32_t mx0 = get_arg_val<uint32_t>(b + 0u);
                        const uint32_t my  = get_arg_val<uint32_t>(b + 1u);
                        const uint32_t mx1 = get_arg_val<uint32_t>(b + 2u);
                        const uint32_t mn  = get_arg_val<uint32_t>(b + 3u);
                        const uint32_t sx0 = (noc_index == 0) ? mx0 : mx1;
                        const uint32_t sx1 = (noc_index == 0) ? mx1 : mx0;
                        noc_semaphore_set_multicast(xval_l1, get_noc_multicast_addr(sx0, my, sx1, my, sem_xv), mn, false);
                    }
                    noc_async_write_barrier();
                    cx.push_back(cx_n);
                    k += c;
                }
            } else {
                for (uint32_t k = 0; k < k_cnt; ) {
                    const uint32_t c = (k_cnt - k >= 4u) ? 4u : (k_cnt - k);
                    const uint32_t cx_n = c * MT;
                    cx.reserve_back(cx_n);
                    noc_semaphore_inc(get_noc_addr(xldr_x, xldr_y, get_semaphore(SEM_X_RDY)), 1);
                    volatile tt_l1_ptr uint32_t* xval = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X_VAL));
                    noc_semaphore_wait(xval, 1);
                    noc_semaphore_set(xval, 0);
                    noc_async_atomic_barrier();
                    cx.push_back(cx_n);
                    k += c;
                }
            }
#else
            for (uint32_t k = 0; k < k_cnt; ) {
                const uint32_t c = (k_cnt - k >= 4u) ? 4u : (k_cnt - k);
                const uint32_t cx_n = c * MT;
                cx.reserve_back(cx_n);
                const uint32_t dst = cx.get_write_ptr();
                for (uint32_t j = 0; j < c; j++) {
                    for (uint32_t mt = 0; mt < MT; mt++) {
                        noc_async_read(xT.get_noc_addr(mt * HT + k_start + k + j), dst + (j * MT + mt) * TB_BF16, TB_BF16);
                    }
                }
                noc_async_read_barrier();
                cx.push_back(cx_n);
                k += c;
            }
#endif

            if (!is_red) {
                cp1.wait_front(MT);
                noc_async_write(
                    cp1.get_read_ptr(),
                    get_noc_addr(red_x, red_y, kred_base + kred_slot * MT * TB_BF16),
                    MT * TB_BF16
                );
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(red_x, red_y, get_semaphore(SEM_KRED)), 1);
                noc_async_atomic_barrier();
                cp1.pop_front(MT);
            } else {
                const uint32_t n_expect = is_sg ? (KS_SG - 1u) : (2u * KS - 1u);
                if (n_expect > 0u) {
                    volatile tt_l1_ptr uint32_t* kr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_KRED));
                    noc_semaphore_wait(kr_ptr, n_expect);
                    noc_semaphore_set(kr_ptr, 0);
                    asm volatile("fence" ::: "memory");
                }
                ckred.push_back(N_KRED_CB * MT);

                caout.wait_front(MT);
                if (!is_sg && has_p2 && p2_cid == 0u) {
                    // Core (0,0) IS R_0: DMA-copy a[0, 0..MT-1] locally to act_base + 0, wait for IT remote tiles
                    noc_async_read(get_noc_addr(c0_x, c0_y, caout.get_read_ptr()), act_base, MT * TB_BF16);
                    noc_async_read_barrier();
                    caout.pop_front(MT);

                    volatile tt_l1_ptr uint32_t* p1d_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_P1_DONE));
                    noc_semaphore_wait(p1d_ptr, IT);
                    noc_semaphore_set(p1d_ptr, 0);
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_inc(get_noc_addr(c0_x, c0_y, get_semaphore(SEM_C0_GO)), 1);
                    noc_async_atomic_barrier();
                } else {
                    const uint32_t c0_slot = is_sg ? IT : col;
                    noc_async_write(
                        caout.get_read_ptr(),
                        get_noc_addr(c0_x, c0_y, act_base + c0_slot * MT * TB_BF16),
                        MT * TB_BF16
                    );
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(c0_x, c0_y, get_semaphore(SEM_P1_DONE)), 1);
                    noc_async_atomic_barrier();
                    caout.pop_front(MT);
                }
            }
        }

        if (!has_p2) {
            return;
        }

        // Phase 2: write MT output tiles out[0..MT-1, ht]
        const auto outT = TensorAccessor(out_a, out_addr, TB_BF16);
        constexpr uint32_t M2_STEP = (MT > 4u) ? 4u : 2u;
        for (uint32_t m0 = 0; m0 < MT; m0 += M2_STEP) {
            const uint32_t m_cnt = (MT - m0 >= M2_STEP) ? M2_STEP : (MT - m0);
            cout.wait_front(m_cnt);
            const uint32_t rptr = cout.get_read_ptr();
            for (uint32_t dm = 0; dm < m_cnt; dm++) {
                noc_async_write(rptr + dm * TB_BF16, outT.get_noc_addr((m0 + dm) * HT + ht), TB_BF16);
            }
            noc_async_write_barrier();
            cout.pop_front(m_cnt);
        }
    }
}
