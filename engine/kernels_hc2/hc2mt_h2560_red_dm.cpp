// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hc2mt_h2560_red_dm.cpp: Multi-Tile (MT = 1..8) H=2560 HC reducer DM!
// Default: 4-core reducer (SR[0..3]).
// Opt-in -DHC2MT_FAST=1: 8-core split pipelined reducer (SR_A[0..3] for nt=0..5, SR_B[0..3] for nt=6..10):
//   - Early ss arrival -> early rq broadcast to workers (cb_zl[4] + 256, W_SEM_RQ)
//   - Pipelined Batch 0 (4 tiles) + Batch 1 (2 tiles SR_A / 1 tile SR_B)
//   - SR_B[0] writes zl[6..9] -> cb_zl[0..3], packed 256-B v -> cb_zl[4] + 0 -> W_SEM_ZLB
//   - SR_A[0] writes zl[0..5] -> cb_zl[5..10] -> W_SEM_ZLA
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_ones = 2, cb_st = 8, cb_r = 9, cb_rrow = 11;
constexpr uint32_t cb_q = 12, cb_q123 = 13, cb_zl_out = 14, cb_rb_out = 15;
constexpr uint32_t cb_zl = 16;
#ifdef HC2MT_FAST
constexpr uint32_t cb_st_ss = 30, cb_st_4 = 31;
constexpr uint32_t W_SEM_RQ = 0, W_SEM_ZLA = 1, W_SEM_ZLB = 5;
constexpr uint32_t R_SEM_P1_A = 0, R_SEM_P1_B1 = 0, R_SEM_Q = 1, R_SEM_SCR = 2;
constexpr uint32_t R_SEM_SS = 3, R_SEM_P1_B2 = 4, R_SEM_RQ_ARR = 5, R_SEM_Q2 = 6;
#ifdef HC2MT_V3
constexpr uint32_t R_SEM_P1_A_O = 7, R_SEM_P1_B1_O = 7, R_SEM_Q_O = 8;
constexpr uint32_t R_SEM_SS_O = 9, R_SEM_P1_B2_O = 10, R_SEM_RQ_ARR_O = 11, R_SEM_Q2_O = 12;
#ifdef HC2MT_V3_SPLIT_CB
constexpr uint32_t W_SEM_SS_ADDR = 10, W_SEM_ST_ADDR = 11, W_SEM_ST4_ADDR = 12;
constexpr uint32_t R_SEM_ZL_ADDR = 13;
#endif
#ifdef HC2MT_V3_RED12
constexpr uint32_t W_SEM_ZLC = 13;
#endif
#endif
#endif

constexpr uint32_t BF_PAGE = 2048;

static FORCE_INLINE void broadcast_rows32_to_tile(uint32_t* dst32, const uint16_t* vals32) {
    for (uint32_t t = 0; t < 16; t++) {
        const uint16_t v = vals32[t];
        const uint32_t vp = (uint32_t(v) << 16) | uint32_t(v);
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; i++) {
            dst32[t * 8 + i] = vp;
            dst32[128 + t * 8 + i] = vp;
        }
    }
    for (uint32_t r = 0; r < 16; r++) {
        const uint16_t v = vals32[16 + r];
        const uint32_t vp = (uint32_t(v) << 16) | uint32_t(v);
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; i++) {
            dst32[256 + r * 8 + i] = vp;
            dst32[384 + r * 8 + i] = vp;
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t COMBINE = get_compile_time_arg_val(1);
    constexpr uint32_t MT      = get_compile_time_arg_val(2);
    constexpr auto ib_a        = TensorAccessorArgs<3>();

    const uint32_t rid = get_arg_val<uint32_t>(0);
#ifdef HC2MT_FAST
    const uint32_t grp = get_arg_val<uint32_t>(1);  // 0 = SR_A (nt=0..5), 1 = SR_B (nt=6..10)

    if constexpr (ROLE == 0) {
        const uint32_t wa_x0 = get_arg_val<uint32_t>(2), wa_y0 = get_arg_val<uint32_t>(3);
        const uint32_t wa_x1 = get_arg_val<uint32_t>(4), wa_y1 = get_arg_val<uint32_t>(5);
        const uint32_t wb_x0 = get_arg_val<uint32_t>(6), wb_y0 = get_arg_val<uint32_t>(7);
        const uint32_t wb_x1 = get_arg_val<uint32_t>(8), wb_y1 = get_arg_val<uint32_t>(9);
        const uint32_t sr0_x = get_arg_val<uint32_t>(10), sr0_y = get_arg_val<uint32_t>(11);
        const uint32_t ib_addr = get_arg_val<uint32_t>(12);

        const uint32_t wa_n = (wa_x1 - wa_x0 + 1u) * (wa_y1 - wa_y0 + 1u);
        const uint32_t wb_n = (wb_x1 - wb_x0 + 1u) * (wb_y1 - wb_y0 + 1u);

        CircularBuffer c1(cb_ones), cst_ss(cb_st_ss), crrow(cb_rrow), cst(cb_st), cst4(cb_st_4);
        CircularBuffer cr(cb_r), crbo(cb_rb_out);
#ifndef HC2MT_V3_SPLIT_CB
        CircularBuffer czl_pad(cb_zl);
#endif
        c1.reserve_back(1);
        crbo.reserve_back(2);

        const uint32_t p0 = crbo.get_write_ptr();
        const uint32_t p1 = p0 + BF_PAGE;
#ifdef HC2MT_V3
        volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 1024u);
#else
        volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 256u);
#endif
        if (rid == 0u) {
            fl[0] = 0u; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
            asm volatile("fence" ::: "memory");
        }

        // Zero unused rows 20..31 of cb_st_ss (Face 2 + Face 3) ONCE (both slots in V3!)
        {
            const uint32_t ss_tile0 = cst_ss.get_write_ptr();
#ifdef HC2MT_V3
            for (uint32_t sl = 0u; sl < 2u; sl++) {
                const uint32_t ss_tile = ss_tile0 + sl * BF_PAGE;
                volatile tt_l1_ptr uint32_t* z2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ss_tile + 1024u + 4u * 32u);
                volatile tt_l1_ptr uint32_t* z3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ss_tile + 1536u + 4u * 32u);
                for (uint32_t i = 0; i < 96u; i++) {
                    z2[i] = 0u;
                    z3[i] = 0u;
                }
            }
#else
            const uint32_t ss_tile = ss_tile0;
            volatile tt_l1_ptr uint32_t* z2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ss_tile + 1024u + 4u * 32u);
            volatile tt_l1_ptr uint32_t* z3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ss_tile + 1536u + 4u * 32u);
            for (uint32_t i = 0; i < 96u; i++) {
                z2[i] = 0u;
                z3[i] = 0u;
            }
#endif
        }

        // Build cb_ones ONCE (stays resident across all MT tiles!)
        uint32_t* o32 = reinterpret_cast<uint32_t*>(c1.get_write_ptr());
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; i++) o32[i] = 0x3F803F80u;
        o32[128] = 0x3F803F80u;
        o32[129] = 0x3F803F80u;
        for (uint32_t i = 2; i < 8; i++) o32[128 + i] = 0u;
        asm volatile("fence" ::: "memory");
        c1.push_back(1);

        const uint32_t sx0 = (noc_index == 0) ? wa_x0 : wa_x1;
        const uint32_t sy0 = (noc_index == 0) ? wa_y0 : wa_y1;
        const uint32_t sx1 = (noc_index == 0) ? wa_x1 : wa_x0;
        const uint32_t sy1 = (noc_index == 0) ? wa_y1 : wa_y0;
        const uint32_t bx0 = (noc_index == 0) ? wb_x0 : wb_x1;
        const uint32_t by0 = (noc_index == 0) ? wb_y0 : wb_y1;
        const uint32_t bx1 = (noc_index == 0) ? wb_x1 : wb_x0;
        const uint32_t by1 = (noc_index == 0) ? wb_y1 : wb_y0;
#ifdef HC2MT_V3_SPLIT_CB
        if (grp == 0u && rid == 0u) {
            volatile tt_l1_ptr uint32_t* asrc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p0 + 512u);
            asrc[0]  = cst_ss.get_write_ptr();
            asrc[16] = cst.get_write_ptr();
            asrc[32] = cst4.get_write_ptr();
            asm volatile("fence" ::: "memory");
            noc_semaphore_set_multicast(p0 + 512u,        get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(W_SEM_SS_ADDR)),  wa_n);
            noc_semaphore_set_multicast(p0 + 512u,        get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(W_SEM_SS_ADDR)),  wb_n);
            noc_semaphore_set_multicast(p0 + 512u + 64u,  get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(W_SEM_ST_ADDR)),  wa_n);
            noc_semaphore_set_multicast(p0 + 512u + 64u,  get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(W_SEM_ST_ADDR)),  wb_n);
            noc_semaphore_set_multicast(p0 + 512u + 128u, get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(W_SEM_ST4_ADDR)), wa_n);
            noc_semaphore_set_multicast(p0 + 512u + 128u, get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(W_SEM_ST4_ADDR)), wb_n);
            noc_async_write_barrier();
        }
        volatile tt_l1_ptr uint32_t* sem_zl_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_ZL_ADDR));
        uint32_t zdst = 0u;
#else
        const uint32_t zdst = czl_pad.get_write_ptr();
#endif

        volatile tt_l1_ptr uint32_t* sem_ss  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_SS));
        volatile tt_l1_ptr uint32_t* sem_p1  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_P1_A));
        volatile tt_l1_ptr uint32_t* sem_b2  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_P1_B2));
        volatile tt_l1_ptr uint32_t* sem_rqa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_RQ_ARR));
#ifdef HC2MT_V3
        volatile tt_l1_ptr uint32_t* sem_ss_o  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_SS_O));
        volatile tt_l1_ptr uint32_t* sem_p1_o  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_P1_A_O));
        volatile tt_l1_ptr uint32_t* sem_b2_o  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_P1_B2_O));
        volatile tt_l1_ptr uint32_t* sem_rqa_o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_RQ_ARR_O));
#endif

        for (uint32_t mt = 0; mt < MT; mt++) {
#ifdef HC2MT_V3
            const uint32_t odd      = mt & 1u;
            const uint32_t target20 = ((mt >> 1) + 1u) * 20u;
            const uint32_t target3  = ((mt >> 1) + 1u) * 3u;
            volatile tt_l1_ptr uint32_t* cur_ss  = odd ? sem_ss_o  : sem_ss;
            volatile tt_l1_ptr uint32_t* cur_p1  = odd ? sem_p1_o  : sem_p1;
            volatile tt_l1_ptr uint32_t* cur_b2  = odd ? sem_b2_o  : sem_b2;
            volatile tt_l1_ptr uint32_t* cur_rqa = odd ? sem_rqa_o : sem_rqa;
            const uint32_t rqa_sem_id = odd ? R_SEM_RQ_ARR_O : R_SEM_RQ_ARR;
#else
            const uint32_t target20 = (mt + 1u) * 20u;
            const uint32_t target3  = (mt + 1u) * 3u;
            volatile tt_l1_ptr uint32_t* cur_ss  = sem_ss;
            volatile tt_l1_ptr uint32_t* cur_p1  = sem_p1;
            volatile tt_l1_ptr uint32_t* cur_b2  = sem_b2;
            volatile tt_l1_ptr uint32_t* cur_rqa = sem_rqa;
            const uint32_t rqa_sem_id = R_SEM_RQ_ARR;
#endif
            const uint32_t m1       = mt + 1u;

            // 1. EARLY ss arrival from 20 workers -> TRISC computes R[rid]
            cst_ss.reserve_back(1);
            crrow.reserve_back(1);
            noc_semaphore_wait_min(cur_ss, target20);
            cst_ss.push_back(1);
#ifdef HC2MT_V3_SPLIT_CB
            if (mt == 0u && rid == 0u) {
                noc_semaphore_wait_min(sem_zl_addr, 1u);
                invalidate_l1_cache();
                zdst = *sem_zl_addr;
            }
#endif

            // 2. Build cb_rrow + on SR_B: gather rq[0..3][0..31] (256 B) at SR_B[0] and multicast early to all 80 workers!
            uint16_t rq_loc[32];
            {
                cr.wait_front(1);
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* r16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cr.get_read_ptr());
                uint16_t r_loc[32];
                for (uint32_t t = 0; t < 16; t++) {
                    const uint16_t r0 = r16[t];
                    const uint16_t r1 = r16[256u + t];
                    r_loc[t]      = r0;
                    r_loc[16 + t] = r1;
#ifdef HC2MT_V3_RED12
                    if (grp == 2u) {
#else
                    if (grp == 1u) {
#endif
                        rq_loc[t]      = ((r0 & 0x7F80u) > 0x0100u) ? (r0 - 0x0100u) : 0u;
                        rq_loc[16 + t] = ((r1 & 0x7F80u) > 0x0100u) ? (r1 - 0x0100u) : 0u;
                    }
                }
                broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(crrow.get_write_ptr()), r_loc);
                asm volatile("fence" ::: "memory");
                crrow.push_back(1);
                cr.pop_front(1);

#ifdef HC2MT_V3_RED12
                if (grp == 2u) {
#else
                if (grp == 1u) {
#endif
#ifdef HC2MT_V3
                    const uint32_t rq_slot = (mt & 1u) * 512u;
                    const uint32_t zdst_mt = zdst + (mt & 1u) * 11u * BF_PAGE;
#else
                    const uint32_t rq_slot = 0u;
                    const uint32_t zdst_mt = zdst;
#endif
                    if (rid > 0u) {
                        volatile tt_l1_ptr uint16_t* dst16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p1 + rq_slot);
                        for (uint32_t t = 0; t < 32; t++) dst16[t] = rq_loc[t];
                        asm volatile("fence" ::: "memory");
                        noc_async_write(p1 + rq_slot, get_noc_addr(sr0_x, sr0_y, p1 + rq_slot + rid * 64u), 64);
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(rqa_sem_id)), 1);
#ifndef HC2MT_V2
                        noc_async_atomic_barrier();
#endif
                    } else {
                        noc_semaphore_wait_min(cur_rqa, target3);
                        invalidate_l1_cache();
                        volatile tt_l1_ptr uint16_t* rq_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p0 + 256u);
                        const volatile tt_l1_ptr uint16_t* rq_in = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(p1 + rq_slot);
                        for (uint32_t t = 0; t < 32; t++) rq_out[t] = rq_loc[t];
                        for (uint32_t i = 32; i < 128; i++) rq_out[i] = rq_in[i];
                        asm volatile("fence" ::: "memory");
                        const uint32_t rq_dst = zdst_mt + 4u * BF_PAGE + 256u;
                        noc_async_write_multicast(p0 + 256u, get_noc_multicast_addr(sx0, sy0, sx1, sy1, rq_dst), 256, wa_n);
                        noc_async_write_multicast(p0 + 256u, get_noc_multicast_addr(bx0, by0, bx1, by1, rq_dst), 256, wb_n);
                        noc_async_write_barrier();
                        const uint32_t one_addr = get_semaphore(R_SEM_SCR);
                        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = m1;
                        asm volatile("fence" ::: "memory");
                        noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(W_SEM_RQ)), wa_n);
                        noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(W_SEM_RQ)), wb_n);
                        noc_async_write_barrier();
                    }
                }
            }

            // 3. Pipelined p1 arrival
            cst.reserve_back(80);
            noc_semaphore_wait_min(cur_p1, target20);
            cst.push_back(80);

#ifdef HC2MT_V3_RED12
            if (grp == 2u) {
                cst4.reserve_back(20);
                noc_semaphore_wait_min(cur_b2, target20);
                cst4.push_back(20);
                cst4.reserve_back(20);
                cst4.push_back(20);
            }
#else
            if (grp == 0u) {
                cst4.reserve_back(40);
                noc_semaphore_wait_min(cur_b2, target20);
                cst4.push_back(40);
            } else {
                cst4.reserve_back(20);
                noc_semaphore_wait_min(cur_b2, target20);
                cst4.push_back(20);
                // Keep cb_st_4 (40) aligned to 0 for next mt!
                cst4.reserve_back(20);
                cst4.push_back(20);
            }
#endif

            // 4. Group leaders (rid == 0): dual-NOC multicast zl to workers (ROLE 0 handles rect A)
            if (rid == 0u) {
                CircularBuffer czlo(cb_zl_out);
#ifdef HC2MT_V3
                const uint32_t zdst_mt = zdst + (mt & 1u) * 11u * BF_PAGE;
#else
                const uint32_t zdst_mt = zdst;
#endif
#ifdef HC2MT_V3_RED12
                if (grp < 2u) {
                    czlo.wait_front(4);
                    const uint32_t s4 = czlo.get_read_ptr();
                    fl[0] = s4;
                    asm volatile("fence" ::: "memory");
                    const uint32_t zoff = (grp == 0u) ? (5u * BF_PAGE) : 0u;
                    noc_async_write_multicast(s4, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst_mt + zoff), 4u * BF_PAGE, wa_n);
                    noc_async_write_barrier();

                    uint32_t done1 = 1u;
                    do { invalidate_l1_cache(); done1 = fl[0]; } while (done1 != 0u);
                    czlo.pop_front(4);

                    const uint32_t one_addr = get_semaphore(R_SEM_SCR);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = m1;
                    asm volatile("fence" ::: "memory");
                    const uint32_t wsem = (grp == 0u) ? W_SEM_ZLA : W_SEM_ZLB;
                    noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(wsem)), wa_n);
                    noc_async_write_barrier();
                } else {
                    czlo.wait_front(2);
                    const uint32_t s45 = czlo.get_read_ptr();
                    fl[0] = s45;
                    asm volatile("fence" ::: "memory");
                    noc_async_write_multicast(s45, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst_mt + 9u * BF_PAGE), 2u * BF_PAGE, wa_n);

                    if constexpr (COMBINE > 0) {
                        czlo.wait_front(3);
                        invalidate_l1_cache();
                        const volatile tt_l1_ptr uint16_t* v_tile = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(s45 + 2u * BF_PAGE);
                        volatile tt_l1_ptr uint16_t* d16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p0);
                        for (uint32_t r = 0; r < 16; r++) {
                            for (uint32_t s = 0; s < 4; s++) {
                                d16[r * 4u + s]         = v_tile[r * 16u + s];
                                d16[(16u + r) * 4u + s] = v_tile[512u + r * 16u + s];
                            }
                        }
                        asm volatile("fence" ::: "memory");
                        fl[1] = p0;
                        asm volatile("fence" ::: "memory");
                        noc_async_write_multicast(p0, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst_mt + 4u * BF_PAGE), 256, wa_n);
                    } else {
                        fl[1] = 1u;
                        asm volatile("fence" ::: "memory");
                    }
                    noc_async_write_barrier();

                    if constexpr (COMBINE == 2) {
                        const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
                        for (uint32_t b = 0; b < 8; b++) {
                            noc_async_write(p0, ib.get_noc_addr(mt * 8u + b), 256);
                        }
                        noc_async_writes_flushed();
                    }

                    uint32_t done1 = 1u;
                    do { invalidate_l1_cache(); done1 = fl[1]; } while (done1 != 0u);
                    czlo.wait_front(4);
                    czlo.pop_front(4);

                    const uint32_t one_addr = get_semaphore(R_SEM_SCR);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = m1;
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(W_SEM_ZLC)), wa_n);
                    noc_async_write_barrier();
                }
#else
                if (grp == 0u) {
                    czlo.wait_front(4);
                    const uint32_t s03 = czlo.get_read_ptr();
                    fl[0] = s03;
                    asm volatile("fence" ::: "memory");
                    noc_async_write_multicast(s03, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst_mt + 5u * BF_PAGE), 4u * BF_PAGE, wa_n);
                    czlo.pop_front(4);

                    czlo.wait_front(2);
                    const uint32_t s45 = czlo.get_read_ptr();
                    fl[1] = s45;
                    asm volatile("fence" ::: "memory");
                    noc_async_write_multicast(s45, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst_mt + 9u * BF_PAGE), 2u * BF_PAGE, wa_n);
                    noc_async_write_barrier();

                    // Wait for ROLE 1 to finish rect B multicast and clear fl[0..1] BEFORE waking rect A workers!
                    uint32_t done1 = 1u;
                    do { invalidate_l1_cache(); done1 = fl[1]; } while (done1 != 0u);
                    czlo.pop_front(2);

                    const uint32_t one_addr = get_semaphore(R_SEM_SCR);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = m1;
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(W_SEM_ZLA)), wa_n);
                    noc_async_write_barrier();
                } else {
                    czlo.wait_front(4);
                    const uint32_t s69 = czlo.get_read_ptr();
                    fl[0] = s69;
                    asm volatile("fence" ::: "memory");
                    noc_async_write_multicast(s69, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst_mt), 4u * BF_PAGE, wa_n);
                    czlo.pop_front(4);

                    if constexpr (COMBINE > 0) {
                        czlo.wait_front(1);
                        invalidate_l1_cache();
                        const volatile tt_l1_ptr uint16_t* v_tile = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(czlo.get_read_ptr());
                        volatile tt_l1_ptr uint16_t* d16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p0);
                        for (uint32_t r = 0; r < 16; r++) {
                            for (uint32_t s = 0; s < 4; s++) {
                                d16[r * 4u + s]         = v_tile[r * 16u + s];
                                d16[(16u + r) * 4u + s] = v_tile[512u + r * 16u + s];
                            }
                        }
                        asm volatile("fence" ::: "memory");
                        fl[1] = p0;
                        asm volatile("fence" ::: "memory");
                        noc_async_write_multicast(p0, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst_mt + 4u * BF_PAGE), 256, wa_n);
                        czlo.pop_front(1);
                        // Align cb_zl_out (6) ptrs: 4 + 1 + 1 = 6
                        czlo.wait_front(1); czlo.pop_front(1);
                    } else {
                        fl[1] = 1u;
                        asm volatile("fence" ::: "memory");
                        // Align cb_zl_out (6) ptrs: 4 + 2 = 6
                        czlo.wait_front(2); czlo.pop_front(2);
                    }
                    noc_async_write_barrier();

                    if constexpr (COMBINE == 2) {
                        const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
                        for (uint32_t b = 0; b < 8; b++) {
                            noc_async_write(p0, ib.get_noc_addr(mt * 8u + b), 256);
                        }
                        noc_async_writes_flushed();
                    }

                    // Wait for ROLE 1 to finish rect B multicast and clear fl[0..1] BEFORE waking rect A workers!
                    uint32_t done1 = 1u;
                    do { invalidate_l1_cache(); done1 = fl[1]; } while (done1 != 0u);

                    const uint32_t one_addr = get_semaphore(R_SEM_SCR);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = m1;
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(W_SEM_ZLB)), wa_n);
                    noc_async_write_barrier();
                }
#endif
            }
        }
        if constexpr (COMBINE == 2) {
#ifdef HC2MT_V3_RED12
            if (rid == 0u && grp == 2u) {
#else
            if (rid == 0u && grp == 1u) {
#endif
                noc_async_write_barrier();
            }
        }
#ifdef HC2MT_V2
#ifdef HC2MT_V3_RED12
        if (rid > 0u && grp == 2u) {
#else
        if (rid > 0u && grp == 1u) {
#endif
            noc_async_atomic_barrier();
        }
#endif
    } else {
        if (rid > 0u) {
            const uint32_t sr0_x = get_arg_val<uint32_t>(2);
            const uint32_t sr0_y = get_arg_val<uint32_t>(3);
            CircularBuffer cq(cb_q), cq123(cb_q123);
            const uint32_t qbase = cq123.get_write_ptr();
#ifdef HC2MT_V3_RED12
            const uint32_t qoff0 = (grp < 2u) ? ((rid - 1u) * 4u * BF_PAGE) : ((rid - 1u) * 2u * BF_PAGE);
            const uint32_t qoff1 = (6u + (rid - 1u)) * BF_PAGE;
            for (uint32_t mt = 0; mt < MT; mt++) {
                const uint32_t odd       = mt & 1u;
                const uint32_t qslot     = odd * 12u * BF_PAGE;
                const uint32_t sem_q_id  = odd ? R_SEM_Q_O  : R_SEM_Q;
                const uint32_t sem_q2_id = odd ? R_SEM_Q2_O : R_SEM_Q2;
                if (grp < 2u) {
                    cq.wait_front(4);
                    noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qbase + qslot + qoff0), 4u * BF_PAGE);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(sem_q_id)), 1);
                    cq.pop_front(4);
                } else {
                    cq.wait_front(2);
                    noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qbase + qslot + qoff0), 2u * BF_PAGE);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(sem_q_id)), 1);
                    cq.pop_front(2);

                    cq.wait_front(1);
                    noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qbase + qslot + qoff1), BF_PAGE);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(sem_q2_id)), 1);
                    cq.pop_front(1);

                    // Align cb_q (4) ptrs: 2 + 1 + 1 = 4
                    cq.wait_front(1); cq.pop_front(1);
                }
            }
            noc_async_atomic_barrier();
#else
            const uint32_t qoff0 = (rid - 1u) * 4u * BF_PAGE;
            const uint32_t nb1 = (grp == 0u) ? 2u : 1u;
            const uint32_t qoff1 = (12u + (rid - 1u) * nb1) * BF_PAGE;
            for (uint32_t mt = 0; mt < MT; mt++) {
#ifdef HC2MT_V3
                const uint32_t odd       = mt & 1u;
                const uint32_t qslot     = odd * 18u * BF_PAGE;
                const uint32_t sem_q_id  = odd ? R_SEM_Q_O  : R_SEM_Q;
                const uint32_t sem_q2_id = odd ? R_SEM_Q2_O : R_SEM_Q2;
#else
                const uint32_t qslot     = 0u;
                const uint32_t sem_q_id  = R_SEM_Q;
                const uint32_t sem_q2_id = R_SEM_Q2;
#endif
                const uint32_t qdst0 = qbase + qslot + qoff0;
                const uint32_t qdst1 = qbase + qslot + qoff1;
                cq.wait_front(4);
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst0), 4u * BF_PAGE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(sem_q_id)), 1);
#ifndef HC2MT_V2
                noc_async_atomic_barrier();
#endif
                cq.pop_front(4);

                cq.wait_front(nb1);
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst1), nb1 * BF_PAGE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(sem_q2_id)), 1);
#ifndef HC2MT_V2
                noc_async_atomic_barrier();
#endif
                cq.pop_front(nb1);
                if (grp == 1u) {
                    // Align cb_q (6) ptrs: 4 + 1 + 1 = 6
                    cq.wait_front(1); cq.pop_front(1);
                }
            }
#ifdef HC2MT_V2
            noc_async_atomic_barrier();
#endif
#endif
        } else {
            const uint32_t wb_x0 = get_arg_val<uint32_t>(4), wb_y0 = get_arg_val<uint32_t>(5);
            const uint32_t wb_x1 = get_arg_val<uint32_t>(6), wb_y1 = get_arg_val<uint32_t>(7);
            const uint32_t wb_n = (wb_x1 - wb_x0 + 1u) * (wb_y1 - wb_y0 + 1u);
            CircularBuffer cq123(cb_q123), crbo(cb_rb_out);
            const uint32_t bx0 = (noc_index == 0) ? wb_x0 : wb_x1;
            const uint32_t by0 = (noc_index == 0) ? wb_y0 : wb_y1;
            const uint32_t bx1 = (noc_index == 0) ? wb_x1 : wb_x0;
            const uint32_t by1 = (noc_index == 0) ? wb_y1 : wb_y0;
#ifdef HC2MT_V3_SPLIT_CB
            volatile tt_l1_ptr uint32_t* sem_zl_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_ZL_ADDR));
            uint32_t zdst = 0u;
#else
            CircularBuffer czl_pad(cb_zl);
            const uint32_t zdst = czl_pad.get_write_ptr();
#endif
            const uint32_t p1 = crbo.get_write_ptr() + BF_PAGE;
#ifdef HC2MT_V3
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 1024u);
            const uint32_t one_addr = p1 + 1056u;
#else
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 256u);
            const uint32_t one_addr = p1 + 288u;
#endif
            volatile tt_l1_ptr uint32_t* sem_q  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_Q));
            volatile tt_l1_ptr uint32_t* sem_q2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_Q2));
#ifdef HC2MT_V3
            volatile tt_l1_ptr uint32_t* sem_q_o  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_Q_O));
            volatile tt_l1_ptr uint32_t* sem_q2_o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_Q2_O));
#endif

            for (uint32_t mt = 0; mt < MT; mt++) {
#ifdef HC2MT_V3_SPLIT_CB
                if (mt == 0u) {
                    noc_semaphore_wait_min(sem_zl_addr, 1u);
                    invalidate_l1_cache();
                    zdst = *sem_zl_addr;
                }
#endif
#ifdef HC2MT_V3
                const uint32_t odd     = mt & 1u;
                const uint32_t target3 = ((mt >> 1) + 1u) * 3u;
                const uint32_t zdst_mt = zdst + odd * 11u * BF_PAGE;
                volatile tt_l1_ptr uint32_t* cur_q  = odd ? sem_q_o  : sem_q;
                volatile tt_l1_ptr uint32_t* cur_q2 = odd ? sem_q2_o : sem_q2;
#else
                const uint32_t target3 = (mt + 1u) * 3u;
                const uint32_t zdst_mt = zdst;
                volatile tt_l1_ptr uint32_t* cur_q  = sem_q;
                volatile tt_l1_ptr uint32_t* cur_q2 = sem_q2;
#endif
                const uint32_t m1      = mt + 1u;

#ifdef HC2MT_V3_RED12
                if (grp < 2u) {
                    cq123.reserve_back(12);
                    noc_semaphore_wait_min(cur_q, target3);
                    cq123.push_back(12);

                    uint32_t s4 = 0u;
                    do { invalidate_l1_cache(); s4 = fl[0]; } while (s4 == 0u);
                    const uint32_t zoff = (grp == 0u) ? (5u * BF_PAGE) : 0u;
                    noc_async_write_multicast(s4, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst_mt + zoff), 4u * BF_PAGE, wb_n);
                    noc_async_write_barrier();

                    fl[0] = 0u;
                    asm volatile("fence" ::: "memory");

                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = m1;
                    asm volatile("fence" ::: "memory");
                    const uint32_t wsem = (grp == 0u) ? W_SEM_ZLA : W_SEM_ZLB;
                    noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(wsem)), wb_n);
                    noc_async_write_barrier();
                } else {
                    cq123.reserve_back(12);
                    noc_semaphore_wait_min(cur_q, target3);
                    cq123.push_back(6);

                    uint32_t s45 = 0u;
                    do { invalidate_l1_cache(); s45 = fl[0]; } while (s45 == 0u);
                    noc_async_write_multicast(s45, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst_mt + 9u * BF_PAGE), 2u * BF_PAGE, wb_n);

                    noc_semaphore_wait_min(cur_q2, target3);
                    cq123.push_back(6);  // 3 valid + 3 pad to align cb_q123 (12) to 0!

                    uint32_t p0_v = 0u;
                    do { invalidate_l1_cache(); p0_v = fl[1]; } while (p0_v == 0u);
                    if constexpr (COMBINE > 0) {
                        noc_async_write_multicast(p0_v, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst_mt + 4u * BF_PAGE), 256, wb_n);
                    }
                    noc_async_write_barrier();

                    fl[0] = 0u; fl[1] = 0u;
                    asm volatile("fence" ::: "memory");

                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = m1;
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(W_SEM_ZLC)), wb_n);
                    noc_async_write_barrier();
                }
#else
                if (grp == 0u) {
                    cq123.reserve_back(18);
                    noc_semaphore_wait_min(cur_q, target3);
                    cq123.push_back(12);

                    uint32_t s03 = 0u;
                    do { invalidate_l1_cache(); s03 = fl[0]; } while (s03 == 0u);
                    noc_async_write_multicast(s03, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst_mt + 5u * BF_PAGE), 4u * BF_PAGE, wb_n);

                    noc_semaphore_wait_min(cur_q2, target3);
                    cq123.push_back(6);

                    uint32_t s45 = 0u;
                    do { invalidate_l1_cache(); s45 = fl[1]; } while (s45 == 0u);
                    noc_async_write_multicast(s45, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst_mt + 9u * BF_PAGE), 2u * BF_PAGE, wb_n);
                    noc_async_write_barrier();

                    fl[0] = 0u; fl[1] = 0u;
                    asm volatile("fence" ::: "memory");

                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = m1;
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(W_SEM_ZLA)), wb_n);
                    noc_async_write_barrier();
                } else {
                    cq123.reserve_back(18);
                    noc_semaphore_wait_min(cur_q, target3);
                    cq123.push_back(12);

                    uint32_t s69 = 0u;
                    do { invalidate_l1_cache(); s69 = fl[0]; } while (s69 == 0u);
                    noc_async_write_multicast(s69, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst_mt), 4u * BF_PAGE, wb_n);

                    noc_semaphore_wait_min(cur_q2, target3);
                    cq123.push_back(6);  // 3 valid + 3 pad to align cb_q123 (18) to 0!

                    uint32_t p0_v = 0u;
                    do { invalidate_l1_cache(); p0_v = fl[1]; } while (p0_v == 0u);
                    if constexpr (COMBINE > 0) {
                        noc_async_write_multicast(p0_v, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst_mt + 4u * BF_PAGE), 256, wb_n);
                    }
                    noc_async_write_barrier();

                    fl[0] = 0u; fl[1] = 0u;
                    asm volatile("fence" ::: "memory");

                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = m1;
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(W_SEM_ZLB)), wb_n);
                    noc_async_write_barrier();
                }
#endif
            }
        }
    }
#else
    if constexpr (ROLE == 0) {
        const uint32_t wa_x0 = get_arg_val<uint32_t>(1), wa_y0 = get_arg_val<uint32_t>(2);
        const uint32_t wa_x1 = get_arg_val<uint32_t>(3), wa_y1 = get_arg_val<uint32_t>(4);
        const uint32_t wb_x0 = get_arg_val<uint32_t>(5), wb_y0 = get_arg_val<uint32_t>(6);
        const uint32_t wb_x1 = get_arg_val<uint32_t>(7), wb_y1 = get_arg_val<uint32_t>(8);
        const uint32_t sr0_x = get_arg_val<uint32_t>(9), sr0_y = get_arg_val<uint32_t>(10);
        const uint32_t ib_addr = get_arg_val<uint32_t>(11);

        const uint32_t wa_n = (wa_x1 - wa_x0 + 1) * (wa_y1 - wa_y0 + 1);

        CircularBuffer c1(cb_ones), crrow(cb_rrow), cst(cb_st), cr(cb_r), crbo(cb_rb_out);
        CircularBuffer czl_pad(cb_zl);
        c1.reserve_back(1);
        crbo.reserve_back(2);

        const uint32_t p0 = crbo.get_write_ptr();
        const uint32_t p1 = p0 + BF_PAGE;
        volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 256u);
        if (rid == 0) {
            fl[0] = 0; fl[1] = 0; fl[2] = 0; fl[3] = 0;
        }

        // Zero unused rows 20..31 of cb_st[220] ONCE
        {
            const uint32_t ss_tile = cst.get_write_ptr() + 220u * BF_PAGE;
            volatile tt_l1_ptr uint32_t* z2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ss_tile + 1024u + 4u * 32u);
            volatile tt_l1_ptr uint32_t* z3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ss_tile + 1536u + 4u * 32u);
            for (uint32_t i = 0; i < 96u; i++) {
                z2[i] = 0;
                z3[i] = 0;
            }
        }

        // Build cb_ones ONCE (stays resident across all MT tiles!)
        uint32_t* o32 = reinterpret_cast<uint32_t*>(c1.get_write_ptr());
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; i++) o32[i] = 0x3F803F80u;
        o32[128] = 0x3F803F80u;
        o32[129] = 0x3F803F80u;
        for (uint32_t i = 2; i < 8; i++) o32[128 + i] = 0;
        asm volatile("fence" ::: "memory");
        c1.push_back(1);

        const uint32_t sx0 = (noc_index == 0) ? wa_x0 : wa_x1;
        const uint32_t sy0 = (noc_index == 0) ? wa_y0 : wa_y1;
        const uint32_t sx1 = (noc_index == 0) ? wa_x1 : wa_x0;
        const uint32_t sy1 = (noc_index == 0) ? wa_y1 : wa_y0;
        const uint32_t zdst = czl_pad.get_write_ptr();
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));

        for (uint32_t mt = 0; mt < MT; mt++) {
            cst.reserve_back(221);
            crrow.reserve_back(1);
            noc_semaphore_wait_min(sem0, (mt + 1u) * 20u);
            cst.push_back(221);

            uint16_t rq_loc[32];
            {
                cr.wait_front(1);
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* r16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cr.get_read_ptr());
                uint16_t r_loc[32];
                for (uint32_t t = 0; t < 16; t++) {
                    const uint16_t r0 = r16[t];
                    const uint16_t r1 = r16[256u + t];
                    r_loc[t]      = r0;
                    r_loc[16 + t] = r1;
                    rq_loc[t]      = ((r0 & 0x7F80u) > 0x0100u) ? (r0 - 0x0100u) : 0;
                    rq_loc[16 + t] = ((r1 & 0x7F80u) > 0x0100u) ? (r1 - 0x0100u) : 0;
                }
                broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(crrow.get_write_ptr()), r_loc);
                asm volatile("fence" ::: "memory");
                if (rid > 0) {
                    volatile tt_l1_ptr uint16_t* dst16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p1);
                    for (uint32_t t = 0; t < 32; t++) dst16[t] = rq_loc[t];
                    asm volatile("fence" ::: "memory");
                    noc_async_write(p1, get_noc_addr(sr0_x, sr0_y, p1 + rid * 64u), 64);
                    noc_async_write_barrier();
                }
                crrow.push_back(1);
                cr.pop_front(1);
            }

            if (rid == 0) {
                CircularBuffer czlo(cb_zl_out);

                czlo.wait_front(4);
                const uint32_t s0 = czlo.get_read_ptr();
                fl[0] = s0;
                asm volatile("fence" ::: "memory");
                noc_async_write_multicast(s0, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst), 4u * BF_PAGE, wa_n);
                czlo.pop_front(4);

                czlo.wait_front(4);
                const uint32_t s1 = czlo.get_read_ptr();
                fl[1] = s1;
                asm volatile("fence" ::: "memory");
                noc_async_write_multicast(s1, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst + 4u * BF_PAGE), 4u * BF_PAGE, wa_n);
                czlo.pop_front(4);

                czlo.wait_front(2);
                const uint32_t s2 = czlo.get_read_ptr();
                fl[2] = s2;
                asm volatile("fence" ::: "memory");
                noc_async_write_multicast(s2, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst + 8u * BF_PAGE), 2u * BF_PAGE, wa_n);
                czlo.pop_front(2);

                volatile tt_l1_ptr uint16_t* d16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p0);
                if constexpr (COMBINE > 0) {
                    czlo.wait_front(1);
                    invalidate_l1_cache();
                    const volatile tt_l1_ptr uint16_t* v_tile = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(czlo.get_read_ptr());
                    for (uint32_t r = 0; r < 16; r++) {
                        for (uint32_t s = 0; s < 4; s++) {
                            d16[r * 4u + s]        = v_tile[r * 16u + s];
                            d16[(16u + r) * 4u + s] = v_tile[512u + r * 16u + s];
                        }
                    }
                    czlo.pop_front(1);
                } else {
                    czlo.wait_front(1);
                    czlo.pop_front(1);
                }
                invalidate_l1_cache();
                volatile tt_l1_ptr uint16_t* rq_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p0 + 256u);
                const volatile tt_l1_ptr uint16_t* rq_in = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(p1);
                for (uint32_t t = 0; t < 32; t++) rq_out[t] = rq_loc[t];
                for (uint32_t i = 32; i < 128; i++) rq_out[i] = rq_in[i];
                asm volatile("fence" ::: "memory");
                fl[3] = p0;
                asm volatile("fence" ::: "memory");

                noc_async_write_multicast(p0, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst + 10u * BF_PAGE), 512, wa_n);
                noc_async_write_barrier();

                if constexpr (COMBINE == 2) {
                    const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
                    for (uint32_t b = 0; b < 8; b++) {
                        noc_async_write(p0, ib.get_noc_addr(mt * 8u + b), 256);
                    }
                    noc_async_write_barrier();
                }

                // Wait for ROLE 1 to finish rect B multicast and clear fl[0..3]=0 BEFORE waking rect A workers!
                // Prevents SR[1] (whose workers are in rect A) from racing mt+1 into SR[0].cb_q123/p1!
                uint32_t done3 = 1;
                do { invalidate_l1_cache(); done3 = fl[3]; } while (done3 != 0u);

                const uint32_t sem1_addr = get_semaphore(1);
                const uint32_t one_addr = get_semaphore(2);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = mt + 1u;
                asm volatile("fence" ::: "memory");
                noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, sem1_addr), wa_n);
                noc_async_write_barrier();
            }
        }
    } else {
        if (rid > 0) {
            const uint32_t sr0_x = get_arg_val<uint32_t>(1);
            const uint32_t sr0_y = get_arg_val<uint32_t>(2);
            CircularBuffer cq(cb_q), cq123(cb_q123);
            const uint32_t qdst = cq123.get_write_ptr() + (rid - 1u) * 11u * BF_PAGE;
            for (uint32_t mt = 0; mt < MT; mt++) {
                cq.wait_front(4);
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst), 4u * BF_PAGE);
                cq.pop_front(4);

                cq.wait_front(4);
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst + 4u * BF_PAGE), 4u * BF_PAGE);
                cq.pop_front(4);

                cq.wait_front(2);
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst + 8u * BF_PAGE), 2u * BF_PAGE);
                cq.pop_front(2);

                if constexpr (COMBINE > 0) {
                    cq.wait_front(1);
                    noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst + 10u * BF_PAGE), BF_PAGE);
                    cq.pop_front(1);
                } else {
                    cq.wait_front(1);
                    cq.pop_front(1);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(1)), 1);
                noc_async_atomic_barrier();
            }
        } else {
            const uint32_t wb_x0 = get_arg_val<uint32_t>(3), wb_y0 = get_arg_val<uint32_t>(4);
            const uint32_t wb_x1 = get_arg_val<uint32_t>(5), wb_y1 = get_arg_val<uint32_t>(6);
            const uint32_t wb_n = (wb_x1 - wb_x0 + 1) * (wb_y1 - wb_y0 + 1);
            CircularBuffer cq123(cb_q123), crbo(cb_rb_out), czl_pad(cb_zl);
            const uint32_t bx0 = (noc_index == 0) ? wb_x0 : wb_x1;
            const uint32_t by0 = (noc_index == 0) ? wb_y0 : wb_y1;
            const uint32_t bx1 = (noc_index == 0) ? wb_x1 : wb_x0;
            const uint32_t by1 = (noc_index == 0) ? wb_y1 : wb_y0;
            const uint32_t zdst = czl_pad.get_write_ptr();
            const uint32_t p1 = crbo.get_write_ptr() + BF_PAGE;
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 256u);
            volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));

            for (uint32_t mt = 0; mt < MT; mt++) {
                cq123.reserve_back(33);
                noc_semaphore_wait_min(sem1, (mt + 1u) * 3u);
                cq123.push_back(33);

                uint32_t s0 = 0;
                do { invalidate_l1_cache(); s0 = fl[0]; } while (s0 == 0);
                noc_async_write_multicast(s0, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst), 4u * BF_PAGE, wb_n);

                uint32_t s1 = 0;
                do { invalidate_l1_cache(); s1 = fl[1]; } while (s1 == 0);
                noc_async_write_multicast(s1, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst + 4u * BF_PAGE), 4u * BF_PAGE, wb_n);

                uint32_t s2 = 0;
                do { invalidate_l1_cache(); s2 = fl[2]; } while (s2 == 0);
                noc_async_write_multicast(s2, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst + 8u * BF_PAGE), 2u * BF_PAGE, wb_n);

                uint32_t p0 = 0;
                do { invalidate_l1_cache(); p0 = fl[3]; } while (p0 == 0);
                noc_async_write_multicast(p0, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst + 10u * BF_PAGE), 512, wb_n);
                noc_async_write_barrier();

                // Reset fl[0..3] BEFORE signaling rect B workers!
                fl[0] = 0; fl[1] = 0; fl[2] = 0; fl[3] = 0;
                asm volatile("fence" ::: "memory");

                const uint32_t sem1_addr = get_semaphore(1);
                const uint32_t one_addr = p1 + 288u;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = mt + 1u;
                asm volatile("fence" ::: "memory");
                noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, sem1_addr), wb_n);
                noc_async_write_barrier();
            }
        }
    }
#endif
}
