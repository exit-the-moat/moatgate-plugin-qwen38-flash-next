// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hc2mt_h2560_worker_dm.cpp: Multi-Tile (MT = 1..8 -> M = 32..256) H=2560 HC worker DM!
// Loads w1 (44 bfp8 tiles), w2 (40 bfp8 tiles), nw (4 bf16 tiles), ones (1 tile) ONCE into L1,
// then loops mt = 0..MT-1 processing each 32-row tile with ZERO weight reloads from DRAM!
//
// Opt-in -DHC2MT_FAST=1: 8-core split pipelined reducers (SR_A/SR_B), early ss+rq+hmr,
// SR_B-first pipelined mm2 (zl[6..9] -> cb_zl[0..3], v/rq -> cb_zl[4], zl[0..5] -> cb_zl[5..10]),
// EDM_ISO3 (NOC_1 quiet during mt=0 AG4, W1b overlapped with inj+sq+ss+hm), NCRISC COMBINE==1,
// and async flushed DRAM writes across mt!
// Opt-in -DHC2_MIX_BF8=1: writes mixed directly in bfloat8_b (1088 B/tile).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_n = 1, cb_ones = 2, cb_w1a = 3, cb_w1b = 4;
constexpr uint32_t cb_p1 = 7, cb_st = 8, cb_rb_out = 15;
constexpr uint32_t cb_zl = 16, cb_rb = 17, cb_w2a = 18, cb_w2b = 19;
constexpr uint32_t cb_p2 = 22, cb_rp = 23, cb_mix = 24, cb_inj = 25;
constexpr uint32_t cb_o = 26, cb_injs = 27, cb_hw = 29;
#ifdef HC2MT_FAST
constexpr uint32_t cb_st_ss = 30, cb_st_4 = 31;
#ifdef HC2MT_V2
constexpr uint32_t cb_p1a = 32;
#endif
#ifdef HC2MT_V3
constexpr uint32_t cb_hm_odd = 33, cb_osum = 34;
#ifdef HC2MT_V3_AG4_BF8
constexpr uint32_t cb_oloc = 35;
#endif
#ifdef HC2MT_TAP_OUT
constexpr uint32_t cb_tap_rp = 36, cb_tap_out = 37;
constexpr uint32_t W_SEM_TAP_E = 8, W_SEM_TAP_O = 9;
#endif
#ifdef HC2MT_V3_EDM_DB
constexpr uint32_t W_SEM_AG_R = 4;
#endif
#ifdef HC2MT_V3_RED12
constexpr uint32_t W_SEM_ZLC = 13;
#endif
constexpr uint32_t W_SEM_OSUM = 6, W_SEM_RP_O = 7;
constexpr uint32_t R_SEM_P1_A_O = 7, R_SEM_P1_B1_O = 7, R_SEM_SS_O = 9, R_SEM_P1_B2_O = 10;
#ifdef HC2MT_V3_SPLIT_CB
constexpr uint32_t W_SEM_SS_ADDR = 10, W_SEM_ST_ADDR = 11, W_SEM_ST4_ADDR = 12;
constexpr uint32_t R_SEM_ZL_ADDR = 13;
#endif
#endif
constexpr uint32_t W_SEM_RQ = 0, W_SEM_ZLA = 1, W_SEM_RP = 2, W_SEM_AG = 3, W_SEM_ZLB = 5;
constexpr uint32_t R_SEM_P1_A = 0, R_SEM_P1_B1 = 0, R_SEM_SS = 3, R_SEM_P1_B2 = 4;
#endif

constexpr uint32_t BF_PAGE = 2048;
constexpr uint32_t B8_PAGE = 1088;
#ifdef HC2_MIX_BF8
constexpr uint32_t MX_PAGE = B8_PAGE;
#else
constexpr uint32_t MX_PAGE = BF_PAGE;
#endif
#ifdef HC2MT_V3_AG4_BF8
constexpr uint32_t O_PAGE = B8_PAGE;
#else
constexpr uint32_t O_PAGE = BF_PAGE;
#endif
constexpr uint32_t IV_BYTES = 256;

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
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0);
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(1);
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(2);
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(3);
    constexpr uint32_t MT       = get_compile_time_arg_val(4);

    constexpr auto h_a    = TensorAccessorArgs<5>();
    constexpr auto nw_a   = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto w1_a   = TensorAccessorArgs<nw_a.next_compile_time_args_offset()>();
    constexpr auto w2_a   = TensorAccessorArgs<w1_a.next_compile_time_args_offset()>();
    constexpr auto mx_a   = TensorAccessorArgs<w2_a.next_compile_time_args_offset()>();
    constexpr auto ib_a   = TensorAccessorArgs<mx_a.next_compile_time_args_offset()>();
    constexpr auto o_a    = TensorAccessorArgs<ib_a.next_compile_time_args_offset()>();
    constexpr auto iv_a   = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto hout_a = TensorAccessorArgs<iv_a.next_compile_time_args_offset()>();
#if defined(HC2MT_AG4_V4) || defined(HC2MT_V3_NOLOC)
    constexpr auto ag4_in_a = TensorAccessorArgs<hout_a.next_compile_time_args_offset()>();
#ifdef HC2MT_TAP_OUT
    constexpr auto tap_a = TensorAccessorArgs<ag4_in_a.next_compile_time_args_offset()>();
#endif
#else
#ifdef HC2MT_TAP_OUT
    constexpr auto tap_a = TensorAccessorArgs<hout_a.next_compile_time_args_offset()>();
#endif
#endif

    const uint32_t h_addr    = get_arg_val<uint32_t>(0);
    const uint32_t nw_addr   = get_arg_val<uint32_t>(1);
    const uint32_t w1_addr   = get_arg_val<uint32_t>(2);
    const uint32_t w2_addr   = get_arg_val<uint32_t>(3);
    const uint32_t mx_addr   = get_arg_val<uint32_t>(4);
    const uint32_t ib_addr   = get_arg_val<uint32_t>(5);
    const uint32_t o_addr    = get_arg_val<uint32_t>(6);
    const uint32_t iv_addr   = get_arg_val<uint32_t>(7);
    const uint32_t hout_addr = get_arg_val<uint32_t>(8);
    const uint32_t m         = get_arg_val<uint32_t>(9);
#ifdef HC2MT_FAST
    const uint32_t rax       = get_arg_val<uint32_t>(10);
    const uint32_t ray       = get_arg_val<uint32_t>(11);
    const uint32_t rbx       = get_arg_val<uint32_t>(12);
    const uint32_t rby       = get_arg_val<uint32_t>(13);
    const uint32_t cx        = get_arg_val<uint32_t>(14);
    const uint32_t cy        = get_arg_val<uint32_t>(15);
#else
    const uint32_t rx        = get_arg_val<uint32_t>(10);
    const uint32_t ry        = get_arg_val<uint32_t>(11);
    const uint32_t cx        = get_arg_val<uint32_t>(12);
    const uint32_t cy        = get_arg_val<uint32_t>(13);
#endif

#ifdef HC2MT_V3_RED12
    const uint32_t rcx = get_arg_val<uint32_t>(24);
    const uint32_t rcy = get_arg_val<uint32_t>(25);
    constexpr uint32_t RTA_AFTER_R12 = 26u;
#else
    constexpr uint32_t RTA_AFTER_R12 = 24u;
#endif
#ifdef HC2MT_V3_OSUM_MCAST
    constexpr uint32_t RTA_OSUM_BASE = RTA_AFTER_R12;
    constexpr uint32_t RTA_M0_BASE   = RTA_AFTER_R12 + 5u;
#else
    constexpr uint32_t RTA_M0_BASE   = RTA_AFTER_R12;
#endif
    const uint32_t s = (m < 20u) ? 0u : ((m < 40u) ? 1u : ((m < 60u) ? 2u : 3u));
    const uint32_t k_in_s = m - s * 20u;
    const uint32_t w1_p0 = 44u * m;
    const uint32_t w2_p0 = 40u * m;

#ifdef HC2MT_FAST
    if constexpr (ROLE == 0) {
        const auto hh = TensorAccessor(h_a, h_addr, BF_PAGE);
        const auto w1 = TensorAccessor(w1_a, w1_addr, B8_PAGE);
        const auto w2 = TensorAccessor(w2_a, w2_addr, B8_PAGE);
        CircularBuffer ca(cb_a), c1(cb_ones), cw1a(cb_w1a), cw2a(cb_w2a), crb(cb_rb), cz(cb_zl);
#ifdef HC2MT_V2
        CircularBuffer cp1a(cb_p1a);
#ifdef HC2MT_V3_SPLIT_CB
        uint32_t st_base  = 0u;
        uint32_t st4_base = 0u;
        volatile tt_l1_ptr uint32_t* sem_st  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_ST_ADDR));
        volatile tt_l1_ptr uint32_t* sem_st4 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_ST4_ADDR));
        if (m == 0u) {
            const uint32_t wscr = CircularBuffer(cb_rb_out).get_write_ptr();
            volatile tt_l1_ptr uint32_t* zsrc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wscr + 128u);
            *zsrc = cz.get_write_ptr();
            asm volatile("fence" ::: "memory");
            const uint32_t sra0_x = get_arg_val<uint32_t>(RTA_M0_BASE + 0u);
            const uint32_t sra0_y = get_arg_val<uint32_t>(RTA_M0_BASE + 1u);
            const uint32_t srb0_x = get_arg_val<uint32_t>(RTA_M0_BASE + 2u);
            const uint32_t srb0_y = get_arg_val<uint32_t>(RTA_M0_BASE + 3u);
            const uint32_t r_sem13 = get_semaphore(R_SEM_ZL_ADDR);
            noc_semaphore_set_remote(wscr + 128u, get_noc_addr(sra0_x, sra0_y, r_sem13));
            noc_semaphore_set_remote(wscr + 128u, get_noc_addr(srb0_x, srb0_y, r_sem13));
#ifdef HC2MT_V3_RED12
            const uint32_t src0_x = get_arg_val<uint32_t>(RTA_M0_BASE + 4u);
            const uint32_t src0_y = get_arg_val<uint32_t>(RTA_M0_BASE + 5u);
            noc_semaphore_set_remote(wscr + 128u, get_noc_addr(src0_x, src0_y, r_sem13));
#endif
        }
#else
        const uint32_t st_base  = CircularBuffer(cb_st).get_write_ptr();
        const uint32_t st4_base = CircularBuffer(cb_st_4).get_write_ptr();
#endif
#endif
        volatile tt_l1_ptr uint32_t* sem_rq  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_RQ));
        volatile tt_l1_ptr uint32_t* sem_zlb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_ZLB));
        volatile tt_l1_ptr uint32_t* sem_zla = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_ZLA));
#ifdef HC2MT_V3_RED12
        volatile tt_l1_ptr uint32_t* sem_zlc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_ZLC));
#endif

        // Build cb_ones ONCE (stays resident across all MT tiles!)
        c1.reserve_back(1);
        uint16_t* one16 = reinterpret_cast<uint16_t*>(c1.get_write_ptr());
        #pragma GCC unroll 8
        for (uint32_t r = 0; r < 16; r++) {
            one16[r * 16] = 0x3F80u;
            one16[512 + r * 16] = 0x3F80u;
        }
        asm volatile("fence" ::: "memory");
        c1.push_back(1);

#ifdef HC2MT_V3
        // V3.1: zero-stall mt=0->1 w2a deferral + rq(p) hidden inside Phase1(p+1) + hout(p+1) deferred after cz(6)!
        auto dm0_read_h_iv = [&](uint32_t mt) {
            const uint32_t h_p0 = (s * MT + mt) * 80u + 4u * k_in_s;
            ca.reserve_back(4);
            const uint32_t pa = ca.get_write_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                noc_async_read(hh.get_noc_addr(h_p0 + k), pa + k * BF_PAGE, BF_PAGE);
            }
            uint32_t pinjs = 0;
            if constexpr (FUSE_INJ >= 1) {
                const auto iv = TensorAccessor(iv_a, iv_addr, BF_PAGE);
                CircularBuffer cinjs(cb_injs);
                cinjs.reserve_back(1);
                pinjs = cinjs.get_write_ptr();
                noc_async_read(iv.get_noc_addr(mt * 8u + (m & 7u)), pinjs, IV_BYTES);
            }
            noc_async_read_barrier();
            if constexpr (FUSE_INJ >= 1) {
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* iv16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pinjs);
                uint16_t iv_loc[32];
                for (uint32_t t = 0; t < 32; t++) iv_loc[t] = iv16[t * 4u + s];
                broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(pinjs), iv_loc);
                asm volatile("fence" ::: "memory");
                CircularBuffer(cb_injs).push_back(1);
            }
            ca.push_back(4);
        };

        auto dm0_stage_a = [&](uint32_t mt) {
#ifdef HC2MT_V3_SPLIT_CB
            if (st_base == 0u) {
                noc_semaphore_wait_min(sem_st, 1u);
                noc_semaphore_wait_min(sem_st4, 1u);
                invalidate_l1_cache();
                st_base  = *sem_st;
                st4_base = *sem_st4;
            }
#endif
            const uint32_t st_slot  = st_base  + (mt & 1u) * 80u * BF_PAGE;
            const uint32_t st4_slot = st4_base + (mt & 1u) * 40u * BF_PAGE;
            const uint32_t sem_p1a  = (mt & 1u) ? R_SEM_P1_A_O : R_SEM_P1_A;
            const uint32_t sem_b2   = (mt & 1u) ? R_SEM_P1_B2_O : R_SEM_P1_B2;
            cp1a.wait_front(4);
            const uint32_t p_a0 = cp1a.get_read_ptr();
            for (uint32_t j = 0; j < 4; j++) {
                noc_async_write(p_a0 + j * BF_PAGE, get_noc_addr(rax, ray, st_slot + (j * 20u + k_in_s) * BF_PAGE), BF_PAGE);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rax, ray, get_semaphore(sem_p1a)), 1);
            cp1a.pop_front(4);

            cp1a.wait_front(2);
            const uint32_t p_a1 = cp1a.get_read_ptr();
#ifdef HC2MT_V3_RED12
            // RED12: A1 (nt=4..5) goes to G2[s] cb_st[0..39] with sem_p1a!
            for (uint32_t j = 0; j < 2; j++) {
                noc_async_write(p_a1 + j * BF_PAGE, get_noc_addr(rcx, rcy, st_slot + (j * 20u + k_in_s) * BF_PAGE), BF_PAGE);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rcx, rcy, get_semaphore(sem_p1a)), 1);
#else
            for (uint32_t j = 0; j < 2; j++) {
                noc_async_write(p_a1 + j * BF_PAGE, get_noc_addr(rax, ray, st4_slot + (j * 20u + k_in_s) * BF_PAGE), BF_PAGE);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rax, ray, get_semaphore(sem_b2)), 1);
#endif
            cp1a.pop_front(2);
        };

        auto dm0_drain_hw = [&](uint32_t mt) {
            if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
                const uint32_t h_p0 = (s * MT + mt) * 80u + 4u * k_in_s;
                const auto ho = TensorAccessor(hout_a, hout_addr, BF_PAGE);
                CircularBuffer chw(cb_hw);
                chw.wait_front(4);
                const uint32_t phw = chw.get_read_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    noc_async_write(phw + k * BF_PAGE, ho.get_noc_addr(h_p0 + k), BF_PAGE);
                }
#ifdef HC2MT_TAP_OUT
                const uint32_t tap_sem_id = (mt & 1u) ? W_SEM_TAP_O : W_SEM_TAP_E;
                if (m >= 20u) {
                    const uint32_t tap_rp_base = CircularBuffer(cb_tap_rp).get_write_ptr();
                    const uint32_t tap_slot = (mt & 1u) * 12u + (s - 1u) * 4u;
                    noc_async_write(phw, get_noc_addr(cx, cy, tap_rp_base + tap_slot * BF_PAGE), 4u * BF_PAGE);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(tap_sem_id)), 1u);
                    chw.pop_front(4);
                } else {
                    noc_async_writes_flushed();
                    chw.pop_front(4);
                    CircularBuffer ctap_rp(cb_tap_rp), ctap_out(cb_tap_out);
                    ctap_rp.reserve_back(12);
                    volatile tt_l1_ptr uint32_t* sem_tap = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(tap_sem_id));
                    noc_semaphore_wait_min(sem_tap, ((mt >> 1) + 1u) * 3u);
                    ctap_rp.push_back(12);
                    ctap_out.wait_front(4);
                    const uint32_t ptap = ctap_out.get_read_ptr();
                    const auto tap_acc = TensorAccessor(tap_a, get_common_arg_val<uint32_t>(0), BF_PAGE);
                    const uint32_t tap_p0 = mt * 80u + 4u * k_in_s;
                    for (uint32_t k = 0; k < 4; k++) {
                        noc_async_write(ptap + k * BF_PAGE, tap_acc.get_noc_addr(tap_p0 + k), BF_PAGE);
                    }
                    noc_async_writes_flushed();
                    ctap_out.pop_front(4);
                }
#else
                noc_async_writes_flushed();
                chw.pop_front(4);
#endif
            }
        };

        auto dm0_launch_w2a = [&]() {
            cw2a.reserve_back(20);
            const uint32_t pw2a = cw2a.get_write_ptr();
            const uint32_t b_a0 = (m & 1u) ? 4u : 0u;
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t b = (k + m) & 3u;
                noc_async_read(w2.get_noc_addr(w2_p0 + b_a0 + b), pw2a + b * 5u * B8_PAGE, 5u * B8_PAGE);
            }
        };

        auto dm0_phase2_tail = [&](uint32_t mt, uint32_t t4_addr, bool zlb_pushed, bool finish_w2a) {
            const uint32_t h_p0 = (s * MT + mt) * 80u + 4u * k_in_s;
            if (!zlb_pushed) {
                noc_semaphore_wait_min(sem_zlb, mt + 1u);
                if (finish_w2a) {
                    noc_async_read_barrier();
                    cw2a.push_back(20);
                }
                cz.push_back(5);
            }

            if constexpr (COMBINE == 1) {
#ifdef HC2MT_V3_RED12
                noc_semaphore_wait_min(sem_zlc, mt + 1u);
#endif
                invalidate_l1_cache();
                const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
                CircularBuffer cinj(cb_inj);
                const volatile tt_l1_ptr uint16_t* v16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(t4_addr);
                cinj.reserve_back(1);
                const uint32_t pinj = cinj.get_write_ptr();
                uint16_t v_loc[32];
                for (uint32_t t = 0; t < 32; t++) v_loc[t] = v16[t * 4u + s];
                broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(pinj), v_loc);
                asm volatile("fence" ::: "memory");
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(pinj, ib.get_noc_addr(h_p0 + i), BF_PAGE);
                }
                cinj.push_back(1);
            }

            noc_semaphore_wait_min(sem_zla, mt + 1u);
#ifdef HC2MT_V3_RED12
            if constexpr (COMBINE != 1) {
                noc_semaphore_wait_min(sem_zlc, mt + 1u);
            }
#endif
            cz.push_back(6);

            if constexpr (COMBINE == 1) {
                noc_async_writes_flushed();
                CircularBuffer(cb_inj).pop_front(1);
            }
        };

        // Prologue: mt = 0
        dm0_read_h_iv(0u);
        {
            cw1a.reserve_back(24);
            const uint32_t pw1a = cw1a.get_write_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t b = (k + m) & 3u;
                noc_async_read(w1.get_noc_addr(w1_p0 + b), pw1a + b * 6u * B8_PAGE, 6u * B8_PAGE);
            }
            noc_async_read_barrier();
            cw1a.push_back(24);
        }
        dm0_stage_a(0u);
        dm0_drain_hw(0u);
        if constexpr (MT == 1u) {
            dm0_launch_w2a();
        }

        // Steady state: overlap Phase1(p+1) with rq(p) broadcast & w2a (on p==0), defer hout(p+1) after cz(6)!
        for (uint32_t p = 0; p + 1u < MT; p++) {
            dm0_read_h_iv(p + 1u);
            if (p == 0u) {
                dm0_launch_w2a();
            }

            // Hidden inside TRISC Phase1(p+1) (inj+sq+ss+hm+mm1_A0): deliver rq(p) early so Phase2(p) has 0 wait!
            cz.reserve_back(11);
            const uint32_t t4_addr = cz.get_write_ptr() + 4u * BF_PAGE;
            crb.reserve_back(1);
            noc_semaphore_wait_min(sem_rq, p + 1u);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint16_t* rq16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(t4_addr + 256u + s * 64u);
            uint16_t rq_loc[32];
            for (uint32_t t = 0; t < 32; t++) rq_loc[t] = rq16[t];
            broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(crb.get_write_ptr()), rq_loc);
            asm volatile("fence" ::: "memory");
            crb.push_back(1);

            bool zlb_pushed = false;
            if (p > 0u) {
                invalidate_l1_cache();
                if (*sem_zlb >= p + 1u) {
                    cz.push_back(5);
                    zlb_pushed = true;
                }
            }

            dm0_stage_a(p + 1u);
            dm0_phase2_tail(p, t4_addr, zlb_pushed, (p == 0u));
            dm0_drain_hw(p + 1u);
        }

        // Epilogue: Phase2(MT - 1)
        {
            const uint32_t last = MT - 1u;
            cz.reserve_back(11);
            const uint32_t t4_addr = cz.get_write_ptr() + 4u * BF_PAGE;
            crb.reserve_back(1);
            noc_semaphore_wait_min(sem_rq, last + 1u);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint16_t* rq16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(t4_addr + 256u + s * 64u);
            uint16_t rq_loc[32];
            for (uint32_t t = 0; t < 32; t++) rq_loc[t] = rq16[t];
            broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(crb.get_write_ptr()), rq_loc);
            asm volatile("fence" ::: "memory");
            crb.push_back(1);
            dm0_phase2_tail(last, t4_addr, false, (MT == 1u));
        }
        if constexpr ((FUSE_INJ >= 1 && WRITE_H == 1) || COMBINE == 1) {
            noc_async_write_barrier();
        }
#ifdef HC2MT_V3_SPLIT_CB
        if (m == 0u) {
            noc_async_write_barrier();
        }
#endif
        noc_async_atomic_barrier();
#else
        for (uint32_t mt = 0; mt < MT; mt++) {
            const uint32_t h_p0 = (s * MT + mt) * 80u + 4u * k_in_s;
            ca.reserve_back(4);
            const uint32_t pa = ca.get_write_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                noc_async_read(hh.get_noc_addr(h_p0 + k), pa + k * BF_PAGE, BF_PAGE);
            }
            uint32_t pinjs = 0;
            if constexpr (FUSE_INJ >= 1) {
                const auto iv = TensorAccessor(iv_a, iv_addr, BF_PAGE);
                CircularBuffer cinjs(cb_injs);
                cinjs.reserve_back(1);
                pinjs = cinjs.get_write_ptr();
                noc_async_read(iv.get_noc_addr(mt * 8u + (m & 7u)), pinjs, IV_BYTES);
            }
            noc_async_read_barrier();
            if constexpr (FUSE_INJ >= 1) {
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* iv16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pinjs);
                uint16_t iv_loc[32];
                for (uint32_t t = 0; t < 32; t++) iv_loc[t] = iv16[t * 4u + s];
                broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(pinjs), iv_loc);
                asm volatile("fence" ::: "memory");
                CircularBuffer(cb_injs).push_back(1);
            }
            ca.push_back(4);

            // Load W1a (& W2a for non-V2) ONCE on mt == 0 (NOC_0 overlapped with EDM NOC_1!)
            if (mt == 0u) {
                cw1a.reserve_back(24);
                const uint32_t pw1a = cw1a.get_write_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w1.get_noc_addr(w1_p0 + b), pw1a + b * 6u * B8_PAGE, 6u * B8_PAGE);
                }
                noc_async_read_barrier();
                cw1a.push_back(24);
#ifndef HC2MT_V2
                cw2a.reserve_back(20);
                const uint32_t pw2a = cw2a.get_write_ptr();
                const uint32_t b_a0 = (m & 1u) ? 4u : 0u;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w2.get_noc_addr(w2_p0 + b_a0 + b), pw2a + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
                noc_async_read_barrier();
                cw2a.push_back(20);
#endif
            }

#ifdef HC2MT_V2
            // Dual-NoC mm1 staging: ROLE 0 (NOC_0) stages SR_A (A0: 4 tiles, A1: 2 tiles) in parallel with ROLE 1 -> SR_B!
            {
                cp1a.wait_front(4);
                const uint32_t p_a0 = cp1a.get_read_ptr();
                for (uint32_t j = 0; j < 4; j++) {
                    noc_async_write(p_a0 + j * BF_PAGE, get_noc_addr(rax, ray, st_base + (j * 20u + k_in_s) * BF_PAGE), BF_PAGE);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rax, ray, get_semaphore(R_SEM_P1_A)), 1);
                cp1a.pop_front(4);

                cp1a.wait_front(2);
                const uint32_t p_a1 = cp1a.get_read_ptr();
                for (uint32_t j = 0; j < 2; j++) {
                    noc_async_write(p_a1 + j * BF_PAGE, get_noc_addr(rax, ray, st4_base + (j * 20u + k_in_s) * BF_PAGE), BF_PAGE);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rax, ray, get_semaphore(R_SEM_P1_B2)), 1);
                cp1a.pop_front(2);
            }
            // Defer W2a DRAM prefetch to overlap with reducer wait (mt == 0 only!)
            if (mt == 0u) {
                cw2a.reserve_back(20);
                const uint32_t pw2a = cw2a.get_write_ptr();
                const uint32_t b_a0 = (m & 1u) ? 4u : 0u;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w2.get_noc_addr(w2_p0 + b_a0 + b), pw2a + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
            }
#endif

            // 1. EARLY rq arrival from SR_B[0] -> build cb_rb immediately so TRISC computes hmr during reducer wait!
            cz.reserve_back(11);
            const uint32_t t4_addr = cz.get_write_ptr() + 4u * BF_PAGE;
            crb.reserve_back(1);
            noc_semaphore_wait_min(sem_rq, mt + 1u);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint16_t* rq16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(t4_addr + 256u + s * 64u);
            uint16_t rq_loc[32];
            for (uint32_t t = 0; t < 32; t++) rq_loc[t] = rq16[t];
            broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(crb.get_write_ptr()), rq_loc);
            asm volatile("fence" ::: "memory");
            crb.push_back(1);

            // 2. Hidden inside zl_wait: issue hout DRAM writes
            if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
                const auto ho = TensorAccessor(hout_a, hout_addr, BF_PAGE);
                CircularBuffer chw(cb_hw);
                chw.wait_front(4);
                const uint32_t phw = chw.get_read_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    noc_async_write(phw + k * BF_PAGE, ho.get_noc_addr(h_p0 + k), BF_PAGE);
                }
            }

            // 3. SR_B[0] finishes FIRST (zl[6..9] in cb_zl[0..3] + v in cb_zl[4]) -> push 5 so TRISC runs mm2 k=6..9!
            noc_semaphore_wait_min(sem_zlb, mt + 1u);
#ifdef HC2MT_V2
            if (mt == 0u) {
                noc_async_read_barrier();
                cw2a.push_back(20);
            }
#endif
            cz.push_back(5);

            // 4. Hidden inside W_SEM_ZLA wait: COMBINE == 1 injb DRAM write on NCRISC!
            if constexpr (COMBINE == 1) {
                invalidate_l1_cache();
                const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
                CircularBuffer cinj(cb_inj);
                const volatile tt_l1_ptr uint16_t* v16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(t4_addr);
                cinj.reserve_back(1);
                const uint32_t pinj = cinj.get_write_ptr();
                uint16_t v_loc[32];
                for (uint32_t t = 0; t < 32; t++) v_loc[t] = v16[t * 4u + s];
                broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(pinj), v_loc);
                asm volatile("fence" ::: "memory");
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(pinj, ib.get_noc_addr(h_p0 + i), BF_PAGE);
                }
                cinj.push_back(1);
            }

            // 5. SR_A[0] finishes (zl[0..5] in cb_zl[5..10]) -> push 6 so TRISC finishes mm2 k=0..5 + sigmoid!
            noc_semaphore_wait_min(sem_zla, mt + 1u);
            cz.push_back(6);

            // Flush NOC L1 reads before popping cb_hw / cb_inj (full write barrier once after MT loop!)
            if constexpr ((FUSE_INJ >= 1 && WRITE_H == 1) || COMBINE == 1) {
                noc_async_writes_flushed();
                if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
                    CircularBuffer(cb_hw).pop_front(4);
                }
                if constexpr (COMBINE == 1) {
                    CircularBuffer(cb_inj).pop_front(1);
                }
            }
        }
        if constexpr ((FUSE_INJ >= 1 && WRITE_H == 1) || COMBINE == 1) {
            noc_async_write_barrier();
        }
#ifdef HC2MT_V2
        noc_async_atomic_barrier();
#endif
#endif
    } else {
        const auto nw = TensorAccessor(nw_a, nw_addr, BF_PAGE);
        const auto w1 = TensorAccessor(w1_a, w1_addr, B8_PAGE);
        const auto w2 = TensorAccessor(w2_a, w2_addr, B8_PAGE);
        const auto mx = TensorAccessor(mx_a, mx_addr, MX_PAGE);
        CircularBuffer cn(cb_n), cw1b(cb_w1b), cw2b(cb_w2b), cp1(cb_p1);
#ifdef HC2MT_V3_SPLIT_CB
        uint32_t st_base  = 0u;
        uint32_t st4_base = 0u;
        uint32_t ss_dst   = 0u;
        volatile tt_l1_ptr uint32_t* sem_ss_a  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_SS_ADDR));
        volatile tt_l1_ptr uint32_t* sem_st_a  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_ST_ADDR));
        volatile tt_l1_ptr uint32_t* sem_st4_a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_ST4_ADDR));
#else
        CircularBuffer cst(cb_st);
        const uint32_t st_base    = cst.get_write_ptr();
        const uint32_t st4_base   = CircularBuffer(cb_st_4).get_write_ptr();
        const uint32_t ss_dst     = CircularBuffer(cb_st_ss).get_write_ptr();
#endif
        const uint32_t ss_scratch = CircularBuffer(cb_rb_out).get_write_ptr();
        const uint32_t rp_base    = CircularBuffer(cb_rp).get_write_ptr();
        const uint32_t ss_off     = (k_in_s < 16u) ? (k_in_s * 32u) : (1024u + (k_in_s - 16u) * 32u);

        // Read nw ONCE (stays resident across all MT tiles!)
        cn.reserve_back(4);
        const uint32_t pn = cn.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            noc_async_read(nw.get_noc_addr(4u * m + k), pn + k * BF_PAGE, BF_PAGE);
        }
#if defined(HC2_FUSE_AG4) || defined(HC2MT_V2)
        noc_async_read_barrier();
        cn.push_back(4);
#endif

#ifdef HC2MT_V3
        uint32_t o_base = 0u;
        uint32_t p1x = 0u, p1y = 0u, p2x = 0u, p2y = 0u, p3x = 0u, p3y = 0u;
        if constexpr (FUSE_INJ >= 2) {
#ifdef HC2MT_V3_AG4_BF8
            o_base = CircularBuffer(cb_oloc).get_write_ptr();
#else
            o_base = CircularBuffer(cb_o).get_write_ptr();
#endif
            if (m < 20u) {
                p1x = get_arg_val<uint32_t>(16); p1y = get_arg_val<uint32_t>(17);
                p2x = get_arg_val<uint32_t>(18); p2y = get_arg_val<uint32_t>(19);
                p3x = get_arg_val<uint32_t>(20); p3y = get_arg_val<uint32_t>(21);
            }
        }
        bool o_in_flight = false;
#if defined(HC2MT_AG4_V4) || defined(HC2MT_V3_NOLOC)
        const uint32_t ag4_in_addr = get_arg_val<uint32_t>(22);
        const uint32_t my_rank     = get_arg_val<uint32_t>(23);
        const auto ag4_in_t        = TensorAccessor(ag4_in_a, ag4_in_addr, BF_PAGE);
#endif
#ifdef HC2MT_V3_OSUM_MCAST
        uint32_t ox0 = 0u, oy0 = 0u, ox1 = 0u, oy1 = 0u, osum_mcast_ok = 0u;
        if (m < 20u) {
            ox0           = get_arg_val<uint32_t>(RTA_OSUM_BASE + 0u);
            oy0           = get_arg_val<uint32_t>(RTA_OSUM_BASE + 1u);
            ox1           = get_arg_val<uint32_t>(RTA_OSUM_BASE + 2u);
            oy1           = get_arg_val<uint32_t>(RTA_OSUM_BASE + 3u);
            osum_mcast_ok = get_arg_val<uint32_t>(RTA_OSUM_BASE + 4u);
        }
#endif
#ifdef HC2MT_V3_EDM_DB
        const uint32_t my_ag_sem_id = (k_in_s < 10u) ? W_SEM_AG : W_SEM_AG_R;
#else
        constexpr uint32_t my_ag_sem_id = W_SEM_AG;
#endif

        auto issue_o_reads = [&](uint32_t mt_idx, uint32_t po) {
            const auto oo = TensorAccessor(o_a, o_addr, O_PAGE);
            const uint32_t om0 = mt_idx * 80u + 4u * k_in_s;
#ifdef HC2MT_V3_NOLOC
            uint32_t rem_slot = 0u;
            for (uint32_t si = 0; si < FUSE_INJ; si++) {
                const uint32_t s_i = (si + m) & (FUSE_INJ - 1u);
                if (s_i == my_rank) continue;
                const uint32_t dst_b = po + rem_slot * 4u * O_PAGE;
                const uint32_t p_off = s_i * MT * 80u + om0;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t kk = (k + m) & 3u;
                    noc_async_read(oo.get_noc_addr(p_off + kk), dst_b + kk * O_PAGE, O_PAGE);
                }
                rem_slot++;
            }
#else
            for (uint32_t si = 0; si < FUSE_INJ; si++) {
                const uint32_t s_i = (si + m) & (FUSE_INJ - 1u);
                const uint32_t dst_b = po + s_i * 4u * O_PAGE;
#if defined(HC2MT_AG4_V4) && !defined(HC2MT_V3_AG4_BF8)
                if (s_i == my_rank) {
                    for (uint32_t k = 0; k < 4; k++) {
                        const uint32_t kk = (k + m) & 3u;
                        noc_async_read(ag4_in_t.get_noc_addr(om0 + kk), dst_b + kk * BF_PAGE, BF_PAGE);
                    }
                    continue;
                }
#endif
                const uint32_t p_off = s_i * MT * 80u + om0;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t kk = (k + m) & 3u;
                    noc_async_read(oo.get_noc_addr(p_off + kk), dst_b + kk * O_PAGE, O_PAGE);
                }
            }
#endif
        };
#ifdef HC2MT_V3_NOLOC
        auto issue_oloc_reads = [&](uint32_t mt_idx, uint32_t ploc) {
            const uint32_t om0 = mt_idx * 80u + 4u * k_in_s;
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t kk = (k + m) & 3u;
                noc_async_read(ag4_in_t.get_noc_addr(om0 + kk), ploc + kk * BF_PAGE, BF_PAGE);
            }
        };
#endif

        auto launch_w2b = [&]() {
            cw2b.reserve_back(20);
            const uint32_t pw2b = cw2b.get_write_ptr();
            const uint32_t b_b0 = (m & 1u) ? 0u : 4u;
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t b = (k + m) & 3u;
                noc_async_read(w2.get_noc_addr(w2_p0 + b_b0 + b), pw2b + b * 5u * B8_PAGE, 5u * B8_PAGE);
            }
        };

        auto dm1_phase1 = [&](uint32_t mt) {
            if constexpr (FUSE_INJ >= 1) {
                CircularBuffer co(cb_o);
                if constexpr (FUSE_INJ >= 2) {
                    if (m < 20u) {
#ifdef HC2MT_V3_NOLOC
                        constexpr uint32_t NO = 4u * (FUSE_INJ - 1u);
                        CircularBuffer col(cb_oloc);
                        if (o_in_flight) {
                            noc_async_read_barrier();
                            co.push_back(NO);
                            col.push_back(4);
                            o_in_flight = false;
                        } else {
                            // Local ag4_in read starts IMMEDIATELY before waiting on remote AG4 sem!
                            col.reserve_back(4);
                            issue_oloc_reads(mt, col.get_write_ptr());
#ifdef HC2_FUSE_AG4
                            volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(my_ag_sem_id));
                            noc_semaphore_wait_min(sem_ag, mt + 1u);
#endif
                            co.reserve_back(NO);
                            issue_o_reads(mt, co.get_write_ptr());
                            noc_async_read_barrier();
                            co.push_back(NO);
                            col.push_back(4);
                        }
#else
                        constexpr uint32_t NO = 4u * FUSE_INJ;
                        if (o_in_flight) {
                            noc_async_read_barrier();
                            co.push_back(NO);
                            o_in_flight = false;
                        } else {
#ifdef HC2_FUSE_AG4
                            volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(my_ag_sem_id));
                            noc_semaphore_wait_min(sem_ag, mt + 1u);
#endif
                            co.reserve_back(NO);
                            issue_o_reads(mt, co.get_write_ptr());
                            noc_async_read_barrier();
                            co.push_back(NO);
                        }
#endif

                        if (mt == 0u) {
                            cw1b.reserve_back(20);
                            const uint32_t pw1b = cw1b.get_write_ptr();
                            for (uint32_t k = 0; k < 4; k++) {
                                const uint32_t b = (k + m) & 3u;
                                noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                            }
                        } else if (mt == 1u) {
                            // Overlap W2b DRAM read with TRISC Phase1(1) instead of stalling mt=0 -> mt=1!
                            launch_w2b();
                        }

                        // Fan out summed o_sum[0..3] (8 KB) to peer streams s=1,2,3!
                        CircularBuffer cosum(cb_osum);
                        cosum.wait_front(4);
                        const uint32_t os_ptr = cosum.get_read_ptr();
#ifdef HC2MT_V3_AG4_BF8
                        const uint32_t o_dst = o_base + (mt & 1u) * 4u * BF_PAGE;
#else
                        const uint32_t o_dst = o_base + (mt & (FUSE_INJ - 1u)) * 4u * BF_PAGE;
#endif
#ifdef HC2MT_V3_OSUM_MCAST
                        if (osum_mcast_ok) {
                            const uint32_t mx0 = (noc_index == 0) ? ox0 : ox1;
                            const uint32_t my0 = (noc_index == 0) ? oy0 : oy1;
                            const uint32_t mx1 = (noc_index == 0) ? ox1 : ox0;
                            const uint32_t my1 = (noc_index == 0) ? oy1 : oy0;
                            const uint32_t sv_addr = ss_scratch + 192u;
                            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sv_addr) = mt + 1u;
                            asm volatile("fence" ::: "memory");
                            noc_async_write_multicast(os_ptr, get_noc_multicast_addr(mx0, my0, mx1, my1, o_dst), 4u * BF_PAGE, 3u);
                            noc_async_write_barrier();
                            noc_semaphore_set_multicast(sv_addr, get_noc_multicast_addr(mx0, my0, mx1, my1, get_semaphore(W_SEM_OSUM)), 3u);
                        } else {
                            noc_async_write(os_ptr, get_noc_addr(p1x, p1y, o_dst), 4u * BF_PAGE);
                            noc_async_write(os_ptr, get_noc_addr(p2x, p2y, o_dst), 4u * BF_PAGE);
                            noc_async_write(os_ptr, get_noc_addr(p3x, p3y, o_dst), 4u * BF_PAGE);
                            noc_async_write_barrier();
                            noc_semaphore_inc(get_noc_addr(p1x, p1y, get_semaphore(W_SEM_OSUM)), 1u);
                            noc_semaphore_inc(get_noc_addr(p2x, p2y, get_semaphore(W_SEM_OSUM)), 1u);
                            noc_semaphore_inc(get_noc_addr(p3x, p3y, get_semaphore(W_SEM_OSUM)), 1u);
                        }
#else
                        noc_async_write(os_ptr, get_noc_addr(p1x, p1y, o_dst), 4u * BF_PAGE);
                        noc_async_write(os_ptr, get_noc_addr(p2x, p2y, o_dst), 4u * BF_PAGE);
                        noc_async_write(os_ptr, get_noc_addr(p3x, p3y, o_dst), 4u * BF_PAGE);
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(p1x, p1y, get_semaphore(W_SEM_OSUM)), 1u);
                        noc_semaphore_inc(get_noc_addr(p2x, p2y, get_semaphore(W_SEM_OSUM)), 1u);
                        noc_semaphore_inc(get_noc_addr(p3x, p3y, get_semaphore(W_SEM_OSUM)), 1u);
#endif
                        cosum.pop_front(4);
                    } else {
                        volatile tt_l1_ptr uint32_t* sem_os = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_OSUM));
#ifdef HC2MT_V3_AG4_BF8
                        CircularBuffer cosrc(cb_oloc);
#else
                        CircularBuffer cosrc(cb_o);
#endif
                        cosrc.reserve_back(4);
                        noc_semaphore_wait_min(sem_os, mt + 1u);
                        cosrc.push_back(4);
                        if (mt == 0u) {
                            cw1b.reserve_back(20);
                            const uint32_t pw1b = cw1b.get_write_ptr();
                            for (uint32_t k = 0; k < 4; k++) {
                                const uint32_t b = (k + m) & 3u;
                                noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                            }
                        } else if (mt == 1u) {
                            launch_w2b();
                        }
                    }
                } else {
#ifdef HC2_FUSE_AG4
                    volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_AG));
                    noc_semaphore_wait_min(sem_ag, mt + 1u);
#endif
                    const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
                    co.reserve_back(4);
                    const uint32_t po = co.get_write_ptr();
                    const uint32_t om0 = mt * 80u + 4u * k_in_s;
                    for (uint32_t k = 0; k < 4; k++) {
                        const uint32_t kk = (k + s) & 3u;
                        noc_async_read(oo.get_noc_addr(om0 + kk), po + kk * BF_PAGE, BF_PAGE);
                    }
                    noc_async_read_barrier();
                    co.push_back(4);
                    if (mt == 0u) {
                        cw1b.reserve_back(20);
                        const uint32_t pw1b = cw1b.get_write_ptr();
                        for (uint32_t k = 0; k < 4; k++) {
                            const uint32_t b = (k + m) & 3u;
                            noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                        }
                    } else if (mt == 1u) {
                        launch_w2b();
                    }
                }
            } else if (mt == 0u) {
                cw1b.reserve_back(20);
                const uint32_t pw1b = cw1b.get_write_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
            } else if (mt == 1u) {
                launch_w2b();
            }

#ifdef HC2MT_V3_SPLIT_CB
            if (ss_dst == 0u) {
                noc_semaphore_wait_min(sem_ss_a, 1u);
                noc_semaphore_wait_min(sem_st_a, 1u);
                noc_semaphore_wait_min(sem_st4_a, 1u);
                invalidate_l1_cache();
                ss_dst   = *sem_ss_a;
                st_base  = *sem_st_a;
                st4_base = *sem_st4_a;
            }
#endif
            const uint32_t ss_slot  = ss_dst   + (mt & 1u) * BF_PAGE;
            const uint32_t st_slot  = st_base  + (mt & 1u) * 80u * BF_PAGE;
            const uint32_t st4_slot = st4_base + (mt & 1u) * 40u * BF_PAGE;
            const uint32_t sem_ss_id  = (mt & 1u) ? R_SEM_SS_O : R_SEM_SS;
            const uint32_t sem_p1b_id = (mt & 1u) ? R_SEM_P1_B1_O : R_SEM_P1_B1;
            const uint32_t sem_b2_id  = (mt & 1u) ? R_SEM_P1_B2_O : R_SEM_P1_B2;

            // 1. EARLY ss staging -> BOTH SR_A[s] and SR_B[s] slot (mt & 1)
            {
                cp1.wait_front(1);
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* ss_in = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cp1.get_read_ptr());
                volatile tt_l1_ptr uint16_t* ss_pk = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ss_scratch);
                for (uint32_t r = 0; r < 16; r++) {
                    ss_pk[r]      = ss_in[r * 16u];
                    ss_pk[16 + r] = ss_in[512u + r * 16u];
                }
                asm volatile("fence" ::: "memory");
                noc_async_write(ss_scratch,       get_noc_addr(rax, ray, ss_slot + ss_off),        32);
                noc_async_write(ss_scratch + 32u, get_noc_addr(rax, ray, ss_slot + 512u + ss_off), 32);
                noc_async_write(ss_scratch,       get_noc_addr(rbx, rby, ss_slot + ss_off),        32);
                noc_async_write(ss_scratch + 32u, get_noc_addr(rbx, rby, ss_slot + 512u + ss_off), 32);
#ifdef HC2MT_V3_RED12
                noc_async_write(ss_scratch,       get_noc_addr(rcx, rcy, ss_slot + ss_off),        32);
                noc_async_write(ss_scratch + 32u, get_noc_addr(rcx, rcy, ss_slot + 512u + ss_off), 32);
#endif
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rax, ray, get_semaphore(sem_ss_id)), 1);
                noc_semaphore_inc(get_noc_addr(rbx, rby, get_semaphore(sem_ss_id)), 1);
#ifdef HC2MT_V3_RED12
                noc_semaphore_inc(get_noc_addr(rcx, rcy, get_semaphore(sem_ss_id)), 1);
#endif
                cp1.pop_front(1);
            }

            if (mt == 0u) {
                noc_async_read_barrier();
                cw1b.push_back(20);
                if constexpr (MT == 1u) {
                    launch_w2b();
                }
            }

            // 2. Pipelined mm1 staging to SR_B slot (mt & 1)
            {
                cp1.wait_front(4);
                const uint32_t p_b0 = cp1.get_read_ptr();
                for (uint32_t j = 0; j < 4; j++) {
                    noc_async_write(p_b0 + j * BF_PAGE, get_noc_addr(rbx, rby, st_slot + (j * 20u + k_in_s) * BF_PAGE), BF_PAGE);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rbx, rby, get_semaphore(sem_p1b_id)), 1);
                cp1.pop_front(4);

                cp1.wait_front(1);
#ifdef HC2MT_V3_RED12
                // RED12: B1 (nt=10) goes to G2[s] cb_st_4 (disjoint from DM0's A1 in G2[s] cb_st!)
                noc_async_write(cp1.get_read_ptr(), get_noc_addr(rcx, rcy, st4_slot + k_in_s * BF_PAGE), BF_PAGE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rcx, rcy, get_semaphore(sem_b2_id)), 1);
#else
                noc_async_write(cp1.get_read_ptr(), get_noc_addr(rbx, rby, st4_slot + k_in_s * BF_PAGE), BF_PAGE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rbx, rby, get_semaphore(sem_b2_id)), 1);
#endif
                cp1.pop_front(1);
            }

            if ((MT == 1u && mt == 0u) || (MT > 1u && mt == 1u)) {
                noc_async_read_barrier();
                cw2b.push_back(20);
            }
        };

        auto dm1_phase2 = [&](uint32_t mt) {
            CircularBuffer crp(cb_rp);
            const uint32_t sem_rp_id = (mt & 1u) ? W_SEM_RP_O : W_SEM_RP;
            if (m >= 20u) {
                CircularBuffer cp2(cb_p2);
                cp2.wait_front(4);
                const uint32_t ps = cp2.get_read_ptr();
                const uint32_t slot = (mt & 1u) * 12u + 4u * (s - 1u);
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(ps + i * BF_PAGE, get_noc_addr(cx, cy, rp_base + (slot + i) * BF_PAGE), BF_PAGE);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(sem_rp_id)), 1);
                cp2.pop_front(4);
            } else {
                // Non-blocking prefetch of o[mt+2] while TRISC runs Phase2(mt) (~5 us free window on m < 20 BRISC!)
                if constexpr (FUSE_INJ >= 2) {
                    if (mt + 2u < MT && !o_in_flight) {
                        bool ag_rdy = true;
#ifdef HC2_FUSE_AG4
                        volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(my_ag_sem_id));
                        invalidate_l1_cache();
                        ag_rdy = (*sem_ag >= mt + 3u);
#endif
                        if (ag_rdy) {
                            CircularBuffer co(cb_o);
#ifdef HC2MT_V3_NOLOC
                            constexpr uint32_t NO = 4u * (FUSE_INJ - 1u);
                            CircularBuffer col(cb_oloc);
                            co.reserve_back(NO);
                            col.reserve_back(4);
                            issue_o_reads(mt + 2u, co.get_write_ptr());
                            issue_oloc_reads(mt + 2u, col.get_write_ptr());
#else
                            constexpr uint32_t NO = 4u * FUSE_INJ;
                            co.reserve_back(NO);
                            issue_o_reads(mt + 2u, co.get_write_ptr());
#endif
                            o_in_flight = true;
                        }
                    }
                }
                crp.reserve_back(12);
                volatile tt_l1_ptr uint32_t* sem_rp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rp_id));
                noc_semaphore_wait_min(sem_rp, ((mt >> 1) + 1u) * 3u);
                crp.push_back(12);
                CircularBuffer cm(cb_mix);
                cm.wait_front(4);
                const uint32_t ms = cm.get_read_ptr();
                const uint32_t mx_p0 = mt * 80u + 4u * m;
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(ms + i * MX_PAGE, mx.get_noc_addr(mx_p0 + i), MX_PAGE);
                }
                noc_async_writes_flushed();
                cm.pop_front(4);
            }
        };

        dm1_phase1(0u);
        for (uint32_t p = 0; p + 1u < MT; p++) {
            dm1_phase1(p + 1u);
            dm1_phase2(p);
        }
        dm1_phase2(MT - 1u);
        if (m < 20u) {
            noc_async_write_barrier();
        }
        noc_async_atomic_barrier();
#else
#ifdef HC2MT_V2
        // Load o[0] BEFORE loop (o[mt+1] prefetched during mt reducer wait!) + launch W1b async (EDM_ISO3!)
        if constexpr (FUSE_INJ >= 1) {
#ifdef HC2_FUSE_AG4
            volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_AG));
            noc_semaphore_wait_min(sem_ag, 1u);
#endif
            const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
            CircularBuffer co(cb_o);
            constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
            co.reserve_back(NO);
            const uint32_t po = co.get_write_ptr();
            const uint32_t om0 = 4u * k_in_s;
            for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                const uint32_t p_off = s_i * MT * 80u + om0;
                const uint32_t dst_b = po + s_i * 4u * BF_PAGE;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t kk = (k + s) & 3u;
                    noc_async_read(oo.get_noc_addr(p_off + kk), dst_b + kk * BF_PAGE, BF_PAGE);
                }
            }
            noc_async_read_barrier();
            co.push_back(NO);
        }
        cw1b.reserve_back(20);
        {
            const uint32_t pw1b = cw1b.get_write_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t b = (k + m) & 3u;
                noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
            }
        }
#endif

        for (uint32_t mt = 0; mt < MT; mt++) {
#ifndef HC2MT_V2
#ifdef HC2_FUSE_AG4
            if constexpr (FUSE_INJ >= 1) {
                volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_AG));
                noc_semaphore_wait_min(sem_ag, mt + 1u);
                const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
                CircularBuffer co(cb_o);
                constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
                co.reserve_back(NO);
                const uint32_t po = co.get_write_ptr();
                const uint32_t om0 = mt * 80u + 4u * k_in_s;
                for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                    const uint32_t p_off = s_i * MT * 80u + om0;
                    const uint32_t dst_b = po + s_i * 4u * BF_PAGE;
                    for (uint32_t k = 0; k < 4; k++) {
                        const uint32_t kk = (k + s) & 3u;
                        noc_async_read(oo.get_noc_addr(p_off + kk), dst_b + kk * BF_PAGE, BF_PAGE);
                    }
                }
                noc_async_read_barrier();
                co.push_back(NO);
            }
            // EDM_ISO3: issue W1b async AFTER o[0] push so NOC_1 was 100% quiet during mt=0 AG4,
            // and W1b read overlaps TRISC inj + sq + ss + hm!
            if (mt == 0u) {
                cw1b.reserve_back(20);
                const uint32_t pw1b = cw1b.get_write_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
            }
#else
            if constexpr (FUSE_INJ >= 1) {
                const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
                CircularBuffer co(cb_o);
                constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
                co.reserve_back(NO);
                const uint32_t po = co.get_write_ptr();
                const uint32_t om0 = mt * 80u + 4u * k_in_s;
                for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                    const uint32_t p_off = s_i * MT * 80u + om0;
                    const uint32_t dst_b = po + s_i * 4u * BF_PAGE;
                    for (uint32_t k = 0; k < 4; k++) {
                        const uint32_t kk = (k + s) & 3u;
                        noc_async_read(oo.get_noc_addr(p_off + kk), dst_b + kk * BF_PAGE, BF_PAGE);
                    }
                }
                noc_async_read_barrier();
                if (mt == 0u) cn.push_back(4);
                co.push_back(NO);
            } else if (mt == 0u) {
                noc_async_read_barrier();
                cn.push_back(4);
            }
            if (mt == 0u) {
                cw1b.reserve_back(20);
                const uint32_t pw1b = cw1b.get_write_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
            }
#endif
#endif

            // 1. EARLY ss staging -> BOTH SR_A[s] and SR_B[s] (while W1b is in flight on mt==0!)
            {
                cp1.wait_front(1);
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* ss_in = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cp1.get_read_ptr());
                volatile tt_l1_ptr uint16_t* ss_pk = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ss_scratch);
                for (uint32_t r = 0; r < 16; r++) {
                    ss_pk[r]      = ss_in[r * 16u];
                    ss_pk[16 + r] = ss_in[512u + r * 16u];
                }
                asm volatile("fence" ::: "memory");
                noc_async_write(ss_scratch,       get_noc_addr(rax, ray, ss_dst + ss_off),        32);
                noc_async_write(ss_scratch + 32u, get_noc_addr(rax, ray, ss_dst + 512u + ss_off), 32);
                noc_async_write(ss_scratch,       get_noc_addr(rbx, rby, ss_dst + ss_off),        32);
                noc_async_write(ss_scratch + 32u, get_noc_addr(rbx, rby, ss_dst + 512u + ss_off), 32);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rax, ray, get_semaphore(R_SEM_SS)), 1);
                noc_semaphore_inc(get_noc_addr(rbx, rby, get_semaphore(R_SEM_SS)), 1);
#ifndef HC2MT_V2
                noc_async_atomic_barrier();
#endif
                cp1.pop_front(1);
            }

            // Finish W1b and launch W2b async (mt == 0 only!)
            if (mt == 0u) {
                noc_async_read_barrier();
                cw1b.push_back(20);

                cw2b.reserve_back(20);
                const uint32_t pw2b = cw2b.get_write_ptr();
                const uint32_t b_b0 = (m & 1u) ? 0u : 4u;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w2.get_noc_addr(w2_p0 + b_b0 + b), pw2b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
            }

            // 2. Pipelined mm1 staging: V2 stages ONLY SR_B (B0+B1) on NOC_1 (ROLE 0 stages SR_A on NOC_0!)
            {
                cp1.wait_front(4);
                const uint32_t p_b0 = cp1.get_read_ptr();
                for (uint32_t j = 0; j < 4; j++) {
                    noc_async_write(p_b0 + j * BF_PAGE, get_noc_addr(rbx, rby, st_base + (j * 20u + k_in_s) * BF_PAGE), BF_PAGE);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rbx, rby, get_semaphore(R_SEM_P1_B1)), 1);
#ifndef HC2MT_V2
                noc_async_atomic_barrier();
#endif
                cp1.pop_front(4);

                cp1.wait_front(1);
                noc_async_write(cp1.get_read_ptr(), get_noc_addr(rbx, rby, st4_base + k_in_s * BF_PAGE), BF_PAGE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rbx, rby, get_semaphore(R_SEM_P1_B2)), 1);
#ifndef HC2MT_V2
                noc_async_atomic_barrier();
#endif
                cp1.pop_front(1);

#ifndef HC2MT_V2
                cp1.wait_front(4);
                const uint32_t p_a0 = cp1.get_read_ptr();
                for (uint32_t j = 0; j < 4; j++) {
                    noc_async_write(p_a0 + j * BF_PAGE, get_noc_addr(rax, ray, st_base + (j * 20u + k_in_s) * BF_PAGE), BF_PAGE);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rax, ray, get_semaphore(R_SEM_P1_A)), 1);
                noc_async_atomic_barrier();
                cp1.pop_front(4);

                cp1.wait_front(2);
                const uint32_t p_a1 = cp1.get_read_ptr();
                for (uint32_t j = 0; j < 2; j++) {
                    noc_async_write(p_a1 + j * BF_PAGE, get_noc_addr(rax, ray, st4_base + (j * 20u + k_in_s) * BF_PAGE), BF_PAGE);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rax, ray, get_semaphore(R_SEM_P1_B2)), 1);
                noc_async_atomic_barrier();
                cp1.pop_front(2);
#endif
            }

            if (mt == 0u) {
                noc_async_read_barrier();
                cw2b.push_back(20);
            }

#ifdef HC2MT_V2
            // Lookahead prefetch o[mt+1] during mt reducer wait + mm2 (cb_o is ALREADY popped by TRISC in Phase 0!)
            if constexpr (FUSE_INJ >= 1) {
                if (mt + 1u < MT) {
#ifdef HC2_FUSE_AG4
                    volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_AG));
                    noc_semaphore_wait_min(sem_ag, mt + 2u);
#endif
                    const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
                    CircularBuffer co(cb_o);
                    constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
                    co.reserve_back(NO);
                    const uint32_t po = co.get_write_ptr();
                    const uint32_t om0 = (mt + 1u) * 80u + 4u * k_in_s;
                    for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                        const uint32_t p_off = s_i * MT * 80u + om0;
                        const uint32_t dst_b = po + s_i * 4u * BF_PAGE;
                        for (uint32_t k = 0; k < 4; k++) {
                            const uint32_t kk = (k + s) & 3u;
                            noc_async_read(oo.get_noc_addr(p_off + kk), dst_b + kk * BF_PAGE, BF_PAGE);
                        }
                    }
                    noc_async_read_barrier();
                    co.push_back(NO);
                }
            }
#endif

            // 3. Send p2 (m >= 20) or combine & write mixed (m < 20)
            CircularBuffer crp(cb_rp);
            if (m >= 20u) {
                CircularBuffer cp2(cb_p2);
                cp2.wait_front(4);
                const uint32_t ps = cp2.get_read_ptr();
                const uint32_t slot = 4u * (s - 1u);
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(ps + i * BF_PAGE, get_noc_addr(cx, cy, rp_base + (slot + i) * BF_PAGE), BF_PAGE);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(W_SEM_RP)), 1);
#ifndef HC2MT_V2
                noc_async_atomic_barrier();
#endif
                cp2.pop_front(4);
            } else {
                crp.reserve_back(12);
                volatile tt_l1_ptr uint32_t* sem_rp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_RP));
                noc_semaphore_wait_min(sem_rp, (mt + 1u) * 3u);
                crp.push_back(12);
                CircularBuffer cm(cb_mix);
                cm.wait_front(4);
                const uint32_t ms = cm.get_read_ptr();
                const uint32_t mx_p0 = mt * 80u + 4u * m;
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(ms + i * MX_PAGE, mx.get_noc_addr(mx_p0 + i), MX_PAGE);
                }
                noc_async_writes_flushed();
                cm.pop_front(4);
            }
        }
        if (m < 20u) {
            noc_async_write_barrier();
        }
#ifdef HC2MT_V2
        noc_async_atomic_barrier();
#endif
#endif
    }
#else
    if constexpr (ROLE == 0) {
        const auto hh = TensorAccessor(h_a, h_addr, BF_PAGE);
        const auto w1 = TensorAccessor(w1_a, w1_addr, B8_PAGE);
        const auto w2 = TensorAccessor(w2_a, w2_addr, B8_PAGE);
        CircularBuffer ca(cb_a), c1(cb_ones), cw1a(cb_w1a), cw2a(cb_w2a), crb(cb_rb), cz(cb_zl);
        volatile tt_l1_ptr uint32_t* sem_zl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));

        // Build cb_ones ONCE (stays resident across all MT tiles!)
        c1.reserve_back(1);
        uint16_t* one16 = reinterpret_cast<uint16_t*>(c1.get_write_ptr());
        #pragma GCC unroll 8
        for (uint32_t r = 0; r < 16; r++) {
            one16[r * 16] = 0x3F80u;
            one16[512 + r * 16] = 0x3F80u;
        }
        asm volatile("fence" ::: "memory");
        c1.push_back(1);

        for (uint32_t mt = 0; mt < MT; mt++) {
            const uint32_t h_p0 = (s * MT + mt) * 80u + 4u * k_in_s;
            ca.reserve_back(4);
            const uint32_t pa = ca.get_write_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                noc_async_read(hh.get_noc_addr(h_p0 + k), pa + k * BF_PAGE, BF_PAGE);
            }
            uint32_t pinjs = 0;
            if constexpr (FUSE_INJ >= 1) {
                const auto iv = TensorAccessor(iv_a, iv_addr, BF_PAGE);
                CircularBuffer cinjs(cb_injs);
                cinjs.reserve_back(1);
                pinjs = cinjs.get_write_ptr();
                noc_async_read(iv.get_noc_addr(mt * 8u + (m & 7u)), pinjs, IV_BYTES);
            }
            noc_async_read_barrier();
            if constexpr (FUSE_INJ >= 1) {
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* iv16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pinjs);
                uint16_t iv_loc[32];
                for (uint32_t t = 0; t < 32; t++) iv_loc[t] = iv16[t * 4u + s];
                broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(pinjs), iv_loc);
                asm volatile("fence" ::: "memory");
                CircularBuffer(cb_injs).push_back(1);
            }
            ca.push_back(4);

            // Load W1a & W2a ONCE on mt == 0!
            if (mt == 0u) {
                cw1a.reserve_back(24);
                const uint32_t pw1a = cw1a.get_write_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w1.get_noc_addr(w1_p0 + b), pw1a + b * 6u * B8_PAGE, 6u * B8_PAGE);
                }
                noc_async_read_barrier();
                cw1a.push_back(24);

                cw2a.reserve_back(20);
                const uint32_t pw2a = cw2a.get_write_ptr();
                const uint32_t b_a0 = (m & 1u) ? 4u : 0u;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w2.get_noc_addr(w2_p0 + b_a0 + b), pw2a + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
                noc_async_read_barrier();
                cw2a.push_back(20);
            }

            if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
                const auto ho = TensorAccessor(hout_a, hout_addr, BF_PAGE);
                CircularBuffer chw(cb_hw);
                chw.wait_front(4);
                const uint32_t phw = chw.get_read_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    noc_async_write(phw + k * BF_PAGE, ho.get_noc_addr(h_p0 + k), BF_PAGE);
                }
            }

            cz.reserve_back(11);
            crb.reserve_back(1);
            noc_semaphore_wait_min(sem_zl, mt + 1u);
            cz.push_back(11);

            invalidate_l1_cache();
            const uint32_t t10_addr = cz.get_read_ptr() + 10u * BF_PAGE;
            const volatile tt_l1_ptr uint16_t* rq16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(t10_addr + 256u + s * 64u);
            uint16_t rq_loc[32];
            for (uint32_t t = 0; t < 32; t++) rq_loc[t] = rq16[t];
            broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(crb.get_write_ptr()), rq_loc);
            asm volatile("fence" ::: "memory");
            crb.push_back(1);

            if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
                noc_async_write_barrier();
                CircularBuffer(cb_hw).pop_front(4);
            }
        }
    } else {
        const auto nw = TensorAccessor(nw_a, nw_addr, BF_PAGE);
        const auto w1 = TensorAccessor(w1_a, w1_addr, B8_PAGE);
        const auto w2 = TensorAccessor(w2_a, w2_addr, B8_PAGE);
        const auto mx = TensorAccessor(mx_a, mx_addr, MX_PAGE);
        CircularBuffer cn(cb_n), cw1b(cb_w1b), cw2b(cb_w2b), cp1(cb_p1), cst(cb_st);
        const uint32_t zl_base = CircularBuffer(cb_zl).get_read_ptr();
        const uint32_t st_base = cst.get_write_ptr();
        const uint32_t ss_scratch = CircularBuffer(cb_rb_out).get_write_ptr();
        const uint32_t rp_base = CircularBuffer(cb_rp).get_write_ptr();

        // Read nw ONCE (stays resident across all MT tiles!)
        cn.reserve_back(4);
        const uint32_t pn = cn.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            noc_async_read(nw.get_noc_addr(4u * m + k), pn + k * BF_PAGE, BF_PAGE);
        }
#ifdef HC2_FUSE_AG4
        noc_async_read_barrier();
        cn.push_back(4);
#ifndef HC2_EDM_ISO3
        // Overlap W1b DRAM prefetch with mt=0 Ethernet RingAG4 on EDM cores!
        cw1b.reserve_back(20);
        const uint32_t pw1b = cw1b.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3u;
            noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
        }
#endif
#endif

        for (uint32_t mt = 0; mt < MT; mt++) {
#ifdef HC2_FUSE_AG4
            if constexpr (FUSE_INJ >= 1) {
                volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
                noc_semaphore_wait_min(sem_ag, mt + 1u);
                const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
                CircularBuffer co(cb_o);
                constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
                co.reserve_back(NO);
                const uint32_t po = co.get_write_ptr();
                const uint32_t om0 = mt * 80u + 4u * k_in_s;
                for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                    const uint32_t p_off = s_i * MT * 80u + om0;
                    const uint32_t dst_b = po + s_i * 4u * BF_PAGE;
                    for (uint32_t k = 0; k < 4; k++) {
                        const uint32_t kk = (k + s) & 3u;
                        noc_async_read(oo.get_noc_addr(p_off + kk), dst_b + kk * BF_PAGE, BF_PAGE);
                    }
                }
                noc_async_read_barrier();
                co.push_back(NO);
                if (mt == 0u) {
#ifdef HC2_EDM_ISO3
                    cw1b.reserve_back(20);
                    const uint32_t pw1b = cw1b.get_write_ptr();
                    for (uint32_t k = 0; k < 4; k++) {
                        const uint32_t b = (k + m) & 3u;
                        noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                    }
                    noc_async_read_barrier();
#endif
                    cw1b.push_back(20);
                }
            } else if (mt == 0u) {
#ifndef HC2_EDM_ISO3
                noc_async_read_barrier();
#else
                cw1b.reserve_back(20);
                const uint32_t pw1b = cw1b.get_write_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
                noc_async_read_barrier();
#endif
                cw1b.push_back(20);
            }

            if (mt == 0u) {
                cw2b.reserve_back(20);
                const uint32_t pw2b = cw2b.get_write_ptr();
                const uint32_t b_b0 = (m & 1u) ? 0u : 4u;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w2.get_noc_addr(w2_p0 + b_b0 + b), pw2b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
            }
#else
            if constexpr (FUSE_INJ >= 1) {
                const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
                CircularBuffer co(cb_o);
                constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
                co.reserve_back(NO);
                const uint32_t po = co.get_write_ptr();
                const uint32_t om0 = mt * 80u + 4u * k_in_s;
                for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                    const uint32_t p_off = s_i * MT * 80u + om0;
                    const uint32_t dst_b = po + s_i * 4u * BF_PAGE;
                    for (uint32_t k = 0; k < 4; k++) {
                        const uint32_t kk = (k + s) & 3u;
                        noc_async_read(oo.get_noc_addr(p_off + kk), dst_b + kk * BF_PAGE, BF_PAGE);
                    }
                }
                noc_async_read_barrier();
                if (mt == 0u) cn.push_back(4);
                co.push_back(NO);
            } else if (mt == 0u) {
                noc_async_read_barrier();
                cn.push_back(4);
            }

            if (mt == 0u) {
                cw1b.reserve_back(20);
                const uint32_t pw1b = cw1b.get_write_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w1.get_noc_addr(w1_p0 + 4u + b), pw1b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
                noc_async_read_barrier();
                cw1b.push_back(20);

                cw2b.reserve_back(20);
                const uint32_t pw2b = cw2b.get_write_ptr();
                const uint32_t b_b0 = (m & 1u) ? 0u : 4u;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t b = (k + m) & 3u;
                    noc_async_read(w2.get_noc_addr(w2_p0 + b_b0 + b), pw2b + b * 5u * B8_PAGE, 5u * B8_PAGE);
                }
            }
#endif

            // Stage Phase-1 partials to SR[s].cb_st[0..220]
            {
                cp1.wait_front(1);
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* ss_in = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cp1.get_read_ptr());
                volatile tt_l1_ptr uint16_t* ss_pk = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ss_scratch);
                for (uint32_t r = 0; r < 16; r++) {
                    ss_pk[r]      = ss_in[r * 16u];
                    ss_pk[16 + r] = ss_in[512u + r * 16u];
                }
                asm volatile("fence" ::: "memory");
                const uint32_t ss_tile = st_base + 220u * BF_PAGE;
                const uint32_t row_off = (k_in_s < 16u) ? (k_in_s * 32u) : (1024u + (k_in_s - 16u) * 32u);
                noc_async_write(ss_scratch,        get_noc_addr(rx, ry, ss_tile + row_off),        32);
                noc_async_write(ss_scratch + 32u,  get_noc_addr(rx, ry, ss_tile + 512u + row_off), 32);
                cp1.pop_front(1);

                cp1.wait_front(4);
                const uint32_t p_hi4 = cp1.get_read_ptr();
                for (uint32_t j = 0; j < 4; j++) {
                    noc_async_write(p_hi4 + j * BF_PAGE, get_noc_addr(rx, ry, st_base + ((6u + j) * 20u + k_in_s) * BF_PAGE), BF_PAGE);
                }
                cp1.pop_front(4);

                cp1.wait_front(1);
                noc_async_write(cp1.get_read_ptr(), get_noc_addr(rx, ry, st_base + (10u * 20u + k_in_s) * BF_PAGE), BF_PAGE);
                cp1.pop_front(1);

                cp1.wait_front(4);
                const uint32_t p_lo4 = cp1.get_read_ptr();
                for (uint32_t j = 0; j < 4; j++) {
                    noc_async_write(p_lo4 + j * BF_PAGE, get_noc_addr(rx, ry, st_base + (j * 20u + k_in_s) * BF_PAGE), BF_PAGE);
                }
                cp1.pop_front(4);

                cp1.wait_front(2);
                const uint32_t p_45 = cp1.get_read_ptr();
                for (uint32_t j = 0; j < 2; j++) {
                    noc_async_write(p_45 + j * BF_PAGE, get_noc_addr(rx, ry, st_base + ((4u + j) * 20u + k_in_s) * BF_PAGE), BF_PAGE);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
                noc_async_atomic_barrier();
                cp1.pop_front(2);
            }

            if (mt == 0u) {
                noc_async_read_barrier();
                cw2b.push_back(20);
            }

            if constexpr (COMBINE == 1) {
                const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
                volatile tt_l1_ptr uint32_t* sem_zl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
                noc_semaphore_wait_min(sem_zl, mt + 1u);
                invalidate_l1_cache();
                CircularBuffer cinj(cb_inj);
                const volatile tt_l1_ptr uint16_t* v16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(zl_base + 10u * BF_PAGE);
                cinj.reserve_back(1);
                const uint32_t pinj = cinj.get_write_ptr();
                uint16_t v_loc[32];
                for (uint32_t t = 0; t < 32; t++) v_loc[t] = v16[t * 4u + s];
                broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(pinj), v_loc);
                asm volatile("fence" ::: "memory");
                const uint32_t ib_p0 = (s * MT + mt) * 80u + 4u * k_in_s;
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(pinj, ib.get_noc_addr(ib_p0 + i), BF_PAGE);
                }
                noc_async_write_barrier();
                cinj.push_back(1);
                cinj.pop_front(1);
            }

            CircularBuffer crp(cb_rp);
            if (m >= 20u) {
                CircularBuffer cp2(cb_p2);
                cp2.wait_front(4);
                const uint32_t ps = cp2.get_read_ptr();
                const uint32_t slot = 4u * (s - 1u);
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(ps + i * BF_PAGE, get_noc_addr(cx, cy, rp_base + (slot + i) * BF_PAGE), BF_PAGE);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(2)), 1);
                noc_async_atomic_barrier();
                cp2.pop_front(4);
            } else {
                crp.reserve_back(12);
                volatile tt_l1_ptr uint32_t* sem_rp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
                noc_semaphore_wait_min(sem_rp, (mt + 1u) * 3u);
                crp.push_back(12);
                CircularBuffer cm(cb_mix);
                cm.wait_front(4);
                const uint32_t ms = cm.get_read_ptr();
                const uint32_t mx_p0 = mt * 80u + 4u * m;
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(ms + i * MX_PAGE, mx.get_noc_addr(mx_p0 + i), MX_PAGE);
                }
                noc_async_write_barrier();
                cm.pop_front(4);
            }
        }
    }
#endif
}
