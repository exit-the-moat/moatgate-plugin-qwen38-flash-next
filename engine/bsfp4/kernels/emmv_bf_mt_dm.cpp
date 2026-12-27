// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// emmv_bf_mt_dm.cpp (v2): Multi-Tile Single-Copy Native BF4/BF8 ExpertMMV Dataflow (MT=2,3,4,8; M=64..256).
// v2 optimizations:
//   1. Exact monotonic weighted Phase-1 job partition (w = 4 + popcnt(tile_mask[u])):
//      eliminates hot-expert core stragglers while guaranteeing u_cnt <= 13 < 16!
//   2. Dynamic greedy Phase-2 block packing (BU_U_MAX=8, MAX_SLOTS_BLK=16):
//      packs ~6-8 experts per DRAM W_dn burst & NOC_1 multicast even at MT=4/8 (3x fewer barriers at MT=8!).
//   3. Full-job double-buffered cb_w1 + sparse active-tile bitmask + 32 KB cb_meta.
//
// CTAs: [ROLE, M_ROWS, KK, EP_N, WTB_DN, PT_DN, HAS_SH, A_BF8, NC_P1, MID_BF8]
//       + TensorAccessorArgs(A, w_gu, w_dn, ids, wt, cxy, mid_w, sh, out)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifdef EMMV_ZONES
#define EZ(n) DeviceZoneScopedN(n)
#else
#define EZ(n)
#endif

constexpr uint32_t cb_a    = 0;
constexpr uint32_t cb_w1   = 1;
constexpr uint32_t cb_w2   = 2;
constexpr uint32_t cb_wm1  = 3;
constexpr uint32_t cb_mid1 = 5;
constexpr uint32_t cb_mid2 = 6;
constexpr uint32_t cb_sh   = 7;
constexpr uint32_t cb_ctl  = 8;
constexpr uint32_t cb_meta = 9;
constexpr uint32_t cb_out  = 16;

constexpr uint32_t SEM_RDY     = 0;
constexpr uint32_t SEM_A_VAL   = 1;
constexpr uint32_t SEM_P1_DONE = 2;
constexpr uint32_t SEM_MID_V0  = 3;
constexpr uint32_t SEM_MID_V1  = 4;
constexpr uint32_t SEM_MID_C0  = 5;
constexpr uint32_t SEM_MID_C1  = 6;
constexpr uint32_t SEM_P2_GO   = 7;
#ifdef EMMV_MT_DUAL_NOC
constexpr uint32_t SEM_W1_REQ  = 8;
constexpr uint32_t SEM_W1_DONE = 9;
constexpr uint32_t SEM_W2_REQ  = 10;
constexpr uint32_t SEM_W2_DONE = 11;
constexpr uint32_t SEM_W1_DST0 = 12;
constexpr uint32_t SEM_W1_DST1 = 13;
constexpr uint32_t SEM_W2_DST0 = 14;
constexpr uint32_t SEM_W2_DST1 = 15;
#endif

static inline uint32_t popcnt8(uint32_t x) {
    x = (x & 0x55u) + ((x >> 1) & 0x55u);
    x = (x & 0x33u) + ((x >> 2) & 0x33u);
    return (x + (x >> 4)) & 0x0Fu;
}

void kernel_main() {
    // Restore default atomic return scratch address on write_at_cmd_buf (both NOC_0 and NOC_1):
    // prior work-stealing kernels (e.g. pfg_gu_bf_ws2_dm.cpp) call noc_fast_atomic_increment<..., true>
    // without restoring NOC_RET_ADDR_LO, which would otherwise make noc_semaphore_inc write 4B INCR_GET
    // readbacks into live CB L1 memory!
    while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);

    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t M_ROWS  = get_compile_time_arg_val(1);
    constexpr uint32_t KK      = get_compile_time_arg_val(2);
    constexpr uint32_t EP_N    = get_compile_time_arg_val(3);
    constexpr uint32_t WTB_DN  = get_compile_time_arg_val(4);
    constexpr uint32_t PT_DN   = get_compile_time_arg_val(5);
    constexpr uint32_t HAS_SH  = get_compile_time_arg_val(6);
    constexpr uint32_t A_BF8   = get_compile_time_arg_val(7);
    constexpr uint32_t NC_P1   = get_compile_time_arg_val(8);
    constexpr uint32_t MID_BF8 = get_compile_time_arg_val(9);

#ifndef EMMV_NP_GU
#define EMMV_NP_GU 4u
#endif
#ifndef EMMV_IT_DN
#define EMMV_IT_DN 4u
#endif
#ifndef EMMV_BU_U_MAX
#define EMMV_BU_U_MAX 8u
#endif
#ifndef EMMV_MAX_SLOTS_BLK
#define EMMV_MAX_SLOTS_BLK 16u
#endif
#ifndef EMMV_KT_GU
#define EMMV_KT_GU 80u
#endif
#ifndef EMMV_HT_DN
#define EMMV_HT_DN 80u
#endif
#ifndef EMMV_E_ROUTED
#define EMMV_E_ROUTED 512u
#endif
#ifndef EMMV_MT
#define EMMV_MT 4u
#endif
    constexpr uint32_t MT            = EMMV_MT;
    constexpr uint32_t KT_GU         = EMMV_KT_GU;
    constexpr uint32_t NP_GU         = EMMV_NP_GU;
    constexpr uint32_t PAIR_T        = 2u * KT_GU;
    constexpr uint32_t PG_GU         = PAIR_T / 8u;
    constexpr uint32_t PGB_GU        = 8u * 576u;
    constexpr uint32_t IT_DN         = EMMV_IT_DN;
    constexpr uint32_t HT_DN         = EMMV_HT_DN;
    constexpr uint32_t PG_DN         = IT_DN / PT_DN;
    constexpr uint32_t PGB_DN        = PT_DN * WTB_DN;
    constexpr uint32_t TB_A          = A_BF8 ? 1088u : 2048u;
    constexpr uint32_t TB_MID        = MID_BF8 ? 1088u : 2048u;
    constexpr uint32_t TB_BF16       = 2048u;
    constexpr uint32_t E_TOT         = EMMV_E_ROUTED;
    constexpr uint32_t E_ARR         = ((EMMV_E_ROUTED + 2u + 1u) & ~1u);
    constexpr uint32_t EP_MASK       = EP_N - 1u;
    constexpr uint32_t EP_SH         = (EP_N == 4u) ? 2u : ((EP_N == 2u) ? 1u : 0u);
    constexpr uint32_t BU_U_MAX      = EMMV_BU_U_MAX;
    constexpr uint32_t MAX_SLOTS_BLK = EMMV_MAX_SLOTS_BLK;
    constexpr uint32_t BU_IT_W       = BU_U_MAX * IT_DN;
    constexpr uint32_t BU_IT_MID     = MAX_SLOTS_BLK * IT_DN;

    constexpr auto a_a   = TensorAccessorArgs<10>();
    constexpr auto wgu_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto wdn_a = TensorAccessorArgs<wgu_a.next_compile_time_args_offset()>();
    constexpr auto ids_a = TensorAccessorArgs<wdn_a.next_compile_time_args_offset()>();
    constexpr auto wt_a  = TensorAccessorArgs<ids_a.next_compile_time_args_offset()>();
    constexpr auto cxy_a = TensorAccessorArgs<wt_a.next_compile_time_args_offset()>();
    constexpr auto mid_a = TensorAccessorArgs<cxy_a.next_compile_time_args_offset()>();
    constexpr auto sh_a  = TensorAccessorArgs<mid_a.next_compile_time_args_offset()>();
    constexpr auto out_a = TensorAccessorArgs<sh_a.next_compile_time_args_offset()>();

    const uint32_t a_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t wgu_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t wdn_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t ids_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t wt_addr   = get_common_arg_val<uint32_t>(4);
    const uint32_t cxy_addr  = get_common_arg_val<uint32_t>(5);
    const uint32_t mid_addr  = get_common_arg_val<uint32_t>(6);
    const uint32_t sh_addr   = get_common_arg_val<uint32_t>(7);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(8);
    const uint32_t ids_bytes = get_common_arg_val<uint32_t>(9);
    const uint32_t p1_x0     = get_common_arg_val<uint32_t>(10);
    const uint32_t p1_y0     = get_common_arg_val<uint32_t>(11);

    const uint32_t me       = get_arg_val<uint32_t>(0);
    const uint32_t is_p2    = get_arg_val<uint32_t>(1);
    const uint32_t ht       = get_arg_val<uint32_t>(2);
    const uint32_t is_a_ldr = get_arg_val<uint32_t>(3);
    const uint32_t is_m_ldr = get_arg_val<uint32_t>(8);
    const uint32_t m_lx     = get_arg_val<uint32_t>(9);
    const uint32_t m_ly     = get_arg_val<uint32_t>(10);
    const uint32_t m_fol    = get_arg_val<uint32_t>(11);

    // Disjoint 32 KB L1 scratch layout inside cb_meta
    const uint32_t meta_base = get_write_ptr(cb_meta);
    const uint32_t cxy_l1    = meta_base + (ROLE == 0 ? 0u     : 23040u);
    const uint32_t ids_l1    = meta_base + (ROLE == 0 ? 512u   : 23552u);
    const uint32_t wt_l1     = meta_base + 5632u;
    uint16_t* ue_arr         = reinterpret_cast<uint16_t*>(meta_base + (ROLE == 0 ? 10816u : 28672u));
    uint16_t* e2u_arr        = reinterpret_cast<uint16_t*>(meta_base + (ROLE == 0 ? 11904u : 29760u));
    uint8_t*  tile_mask      = reinterpret_cast<uint8_t*>(meta_base  + (ROLE == 0 ? 12992u : 30848u));
    uint16_t* mid_off        = reinterpret_cast<uint16_t*>(meta_base + (ROLE == 0 ? 13568u : 31424u));
    uint16_t* uw_loc         = reinterpret_cast<uint16_t*>(meta_base + 14656u);

    uint32_t U = 0;
    {
        EZ("META");
        const auto idsT = TensorAccessor(ids_a, ids_addr, ids_bytes);
        noc_async_read(idsT.get_noc_addr(0), ids_l1, ids_bytes);
        if constexpr (EP_N > 1) {
            const auto cxyT = TensorAccessor(cxy_a, cxy_addr, 512u);
            noc_async_read(cxyT.get_noc_addr(0), cxy_l1, 512u);
        }
        if constexpr (ROLE == 0) {
            const auto wtT = TensorAccessor(wt_a, wt_addr, ids_bytes);
            noc_async_read(wtT.get_noc_addr(0), wt_l1, ids_bytes);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        uint32_t* e2u32 = reinterpret_cast<uint32_t*>(e2u_arr);
        for (uint32_t i = 0; i < E_ARR / 2u; i++) e2u32[i] = 0xFFFFFFFFu;
        asm volatile("fence" ::: "memory");

        const uint32_t my_card = (EP_N > 1) ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cxy_l1)[127] : 0u;
        const volatile tt_l1_ptr uint16_t* ids_p = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ids_l1);

        for (uint32_t t = 0; t < M_ROWS; t++) {
            const uint32_t rb = t * KK;
            const uint8_t tbit = static_cast<uint8_t>(1u << (t >> 5));
            for (uint32_t k = 0; k < KK; k++) {
                const uint32_t e = ids_p[rb + k];
                if (e >= E_TOT) continue;
                if constexpr (EP_N > 1) {
                    if ((e & EP_MASK) != my_card) continue;
                }
                uint32_t u = e2u_arr[e];
                if (u == 0xFFFFu) {
                    u = U++;
                    e2u_arr[e] = static_cast<uint16_t>(u);
                    ue_arr[u]  = static_cast<uint16_t>(e);
                    tile_mask[u] = tbit;
                } else {
                    tile_mask[u] |= tbit;
                }
            }
        }
        uint16_t m_acc = 0u;
        for (uint32_t u = 0; u < U; u++) {
            mid_off[u] = m_acc;
            m_acc += static_cast<uint16_t>(popcnt8(tile_mask[u]));
        }
        mid_off[U] = m_acc;
    }

    // Exact monotonic weighted Phase-1 partition: job weight wj = 4 + popcnt(tile_mask[u])
    // Guarantees: (1) zero gaps/duplicates, (2) contiguous [j0_p1, j0_p1+nj_p1), (3) u_cnt <= 13 < 16!
    // Under EMMV_MT_FAST: A_MCAST leaders (me >= NC_P1 - 2) get 50% capacity (1 vs 2) to eliminate P1 straggler!
    const uint32_t njobs_tot = U * NP_GU;
    uint32_t j0_p1 = 0u;
    uint32_t nj_p1 = 0u;
    if (U > 0) {
        const uint32_t W_tot = (4u * U + static_cast<uint32_t>(mid_off[U])) * NP_GU;
#ifdef EMMV_MT_FAST
        constexpr uint32_t N_NORM  = NC_P1 - 2u;
        constexpr uint32_t CAP_TOT = 2u * NC_P1 - 2u;
        const uint32_t cap_lo = (me < N_NORM) ? (2u * me) : (2u * N_NORM + (me - N_NORM));
        const uint32_t cap_hi = cap_lo + ((me < N_NORM) ? 2u : 1u);
        const uint32_t lo_t   = cap_lo * W_tot;
        const uint32_t hi_t   = cap_hi * W_tot;
        uint32_t acc = 0u;
        for (uint32_t u = 0; u < U; u++) {
            const uint32_t wj = 4u + static_cast<uint32_t>(mid_off[u + 1u] - mid_off[u]);
            const uint32_t j_base = u * NP_GU;
            for (uint32_t np = 0; np < NP_GU; np++) {
                const uint32_t cur = acc * CAP_TOT;
                if (cur >= lo_t && cur < hi_t) {
                    if (nj_p1 == 0u) j0_p1 = j_base + np;
                    nj_p1++;
                }
                acc += wj;
            }
        }
#else
        const uint32_t lo_t  = me * W_tot;
        const uint32_t hi_t  = (me + 1u) * W_tot;
        uint32_t acc = 0u;
        for (uint32_t u = 0; u < U; u++) {
            const uint32_t wj = 4u + static_cast<uint32_t>(mid_off[u + 1u] - mid_off[u]);
            const uint32_t j_base = u * NP_GU;
            for (uint32_t np = 0; np < NP_GU; np++) {
                const uint32_t cur = acc * NC_P1;
                if (cur >= lo_t && cur < hi_t) {
                    if (nj_p1 == 0u) j0_p1 = j_base + np;
                    nj_p1++;
                }
                acc += wj;
            }
        }
#endif
    }

    if constexpr (ROLE == 0) {
        uint32_t u_lo = 0u;
        if (nj_p1 > 0) {
            u_lo = j0_p1 / NP_GU;
            const uint32_t u_hi  = (j0_p1 + nj_p1 - 1u) / NP_GU;
            const uint32_t u_cnt = u_hi - u_lo + 1u;
            uint32_t* zp = reinterpret_cast<uint32_t*>(uw_loc);
            const uint32_t z_words = (u_cnt * M_ROWS) >> 1;
            for (uint32_t i = 0; i < z_words; i++) zp[i] = 0u;

            const volatile tt_l1_ptr uint16_t* ids_p = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ids_l1);
            const volatile tt_l1_ptr uint16_t* wt_p  = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(wt_l1);
            for (uint32_t t = 0; t < M_ROWS; t++) {
                const uint32_t rb = t * KK;
                for (uint32_t k = 0; k < KK; k++) {
                    const uint32_t e = ids_p[rb + k];
                    if (e >= E_TOT) continue;
                    const uint32_t u = e2u_arr[e];
                    if (u >= u_lo && u <= u_hi) {
                        uw_loc[(u - u_lo) * M_ROWS + t] = wt_p[rb + k];
                    }
                }
            }
        }

        // Push cb_ctl: word 0 = packed (nj_p1, U, is_p2), word 1 = j0_p1, words 2.. = packed 32-bit tile_mask words
        CircularBuffer cctl(cb_ctl);
        cctl.reserve_back(1);
        volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr());
        cp[0] = (nj_p1 & 0xFFFu) | ((U & 0xFFFu) << 12) | ((is_p2 & 1u) << 24);
        cp[1] = j0_p1;
        const uint32_t n_mw = (U + 3u) >> 2;
        for (uint32_t w = 0; w < n_mw; w++) {
            const uint32_t b = w << 2;
            uint32_t v = static_cast<uint32_t>(tile_mask[b]);
            if (b + 1u < U) v |= static_cast<uint32_t>(tile_mask[b + 1u]) << 8;
            if (b + 2u < U) v |= static_cast<uint32_t>(tile_mask[b + 2u]) << 16;
            if (b + 3u < U) v |= static_cast<uint32_t>(tile_mask[b + 3u]) << 24;
            cp[2u + w] = v;
        }
        asm volatile("fence" ::: "memory");
        cctl.push_back(1);

        const uint32_t sem_rdy_l1  = get_semaphore(SEM_RDY);
        const uint32_t sem_aval_l1 = get_semaphore(SEM_A_VAL);
        const uint32_t sem_p1_l1   = get_semaphore(SEM_P1_DONE);
        const uint32_t sem_p2go_l1 = get_semaphore(SEM_P2_GO);
        volatile tt_l1_ptr uint32_t* rdy_ptr  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rdy_l1);
        volatile tt_l1_ptr uint32_t* aval_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_aval_l1);
        volatile tt_l1_ptr uint32_t* p1_ptr   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p1_l1);
        volatile tt_l1_ptr uint32_t* val_src  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_base + 10752u);
#ifdef EMMV_MT_DUAL_NOC
        volatile tt_l1_ptr uint32_t* w1_req_ptr  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W1_REQ));
        volatile tt_l1_ptr uint32_t* w1_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W1_DONE));
        volatile tt_l1_ptr uint32_t* w2_req_ptr  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W2_REQ));
        volatile tt_l1_ptr uint32_t* w2_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W2_DONE));
        volatile tt_l1_ptr uint32_t* w1_dst_ptr[2] = {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W1_DST0)),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W1_DST1)),
        };
        volatile tt_l1_ptr uint32_t* w2_dst_ptr[2] = {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W2_DST0)),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W2_DST1)),
        };
        constexpr uint32_t PG_GU_HALF = PG_GU / 2u;
#endif

        const auto wguT = TensorAccessor(wgu_a, wgu_addr, PGB_GU);
        CircularBuffer cw1(cb_w1), cwm(cb_wm1);

        // =====================================================================
        // A_MCAST (2 leaders, 3 physical rects, chunked per-mt half = 43.5 KB)
        // =====================================================================
        if (U > 0) {
            EZ("A_MCAST");
            CircularBuffer ca(cb_a);
            ca.reserve_back(MT * KT_GU);
            const uint32_t a_l1 = ca.get_write_ptr();
            const uint32_t a_ldr0_x = get_common_arg_val<uint32_t>(32);
            const uint32_t a_ldr0_y = get_common_arg_val<uint32_t>(33);
            const uint32_t a_ldr1_x = get_common_arg_val<uint32_t>(34);
            const uint32_t a_ldr1_y = get_common_arg_val<uint32_t>(35);
            const uint32_t n_rects  = get_common_arg_val<uint32_t>(36);

            if (is_a_ldr > 0u) {
                const auto aT = TensorAccessor(a_a, a_addr, TB_A);
                constexpr uint32_t HALF_KT = KT_GU / 2u;
                const uint32_t kt0 = (is_a_ldr == 1u) ? 0u : HALF_KT;
                for (uint32_t mt = 0; mt < MT; mt++) {
                    const uint32_t row_t = mt * KT_GU + kt0;
                    const uint32_t dst_b = a_l1 + row_t * TB_A;
                    for (uint32_t k = 0; k < HALF_KT; k++) {
                        noc_async_read(aT.get_noc_addr(row_t + k), dst_b + k * TB_A, TB_A);
                    }
                }
                noc_async_read_barrier();
                noc_semaphore_wait(rdy_ptr, NC_P1 - 2u);
                noc_semaphore_set(rdy_ptr, 0);
                for (uint32_t mt = 0; mt < MT; mt++) {
                    const uint32_t half_base = a_l1 + (mt * KT_GU + kt0) * TB_A;
                    for (uint32_t ri = 0; ri < n_rects; ri++) {
                        const uint32_t b   = 37u + ri * 5u;
                        const uint32_t rx0 = get_common_arg_val<uint32_t>(b + 0u);
                        const uint32_t ry0 = get_common_arg_val<uint32_t>(b + 1u);
                        const uint32_t rx1 = get_common_arg_val<uint32_t>(b + 2u);
                        const uint32_t ry1 = get_common_arg_val<uint32_t>(b + 3u);
                        const uint32_t rn  = get_common_arg_val<uint32_t>(b + 4u);
                        const uint32_t nd  = (ri == 0u) ? (rn - 1u) : rn;
                        noc_async_write_multicast(half_base, get_noc_multicast_addr(rx0, ry0, rx1, ry1, half_base), HALF_KT * TB_A, nd);
                    }
                }
                noc_async_write_barrier();
                if (is_a_ldr == 2u) {
                    noc_semaphore_inc(get_noc_addr(a_ldr0_x, a_ldr0_y, sem_aval_l1), 1u);
                    noc_semaphore_wait(aval_ptr, 1u);
                    noc_semaphore_set(aval_ptr, 0);
                } else {
                    noc_semaphore_wait(aval_ptr, 1u);
                    noc_semaphore_set(aval_ptr, 0);
                    *val_src = 1u;
                    asm volatile("fence" ::: "memory");
                    for (uint32_t ri = 0; ri < n_rects; ri++) {
                        const uint32_t b   = 37u + ri * 5u;
                        const uint32_t rx0 = get_common_arg_val<uint32_t>(b + 0u);
                        const uint32_t ry0 = get_common_arg_val<uint32_t>(b + 1u);
                        const uint32_t rx1 = get_common_arg_val<uint32_t>(b + 2u);
                        const uint32_t ry1 = get_common_arg_val<uint32_t>(b + 3u);
                        const uint32_t rn  = get_common_arg_val<uint32_t>(b + 4u);
                        const uint32_t nd  = (ri == 0u) ? (rn - 1u) : rn;
                        noc_semaphore_set_multicast(meta_base + 10752u, get_noc_multicast_addr(rx0, ry0, rx1, ry1, sem_aval_l1), nd);
                    }
                    noc_async_write_barrier();
                }
            } else {
                noc_semaphore_inc(get_noc_addr(a_ldr0_x, a_ldr0_y, sem_rdy_l1), 1);
                noc_semaphore_inc(get_noc_addr(a_ldr1_x, a_ldr1_y, sem_rdy_l1), 1);
                if (nj_p1 > 0) {
                    const uint32_t u0  = j0_p1 / NP_GU;
                    const uint32_t np0 = j0_p1 - u0 * NP_GU;
                    const uint32_t e0  = ue_arr[u0] >> EP_SH;
                    const uint32_t pg_base0 = (e0 * NP_GU + np0) * PG_GU;
                    cw1.reserve_back(PAIR_T);
                    const uint32_t dst0 = cw1.get_write_ptr();
#ifdef EMMV_MT_DUAL_NOC
                    *w1_dst_ptr[0] = dst0;
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set(w1_req_ptr, 1u);
                    const uint32_t pg_r0 = (me * 3u) % PG_GU;
                    for (uint32_t i = 0; i < PG_GU_HALF; i++) {
                        const uint32_t pg = (i + pg_r0 < PG_GU) ? (i + pg_r0) : (i + pg_r0 - PG_GU);
                        noc_async_read(wguT.get_noc_addr(pg_base0 + pg), dst0 + pg * PGB_GU, PGB_GU);
                    }
#elif defined(EMMV_MT_FAST)
                    const uint32_t pg_r0 = (me * 3u) % PG_GU;
                    for (uint32_t i = 0; i < PG_GU; i++) {
                        const uint32_t pg = (i + pg_r0 < PG_GU) ? (i + pg_r0) : (i + pg_r0 - PG_GU);
                        noc_async_read(wguT.get_noc_addr(pg_base0 + pg), dst0 + pg * PGB_GU, PGB_GU);
                    }
#else
                    for (uint32_t pg = 0; pg < PG_GU; pg++) {
                        noc_async_read(wguT.get_noc_addr(pg_base0 + pg), dst0 + pg * PGB_GU, PGB_GU);
                    }
#endif
                }
                noc_semaphore_wait(aval_ptr, 1u);
                noc_semaphore_set(aval_ptr, 0);
            }

            if (nj_p1 > 0) {
                ca.push_back(MT * KT_GU);
            }
        }

        // =====================================================================
        // PHASE 1: Full-job double-buffered w_gu prefetch + active-mt cwm push
        // =====================================================================
        if (nj_p1 > 0) {
            EZ("P1_GU");
#if defined(EMMV_MT_FAST) || defined(EMMV_MT_DUAL_NOC)
            const uint32_t pg_r = (me * 3u) % PG_GU;
#endif
            if (is_a_ldr > 0u) {
                const uint32_t u0  = j0_p1 / NP_GU;
                const uint32_t np0 = j0_p1 - u0 * NP_GU;
                const uint32_t e0  = ue_arr[u0] >> EP_SH;
                const uint32_t pg_base0 = (e0 * NP_GU + np0) * PG_GU;
                cw1.reserve_back(PAIR_T);
                const uint32_t dst0 = cw1.get_write_ptr();
#ifdef EMMV_MT_DUAL_NOC
                *w1_dst_ptr[0] = dst0;
                asm volatile("fence" ::: "memory");
                noc_semaphore_set(w1_req_ptr, 1u);
                for (uint32_t i = 0; i < PG_GU_HALF; i++) {
                    const uint32_t pg = (i + pg_r < PG_GU) ? (i + pg_r) : (i + pg_r - PG_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base0 + pg), dst0 + pg * PGB_GU, PGB_GU);
                }
#elif defined(EMMV_MT_FAST)
                for (uint32_t i = 0; i < PG_GU; i++) {
                    const uint32_t pg = (i + pg_r < PG_GU) ? (i + pg_r) : (i + pg_r - PG_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base0 + pg), dst0 + pg * PGB_GU, PGB_GU);
                }
#else
                for (uint32_t pg = 0; pg < PG_GU; pg++) {
                    noc_async_read(wguT.get_noc_addr(pg_base0 + pg), dst0 + pg * PGB_GU, PGB_GU);
                }
#endif
            }
            for (uint32_t ji = 0; ji < nj_p1; ji++) {
                noc_async_read_barrier();
#ifdef EMMV_MT_DUAL_NOC
                noc_semaphore_wait_min(w1_done_ptr, ji + 1u);
#endif
                cw1.push_back(PAIR_T);

                if (ji + 1u < nj_p1) {
                    const uint32_t nj  = j0_p1 + ji + 1u;
                    const uint32_t nu  = nj / NP_GU;
                    const uint32_t nnp = nj - nu * NP_GU;
                    const uint32_t ne  = ue_arr[nu] >> EP_SH;
                    const uint32_t pg_base_n = (ne * NP_GU + nnp) * PG_GU;
                    cw1.reserve_back(PAIR_T);
                    const uint32_t dst_n = cw1.get_write_ptr();
#ifdef EMMV_MT_DUAL_NOC
                    *w1_dst_ptr[(ji + 1u) & 1u] = dst_n;
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set(w1_req_ptr, ji + 2u);
                    for (uint32_t i = 0; i < PG_GU_HALF; i++) {
                        const uint32_t pg = (i + pg_r < PG_GU) ? (i + pg_r) : (i + pg_r - PG_GU);
                        noc_async_read(wguT.get_noc_addr(pg_base_n + pg), dst_n + pg * PGB_GU, PGB_GU);
                    }
#elif defined(EMMV_MT_FAST)
                    for (uint32_t i = 0; i < PG_GU; i++) {
                        const uint32_t pg = (i + pg_r < PG_GU) ? (i + pg_r) : (i + pg_r - PG_GU);
                        noc_async_read(wguT.get_noc_addr(pg_base_n + pg), dst_n + pg * PGB_GU, PGB_GU);
                    }
#else
                    for (uint32_t pg = 0; pg < PG_GU; pg++) {
                        noc_async_read(wguT.get_noc_addr(pg_base_n + pg), dst_n + pg * PGB_GU, PGB_GU);
                    }
#endif
                }

                const uint32_t u    = (j0_p1 + ji) / NP_GU;
                const uint32_t mask = tile_mask[u];
                const uint16_t* u_row = uw_loc + (u - u_lo) * M_ROWS;
                for (uint32_t mt = 0; mt < MT; mt++) {
                    if (!((mask >> mt) & 1u)) continue;
                    cwm.reserve_back(1);
                    volatile tt_l1_ptr uint16_t* tw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cwm.get_write_ptr());
                    const uint16_t* src_w = u_row + mt * 32u;
                    for (uint32_t r = 0; r < 16u; r++) {
                        const uint16_t w0 = src_w[r];
                        const uint16_t w1 = src_w[r + 16u];
                        tw[r * 16u]        = w0;
                        tw[256u + r * 16u] = w0;
                        tw[512u + r * 16u] = w1;
                        tw[768u + r * 16u] = w1;
                    }
                    asm volatile("fence" ::: "memory");
                    cwm.push_back(1);
                }
            }
#ifdef EMMV_MT_DUAL_NOC
            // Both ROLE 0 and ROLE 1 are completely done with Phase 1 handshake; reset for next trace replay!
            noc_semaphore_set(w1_req_ptr, 0u);
            noc_semaphore_set(w1_done_ptr, 0u);
#endif
        }

        // Phase-1 -> Phase-2 global barrier on me==0
        if (U > 0 && me == 0) {
            EZ("P1_BAR");
            noc_semaphore_wait(p1_ptr, NC_P1);
            noc_semaphore_set(p1_ptr, 0);
            for (uint32_t l = 0; l < 10u; l++) {
                const uint32_t lx = get_common_arg_val<uint32_t>(12u + 2u * l);
                const uint32_t ly = get_common_arg_val<uint32_t>(13u + 2u * l);
                noc_semaphore_inc(get_noc_addr(lx, ly, sem_p2go_l1), 1);
            }
            noc_async_atomic_barrier();
        }

        // =====================================================================
        // PHASE 2 (80 cores): Dynamic greedy W_dn bursts (<=BU_U_MAX, <=MAX_SLOTS_BLK)
        // =====================================================================
        if (is_p2 && U > 0) {
            EZ("P2_WDN");
            const auto wdnT = TensorAccessor(wdn_a, wdn_addr, PGB_DN);
            CircularBuffer cw2(cb_w2);
            uint32_t u0 = 0u;
#ifdef EMMV_MT_DUAL_NOC
            uint32_t bi_seq = 0u;
            const bool split_p2 = (is_m_ldr == 0u);
#endif
            while (u0 < U) {
                uint32_t cnt = 0u;
                uint32_t n_act = 0u;
                while (u0 + cnt < U && cnt < BU_U_MAX) {
                    const uint32_t pc = static_cast<uint32_t>(mid_off[u0 + cnt + 1u] - mid_off[u0 + cnt]);
                    if (cnt > 0u && n_act + pc > MAX_SLOTS_BLK) break;
                    n_act += pc;
                    cnt++;
                }
                cw2.reserve_back(BU_IT_W);
                const uint32_t dst = cw2.get_write_ptr();
                const uint32_t rot = ht % cnt;
#ifdef EMMV_MT_DUAL_NOC
                const bool do_split = split_p2 && (cnt > 1u);
                const uint32_t cnt_r0 = do_split ? ((cnt + 1u) >> 1) : cnt;
                if (do_split) {
                    bi_seq++;
                    *w2_dst_ptr[bi_seq & 1u] = dst;
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set(w2_req_ptr, bi_seq);
                }
                for (uint32_t idx = 0; idx < cnt_r0; idx++) {
                    const uint32_t b = (idx + rot < cnt) ? (idx + rot) : (idx + rot - cnt);
                    const uint32_t e_loc = ue_arr[u0 + b] >> EP_SH;
                    const uint32_t pg_base = (e_loc * HT_DN + ht) * PG_DN;
                    const uint32_t b_dst = dst + b * IT_DN * WTB_DN;
                    for (uint32_t pg = 0; pg < PG_DN; pg++) {
                        noc_async_read(wdnT.get_noc_addr(pg_base + pg), b_dst + pg * PGB_DN, PGB_DN);
                    }
                }
                noc_async_read_barrier();
                if (do_split) {
                    noc_semaphore_wait_min(w2_done_ptr, bi_seq);
                }
#else
                for (uint32_t idx = 0; idx < cnt; idx++) {
                    const uint32_t b = (idx + rot < cnt) ? (idx + rot) : (idx + rot - cnt);
                    const uint32_t e_loc = ue_arr[u0 + b] >> EP_SH;
                    const uint32_t pg_base = (e_loc * HT_DN + ht) * PG_DN;
                    const uint32_t b_dst = dst + b * IT_DN * WTB_DN;
                    for (uint32_t pg = 0; pg < PG_DN; pg++) {
                        noc_async_read(wdnT.get_noc_addr(pg_base + pg), b_dst + pg * PGB_DN, PGB_DN);
                    }
                }
                noc_async_read_barrier();
#endif
                cw2.push_back(BU_IT_W);
                u0 += cnt;
            }
#ifdef EMMV_MT_DUAL_NOC
            if (bi_seq > 0u) {
                noc_semaphore_set(w2_req_ptr, 0u);
                noc_semaphore_set(w2_done_ptr, 0u);
            }
#endif
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else {
        // =====================================================================
        // ROLE 1 (BRISC, NOC_1): Compact P1_MIDW -> Dynamic Greedy P2_MID -> P2_OUT
        // =====================================================================
#ifdef EMMV_MT_FAST
        // Hide HAS_SH==1 read on NOC_1 during ROLE 0 A_MCAST (when ROLE 1 would otherwise sit idle!)
        if (is_p2) {
            if constexpr (HAS_SH == 1) {
                const auto shT = TensorAccessor(sh_a, sh_addr, TB_BF16);
                CircularBuffer csh(cb_sh);
                csh.reserve_back(MT);
                const uint32_t sh_base = csh.get_write_ptr();
                for (uint32_t mt = 0; mt < MT; mt++) {
                    noc_async_read(shT.get_noc_addr(mt * HT_DN + ht), sh_base + mt * TB_BF16, TB_BF16);
                }
                noc_async_read_barrier();
                csh.push_back(MT);
            }
        }
#endif
        if (nj_p1 > 0) {
            EZ("P1_MIDW");
            const auto midT = TensorAccessor(mid_a, mid_addr, TB_MID);
            CircularBuffer cm1(cb_mid1);
#ifdef EMMV_MT_DUAL_NOC
            // Dual-NoC P1_GU helper (NOC_1 reads upper half of PG_GU pages in parallel with ROLE 0 NOC_0!)
            // + async-pipelined P1_MIDW across 8-slot cb_mid1!
            volatile tt_l1_ptr uint32_t* w1_req_ptr  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W1_REQ));
            volatile tt_l1_ptr uint32_t* w1_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W1_DONE));
            volatile tt_l1_ptr uint32_t* w1_dst_ptr[2] = {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W1_DST0)),
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W1_DST1)),
            };
            constexpr uint32_t PG_GU_HALF = PG_GU / 2u;
            const auto wguT = TensorAccessor(wgu_a, wgu_addr, PGB_GU);
            const uint32_t pg_r = (me * 3u) % PG_GU;

            // Job 0 NOC_1 half
            {
                noc_semaphore_wait_min(w1_req_ptr, 1u);
                const uint32_t dst0 = *w1_dst_ptr[0];
                const uint32_t u0  = j0_p1 / NP_GU;
                const uint32_t np0 = j0_p1 - u0 * NP_GU;
                const uint32_t e0  = ue_arr[u0] >> EP_SH;
                const uint32_t pg_base0 = (e0 * NP_GU + np0) * PG_GU;
                for (uint32_t i = PG_GU_HALF; i < PG_GU; i++) {
                    const uint32_t pg = (i + pg_r < PG_GU) ? (i + pg_r) : (i + pg_r - PG_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base0 + pg), dst0 + pg * PGB_GU, PGB_GU);
                }
                noc_async_read_barrier();
                asm volatile("fence" ::: "memory");
                noc_semaphore_set(w1_done_ptr, 1u);
            }

            const uint32_t m1_base = cm1.get_read_ptr();
            uint32_t m1_slot = 0u;
            uint32_t m1_pend = 0u;
            for (uint32_t ji = 0; ji < nj_p1; ji++) {
                // Start job ji+1 NOC_1 read (non-blocking) BEFORE draining P1_MIDW of job ji!
                // Induction invariant: ROLE 0 already has slot (ji+1)&1 free because ROLE 1 drained ji-1 before signaling w1_done=ji+1!
                if (ji + 1u < nj_p1) {
                    noc_semaphore_wait_min(w1_req_ptr, ji + 2u);
                    const uint32_t dst_n = *w1_dst_ptr[(ji + 1u) & 1u];
                    const uint32_t nj  = j0_p1 + ji + 1u;
                    const uint32_t nu  = nj / NP_GU;
                    const uint32_t nnp = nj - nu * NP_GU;
                    const uint32_t ne  = ue_arr[nu] >> EP_SH;
                    const uint32_t pg_base_n = (ne * NP_GU + nnp) * PG_GU;
                    for (uint32_t i = PG_GU_HALF; i < PG_GU; i++) {
                        const uint32_t pg = (i + pg_r < PG_GU) ? (i + pg_r) : (i + pg_r - PG_GU);
                        noc_async_read(wguT.get_noc_addr(pg_base_n + pg), dst_n + pg * PGB_GU, PGB_GU);
                    }
                }

                const uint32_t j     = j0_p1 + ji;
                const uint32_t u     = j / NP_GU;
                const uint32_t np    = j - u * NP_GU;
                const uint32_t n_act = static_cast<uint32_t>(mid_off[u + 1u] - mid_off[u]);
                const uint32_t bslot = static_cast<uint32_t>(mid_off[u]);
                for (uint32_t ka = 0; ka < n_act; ka++) {
                    cm1.wait_front(m1_pend + 1u);
                    noc_async_write(m1_base + m1_slot * TB_MID, midT.get_noc_addr((bslot + ka) * IT_DN + np), TB_MID);
                    m1_slot = (m1_slot + 1u) & 7u;
                    m1_pend++;
                    if (m1_pend == 4u) {
                        noc_async_writes_flushed();
                        cm1.pop_front(4u);
                        m1_pend = 0u;
                    }
                }

                if (ji + 1u < nj_p1) {
                    noc_async_read_barrier();
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set(w1_done_ptr, ji + 2u);
                }
            }
            if (m1_pend > 0u) {
                noc_async_writes_flushed();
                cm1.pop_front(m1_pend);
            }
            noc_async_write_barrier();
#elif defined(EMMV_MT_FAST)
            // Async-pipelined P1_MIDW across 8-slot cb_mid1 (4x fewer flush stalls + double-buffered compute!)
            const uint32_t m1_base = cm1.get_read_ptr();
            uint32_t m1_slot = 0u;
            uint32_t m1_pend = 0u;
            for (uint32_t j = j0_p1; j < j0_p1 + nj_p1; j++) {
                const uint32_t u     = j / NP_GU;
                const uint32_t np    = j - u * NP_GU;
                const uint32_t n_act = static_cast<uint32_t>(mid_off[u + 1u] - mid_off[u]);
                const uint32_t bslot = static_cast<uint32_t>(mid_off[u]);
                for (uint32_t ka = 0; ka < n_act; ka++) {
                    cm1.wait_front(m1_pend + 1u);
                    noc_async_write(m1_base + m1_slot * TB_MID, midT.get_noc_addr((bslot + ka) * IT_DN + np), TB_MID);
                    m1_slot = (m1_slot + 1u) & 7u;
                    m1_pend++;
                    if (m1_pend == 4u) {
                        noc_async_writes_flushed();
                        cm1.pop_front(4u);
                        m1_pend = 0u;
                    }
                }
            }
            if (m1_pend > 0u) {
                noc_async_writes_flushed();
                cm1.pop_front(m1_pend);
            }
            noc_async_write_barrier();
#else
            for (uint32_t j = j0_p1; j < j0_p1 + nj_p1; j++) {
                const uint32_t u     = j / NP_GU;
                const uint32_t np    = j - u * NP_GU;
                const uint32_t n_act = static_cast<uint32_t>(mid_off[u + 1u] - mid_off[u]);
                const uint32_t bslot = static_cast<uint32_t>(mid_off[u]);
                for (uint32_t ka = 0; ka < n_act; ka++) {
                    cm1.wait_front(1);
                    noc_async_write(cm1.get_read_ptr(), midT.get_noc_addr((bslot + ka) * IT_DN + np), TB_MID);
                    noc_async_writes_flushed();
                    cm1.pop_front(1);
                }
            }
            noc_async_write_barrier();
#endif
        }
        if (U > 0) {
            const uint32_t sem_p1_l1 = get_semaphore(SEM_P1_DONE);
            noc_semaphore_inc(get_noc_addr(p1_x0, p1_y0, sem_p1_l1), 1);
            noc_async_atomic_barrier();
        }

        if (is_p2) {
#ifndef EMMV_MT_FAST
            if constexpr (HAS_SH == 1) {
                const auto shT = TensorAccessor(sh_a, sh_addr, TB_BF16);
                CircularBuffer csh(cb_sh);
                csh.reserve_back(MT);
                const uint32_t sh_base = csh.get_write_ptr();
                for (uint32_t mt = 0; mt < MT; mt++) {
                    noc_async_read(shT.get_noc_addr(mt * HT_DN + ht), sh_base + mt * TB_BF16, TB_BF16);
                }
                noc_async_read_barrier();
                csh.push_back(MT);
            }
#endif

            if (U > 0) {
                EZ("P2_MID");
                CircularBuffer cm2(cb_mid2);
                const uint32_t sem_p2go_l1 = get_semaphore(SEM_P2_GO);
                const uint32_t sv_l1[2] = {get_semaphore(SEM_MID_V0), get_semaphore(SEM_MID_V1)};
                const uint32_t sc_l1[2] = {get_semaphore(SEM_MID_C0), get_semaphore(SEM_MID_C1)};
                volatile tt_l1_ptr uint32_t* p2go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p2go_l1);
                volatile tt_l1_ptr uint32_t* sv_ptr[2] = {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sv_l1[0]),
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sv_l1[1]),
                };
                volatile tt_l1_ptr uint32_t* sc_ptr[2] = {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sc_l1[0]),
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sc_l1[1]),
                };

                if (is_m_ldr) {
                    const uint32_t w_x0  = get_arg_val<uint32_t>(12);
                    const uint32_t w_x1  = get_arg_val<uint32_t>(13);
                    const uint32_t w_n   = get_arg_val<uint32_t>(14);
                    const uint32_t e_x0  = get_arg_val<uint32_t>(15);
                    const uint32_t e_x1  = get_arg_val<uint32_t>(16);
                    const uint32_t e_n   = get_arg_val<uint32_t>(17);
                    const uint32_t w_sx0 = (noc_index == 0) ? w_x0 : w_x1;
                    const uint32_t w_sx1 = (noc_index == 0) ? w_x1 : w_x0;
                    const uint32_t e_sx0 = (noc_index == 0) ? e_x0 : e_x1;
                    const uint32_t e_sx1 = (noc_index == 0) ? e_x1 : e_x0;

                    noc_semaphore_wait(p2go_ptr, 1u);
                    noc_semaphore_set(p2go_ptr, 0);

                    const auto midT = TensorAccessor(mid_a, mid_addr, TB_MID);
                    uint32_t blk = 0u;
                    uint32_t u0  = 0u;
                    while (u0 < U) {
                        uint32_t cnt = 0u;
                        uint32_t n_act = 0u;
                        while (u0 + cnt < U && cnt < BU_U_MAX) {
                            const uint32_t pc = static_cast<uint32_t>(mid_off[u0 + cnt + 1u] - mid_off[u0 + cnt]);
                            if (cnt > 0u && n_act + pc > MAX_SLOTS_BLK) break;
                            n_act += pc;
                            cnt++;
                        }
                        const uint32_t s  = blk & 1u;
                        const uint32_t s0 = static_cast<uint32_t>(mid_off[u0]);
                        const uint32_t nt = n_act * IT_DN;
                        cm2.reserve_back(BU_IT_MID);
                        if (blk >= 2u) {
                            noc_semaphore_wait(sc_ptr[s], m_fol);
                            noc_semaphore_set(sc_ptr[s], 0);
                        }
                        const uint32_t slot_addr = cm2.get_write_ptr();
                        const uint32_t m_base = s0 * IT_DN;
                        const uint32_t r0 = (nt > 0u) ? ((ht * 7u) % nt) : 0u;
                        for (uint32_t i = 0; i < nt; i++) {
                            const uint32_t it = (i + r0 < nt) ? (i + r0) : (i + r0 - nt);
                            noc_async_read(midT.get_noc_addr(m_base + it), slot_addr + it * TB_MID, TB_MID);
                        }
                        noc_async_read_barrier();
                        const uint32_t nbytes = nt * TB_MID;
                        if (w_n > 0u) {
                            noc_async_write_multicast(slot_addr, get_noc_multicast_addr(w_sx0, m_ly, w_sx1, m_ly, slot_addr), nbytes, w_n);
                        }
                        if (e_n > 0u) {
                            noc_async_write_multicast(slot_addr, get_noc_multicast_addr(e_sx0, m_ly, e_sx1, m_ly, slot_addr), nbytes, e_n);
                        }
#ifdef EMMV_MT_FAST
                        // Same NOC_1 + static NOC_MULTICAST_WRITE_VC 1D row mcast: flush NIU cmd_buf before sem mcast,
                        // and overlap remote ACKs with leader compute + next block read (double-buffered slot & seq_l1)!
                        noc_async_writes_flushed();
#else
                        noc_async_write_barrier();
#endif
                        const uint32_t seq = (blk >> 1) + 1u;
                        const uint32_t seq_l1 = meta_base + 32512u + s * 16u;
                        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(seq_l1) = seq;
                        asm volatile("fence" ::: "memory");
                        if (w_n > 0u) {
                            noc_semaphore_set_multicast(seq_l1, get_noc_multicast_addr(w_sx0, m_ly, w_sx1, m_ly, sv_l1[s]), w_n);
                        }
                        if (e_n > 0u) {
                            noc_semaphore_set_multicast(seq_l1, get_noc_multicast_addr(e_sx0, m_ly, e_sx1, m_ly, sv_l1[s]), e_n);
                        }
#ifndef EMMV_MT_FAST
                        noc_async_write_barrier();
#endif
                        cm2.push_back(BU_IT_MID);
                        u0 += cnt;
                        blk++;
                    }
#ifdef EMMV_MT_FAST
                    noc_async_write_barrier();
#endif
                    noc_async_atomic_barrier();
                } else {
                    const uint64_t ldr_sc[2] = {
                        get_noc_addr(m_lx, m_ly, sc_l1[0]),
                        get_noc_addr(m_lx, m_ly, sc_l1[1]),
                    };
#ifdef EMMV_MT_DUAL_NOC
                    volatile tt_l1_ptr uint32_t* w2_req_ptr  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W2_REQ));
                    volatile tt_l1_ptr uint32_t* w2_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W2_DONE));
                    volatile tt_l1_ptr uint32_t* w2_dst_ptr[2] = {
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W2_DST0)),
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_W2_DST1)),
                    };
                    const auto wdnT = TensorAccessor(wdn_a, wdn_addr, PGB_DN);
                    uint32_t bi_seq = 0u;
#endif
                    uint32_t blk = 0u;
                    uint32_t u0  = 0u;
                    while (u0 < U) {
                        uint32_t cnt = 0u;
                        uint32_t n_act = 0u;
                        while (u0 + cnt < U && cnt < BU_U_MAX) {
                            const uint32_t pc = static_cast<uint32_t>(mid_off[u0 + cnt + 1u] - mid_off[u0 + cnt]);
                            if (cnt > 0u && n_act + pc > MAX_SLOTS_BLK) break;
                            n_act += pc;
                            cnt++;
                        }
                        const uint32_t s   = blk & 1u;
                        const uint32_t seq = (blk >> 1) + 1u;
                        cm2.reserve_back(BU_IT_MID);
                        if (blk >= 2u) {
                            noc_semaphore_inc(ldr_sc[s], 1);
                        }
#ifdef EMMV_MT_DUAL_NOC
                        bool w2_started = false;
                        if (cnt > 1u) {
                            bi_seq++;
                            invalidate_l1_cache();
                            if (*w2_req_ptr >= bi_seq) {
                                const uint32_t dst = *w2_dst_ptr[bi_seq & 1u];
                                const uint32_t rot = ht % cnt;
                                const uint32_t cnt_r0 = (cnt + 1u) >> 1;
                                for (uint32_t idx = cnt_r0; idx < cnt; idx++) {
                                    const uint32_t b = (idx + rot < cnt) ? (idx + rot) : (idx + rot - cnt);
                                    const uint32_t e_loc = ue_arr[u0 + b] >> EP_SH;
                                    const uint32_t pg_base = (e_loc * HT_DN + ht) * PG_DN;
                                    const uint32_t b_dst = dst + b * IT_DN * WTB_DN;
                                    for (uint32_t pg = 0; pg < PG_DN; pg++) {
                                        noc_async_read(wdnT.get_noc_addr(pg_base + pg), b_dst + pg * PGB_DN, PGB_DN);
                                    }
                                }
                                w2_started = true;
                            }
                        }
                        noc_semaphore_wait(sv_ptr[s], seq);
                        cm2.push_back(BU_IT_MID);
                        if (cnt > 1u) {
                            if (!w2_started) {
                                noc_semaphore_wait_min(w2_req_ptr, bi_seq);
                                const uint32_t dst = *w2_dst_ptr[bi_seq & 1u];
                                const uint32_t rot = ht % cnt;
                                const uint32_t cnt_r0 = (cnt + 1u) >> 1;
                                for (uint32_t idx = cnt_r0; idx < cnt; idx++) {
                                    const uint32_t b = (idx + rot < cnt) ? (idx + rot) : (idx + rot - cnt);
                                    const uint32_t e_loc = ue_arr[u0 + b] >> EP_SH;
                                    const uint32_t pg_base = (e_loc * HT_DN + ht) * PG_DN;
                                    const uint32_t b_dst = dst + b * IT_DN * WTB_DN;
                                    for (uint32_t pg = 0; pg < PG_DN; pg++) {
                                        noc_async_read(wdnT.get_noc_addr(pg_base + pg), b_dst + pg * PGB_DN, PGB_DN);
                                    }
                                }
                            }
                            noc_async_read_barrier();
                            asm volatile("fence" ::: "memory");
                            noc_semaphore_set(w2_done_ptr, bi_seq);
                        }
#else
                        noc_semaphore_wait(sv_ptr[s], seq);
                        cm2.push_back(BU_IT_MID);
#endif
                        u0 += cnt;
                        blk++;
                    }
                    noc_semaphore_set(sv_ptr[0], 0);
                    noc_semaphore_set(sv_ptr[1], 0);
                    noc_async_atomic_barrier();
                }
            }
            {
                EZ("P2_OUT");
                const auto outT = TensorAccessor(out_a, out_addr, TB_BF16);
                CircularBuffer co(cb_out);
                co.wait_front(MT);
                const uint32_t o_base = co.get_read_ptr();
                for (uint32_t mt = 0; mt < MT; mt++) {
                    noc_async_write(o_base + mt * TB_BF16, outT.get_noc_addr(mt * HT_DN + ht), TB_BF16);
                }
                noc_async_write_barrier();
                co.pop_front(MT);
            }
        }
    }
}
