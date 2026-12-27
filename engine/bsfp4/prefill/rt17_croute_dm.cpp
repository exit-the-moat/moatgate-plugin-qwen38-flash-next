// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// rt17_croute_dm.cpp: Single-Program 80-Core Fused Router17 + CRoute Planner (R2-1b)
// for M in {32, 64, 128, 256} (MT in {1, 2, 4, 8}), H=2560 (KT=80, HALF=8), E=512 (NT=16), K=10.
//
// Replaces 2 ops (router_mm_v5 + croute_q4_small) with ONE generic_op (48 fewer launches!):
//   - Phase 1 (80 cores, Dual-RISC): 1D row-mcast xm + disjoint native bf8 W_pk read -> FP32 K-reduction.
//   - Core 0 ROLE 0 Overlap: While Phase 1 compute + Phase 2 scatter/top-10 run, Core 0 ROLE 0
//     zeroes cnt_out & DMA-prefills gidx_l1 with 0xFFFFFFFF (100% hidden!), then joins Dual-NOC gidx write!
//   - Phase 2 (80 cores -> NC_M=min(M,80) merge cores -> Core 0 ROLE 1):
//     Exact FP32 top-10 + softmax -> Core 0 5x-u32 croute planner (optional CROUTE_COMPACT_Y=1) ->
//     Dual-NOC (ROLE 0 NOC_0 + ROLE 1 NOC_1) writes active nslot pages of gidx!
//
// CTAs: [ROLE, M, MT, KK, KT, NT, KS, HALF, NC_M, WPAGE, XM_PAGE, SMAX, MCAST_A]
//       + TensorAccessorArgs(xm, w_pk, gidx, back, wt, cnt)
// Common RTAs: [xm_addr, w_addr, gi_addr, bk_addr, wt_addr, cn_addr, valid, col_x[0..10], row_y[0..9]]
// Per-core RTA: [nt, ks, rx, ry, r0, r_cnt, ldr_x, ldr_y, n_mrects, (rx0, ry, rx1, rn) x 4]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a0    = 0;
constexpr uint32_t cb_a1    = 1;
constexpr uint32_t cb_w0    = 2;
constexpr uint32_t cb_w1    = 3;
constexpr uint32_t cb_p     = 4;
constexpr uint32_t cb_kred  = 5;
constexpr uint32_t cb_sum   = 6;
constexpr uint32_t cb_lg    = 7;
constexpr uint32_t cb_scr   = 8;
constexpr uint32_t cb_cnt   = 9;
constexpr uint32_t cb_bw    = 10;
constexpr uint32_t cb_gi    = 11;
constexpr uint32_t cb_flag  = 12;
constexpr uint32_t cb_c0_ns = 13;
constexpr uint32_t cb_c0_pf = 14;

constexpr uint32_t SEM_KRED   = 0;
constexpr uint32_t SEM_ROW    = 1;
constexpr uint32_t SEM_DONE   = 2;
constexpr uint32_t SEM_A0_RDY = 3;
constexpr uint32_t SEM_A0_VAL = 4;
constexpr uint32_t SEM_A1_RDY = 5;
constexpr uint32_t SEM_A1_VAL = 6;

constexpr uint32_t FP_PAGE    = 4096u;
constexpr uint32_t SCR_STRIDE = 64u;

static inline int32_t f2key(uint32_t bits) {
    int32_t s = static_cast<int32_t>(bits);
    return s ^ ((s >> 31) & 0x7fffffff);
}

static inline float fast_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float inv_ln2 = 1.4426950408889634f;
    constexpr float ln2_hi  = 0.693145751953125f;
    constexpr float ln2_lo  = 1.428606765330187e-6f;
    float kf = x * inv_ln2;
    int32_t k = static_cast<int32_t>(kf >= 0.0f ? kf + 0.5f : kf - 0.5f);
    float r = (x - static_cast<float>(k) * ln2_hi) - static_cast<float>(k) * ln2_lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
    float scale;
    __builtin_memcpy(&scale, &bits, 4);
    return p * scale;
}

static inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t bits;
    __builtin_memcpy(&bits, &v, 4);
    return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

void kernel_main() {
    while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);

    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t M       = get_compile_time_arg_val(1);
    constexpr uint32_t MT      = get_compile_time_arg_val(2);
    constexpr uint32_t KK      = get_compile_time_arg_val(3);  // 10
    constexpr uint32_t KT      = get_compile_time_arg_val(4);  // 80
    constexpr uint32_t NT      = get_compile_time_arg_val(5);  // 16
    constexpr uint32_t KS      = get_compile_time_arg_val(6);  // 5
    constexpr uint32_t HALF    = get_compile_time_arg_val(7);  // 8
    constexpr uint32_t NC_M    = get_compile_time_arg_val(8);  // min(M, 80)
    constexpr uint32_t WPAGE   = get_compile_time_arg_val(9);
    constexpr uint32_t XM_PAGE = get_compile_time_arg_val(10);
    constexpr uint32_t SMAX    = get_compile_time_arg_val(11);
    constexpr uint32_t MCAST_A = get_compile_time_arg_val(12);

    constexpr uint32_t ER = NT * 32u;  // 512

    constexpr auto xm_a = TensorAccessorArgs<13>();
    constexpr auto w_a  = TensorAccessorArgs<xm_a.next_compile_time_args_offset()>();
    constexpr auto gi_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto bk_a = TensorAccessorArgs<gi_a.next_compile_time_args_offset()>();
    constexpr auto wt_a = TensorAccessorArgs<bk_a.next_compile_time_args_offset()>();
    constexpr auto cn_a = TensorAccessorArgs<wt_a.next_compile_time_args_offset()>();

    const uint32_t xm_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t gi_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t bk_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t wt_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t cn_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t valid   = get_common_arg_val<uint32_t>(6);

    const uint32_t nt       = get_arg_val<uint32_t>(0);
    const uint32_t ks       = get_arg_val<uint32_t>(1);
    const uint32_t rx       = get_arg_val<uint32_t>(2);
    const uint32_t ry       = get_arg_val<uint32_t>(3);
    const uint32_t r0       = get_arg_val<uint32_t>(4);
    const uint32_t r_cnt    = get_arg_val<uint32_t>(5);
    const uint32_t ldr_x    = get_arg_val<uint32_t>(6);
    const uint32_t ldr_y    = get_arg_val<uint32_t>(7);
    const uint32_t n_mrects = get_arg_val<uint32_t>(8);

    const uint32_t cid    = ks * NT + nt;
    const uint32_t swap   = ks & 1u;
    const uint32_t k_base = ks * (2u * HALF);
    const uint32_t my_off = (ROLE ^ swap) ? HALF : 0u;
    const uint32_t my_k0  = k_base + my_off;
    const uint32_t w_base = nt * KT + my_k0;

    const auto xm = TensorAccessor(xm_a, xm_addr, XM_PAGE);
    const auto ww = TensorAccessor(w_a, w_addr, WPAGE);

    const uint32_t flag_l1 = get_write_ptr(cb_flag);

    // =========================================================================
    // PHASE 1: Load xm (MT*HALF tiles, optional 1D row mcast) + w_pk (HALF tiles)
    // =========================================================================
    constexpr uint32_t ca_id      = (ROLE == 0) ? cb_a0 : cb_a1;
    constexpr uint32_t cw_id      = (ROLE == 0) ? cb_w0 : cb_w1;
    constexpr uint32_t sem_rdy_id = (ROLE == 0) ? SEM_A0_RDY : SEM_A1_RDY;
    constexpr uint32_t sem_val_id = (ROLE == 0) ? SEM_A0_VAL : SEM_A1_VAL;

    CircularBuffer ca(ca_id), cw(cw_id);
    ca.reserve_back(MT * HALF);
    cw.reserve_back(HALF);
    const uint32_t pa = ca.get_write_ptr();
    const uint32_t pw = cw.get_write_ptr();

    if constexpr (MCAST_A == 1) {
        if (nt == 0u) {
            for (uint32_t mt = 0; mt < MT; mt++) {
                for (uint32_t i = 0; i < HALF; i++) {
                    const uint32_t ii = (i + ks) & (HALF - 1u);
                    noc_async_read(xm.get_noc_addr(mt * KT + my_k0 + ii), pa + (mt * HALF + ii) * XM_PAGE, XM_PAGE);
                }
            }
            for (uint32_t i = 0; i < HALF; i++) {
                const uint32_t ii = (i + ks) & (HALF - 1u);
                noc_async_read(ww.get_noc_addr(w_base + ii), pw + ii * WPAGE, WPAGE);
            }
            noc_async_read_barrier();

            volatile tt_l1_ptr uint32_t* rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rdy_id));
            noc_semaphore_wait(rdy_ptr, NT - 1u);
            noc_semaphore_set(rdy_ptr, 0);

            const uint32_t a_bytes = MT * HALF * XM_PAGE;
            for (uint32_t ri = 0; ri < n_mrects; ri++) {
                const uint32_t b   = 9u + ri * 4u;
                const uint32_t mx0 = get_arg_val<uint32_t>(b + 0u);
                const uint32_t my  = get_arg_val<uint32_t>(b + 1u);
                const uint32_t mx1 = get_arg_val<uint32_t>(b + 2u);
                const uint32_t mn  = get_arg_val<uint32_t>(b + 3u);
                const uint32_t sx0 = (noc_index == 0) ? mx0 : mx1;
                const uint32_t sx1 = (noc_index == 0) ? mx1 : mx0;
                noc_async_write_multicast(pa, get_noc_multicast_addr(sx0, my, sx1, my, pa), a_bytes, mn);
            }
            noc_async_write_barrier();

            const uint32_t v_l1 = flag_l1 + (ROLE == 0 ? 0u : 16u);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(v_l1) = 1u;
            asm volatile("fence" ::: "memory");
            const uint32_t sem_val_l1 = get_semaphore(sem_val_id);
            for (uint32_t ri = 0; ri < n_mrects; ri++) {
                const uint32_t b   = 9u + ri * 4u;
                const uint32_t mx0 = get_arg_val<uint32_t>(b + 0u);
                const uint32_t my  = get_arg_val<uint32_t>(b + 1u);
                const uint32_t mx1 = get_arg_val<uint32_t>(b + 2u);
                const uint32_t mn  = get_arg_val<uint32_t>(b + 3u);
                const uint32_t sx0 = (noc_index == 0) ? mx0 : mx1;
                const uint32_t sx1 = (noc_index == 0) ? mx1 : mx0;
                noc_semaphore_set_multicast(v_l1, get_noc_multicast_addr(sx0, my, sx1, my, sem_val_l1), mn);
            }
            noc_async_write_barrier();
        } else {
            noc_semaphore_inc(get_noc_addr(ldr_x, ldr_y, get_semaphore(sem_rdy_id)), 1);
            for (uint32_t i = 0; i < HALF; i++) {
                const uint32_t ii = (i + nt + ks) & (HALF - 1u);
                noc_async_read(ww.get_noc_addr(w_base + ii), pw + ii * WPAGE, WPAGE);
            }
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* val_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_val_id));
            noc_semaphore_wait(val_ptr, 1u);
            noc_semaphore_set(val_ptr, 0);
            noc_async_atomic_barrier();
        }
    } else {
        for (uint32_t mt = 0; mt < MT; mt++) {
            for (uint32_t i = 0; i < HALF; i++) {
                const uint32_t ii = (i + nt + ks) & (HALF - 1u);
                noc_async_read(xm.get_noc_addr(mt * KT + my_k0 + ii), pa + (mt * HALF + ii) * XM_PAGE, XM_PAGE);
            }
        }
        for (uint32_t i = 0; i < HALF; i++) {
            const uint32_t ii = (i + nt + ks) & (HALF - 1u);
            noc_async_read(ww.get_noc_addr(w_base + ii), pw + ii * WPAGE, WPAGE);
        }
        noc_async_read_barrier();
    }
    ca.push_back(MT * HALF);
    cw.push_back(HALF);

    if constexpr (ROLE == 0) {
        if (cid != 0u) {
            return;
        }
        // =====================================================================
        // CORE 0 ROLE 0 OVERLAP:
        //   1. Zero cnt_out[0..ER+31] and DMA-prefill gidx_l1 with 0xFFFFFFFF during Phase 1/2!
        //   2. Signal Core 0 ROLE 1 via cb_c0_pf.
        //   3. Wait nslot on cb_c0_ns -> write first half of active gidx pages on NOC_0!
        // =====================================================================
        CircularBuffer c_cnt(cb_cnt), c_gi(cb_gi), c_pf(cb_c0_pf), c_ns(cb_c0_ns);
        const uint32_t cnt_l1  = c_cnt.get_write_ptr();
        const uint32_t gi_l1   = c_gi.get_write_ptr();
        const uint32_t ones_l1 = flag_l1 + 64u;
        uint32_t* op = reinterpret_cast<uint32_t*>(ones_l1);
        for (uint32_t u = 0; u < 128u; u++) op[u] = 0xFFFFFFFFu;
        uint32_t* cnt_out = reinterpret_cast<uint32_t*>(cnt_l1);
        for (uint32_t e = 0; e < ER + 32u; e++) cnt_out[e] = 0u;
        asm volatile("fence" ::: "memory");

        const uint64_t ones_noc = get_noc_addr(ones_l1);
        const uint32_t gi_bytes = SMAX << 7;
        for (uint32_t z = 0; z < gi_bytes; z += 512u) {
            const uint32_t sz = (gi_bytes - z >= 512u) ? 512u : (gi_bytes - z);
            noc_async_read(ones_noc, gi_l1 + z, sz);
        }
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");

        c_pf.reserve_back(1);
        c_pf.push_back(1);

        c_ns.wait_front(1);
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        const uint32_t nslot = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ns.get_read_ptr());
        c_ns.pop_front(1);

        const uint32_t mid = nslot >> 1;
        if (mid > 0u) {
            const auto giT = TensorAccessor(gi_a, gi_addr, 128u);
            for (uint32_t s = 0; s < mid; s++) {
                noc_async_write(gi_l1 + (s << 7), giT.get_noc_addr(s), 128u);
            }
            noc_async_write_barrier();
        }
        return;
    }

    // =========================================================================
    // ROLE 1 (BRISC): K-reduction handoff + Phase 2 All-to-All Top-10 + Softmax
    // =========================================================================
    CircularBuffer cp(cb_p), ckred(cb_kred), csum(cb_sum), clg(cb_lg), cscr(cb_scr);
    ckred.reserve_back((KS - 1u) * MT);
    clg.reserve_back(1);
    cscr.reserve_back(1);
    const uint32_t kred_l1 = ckred.get_write_ptr();
    const uint32_t lg_l1   = clg.get_write_ptr();
    const uint32_t scr_l1  = cscr.get_write_ptr();

    if (ks > 0u) {
        cp.wait_front(MT);
        const uint32_t pp = cp.get_read_ptr();
        const uint32_t slot_off = (ks - 1u) * MT * FP_PAGE;
        noc_async_write(pp, get_noc_addr(rx, ry, kred_l1 + slot_off), MT * FP_PAGE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(SEM_KRED)), 1);
        noc_async_atomic_barrier();
        cp.pop_front(MT);
    } else {
        volatile tt_l1_ptr uint32_t* sem_kr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_KRED));
        noc_semaphore_wait(sem_kr, KS - 1u);
        noc_semaphore_set(sem_kr, 0);
        ckred.push_back((KS - 1u) * MT);

        csum.wait_front(MT);
        invalidate_l1_cache();
        const uint32_t ps = csum.get_read_ptr();

        constexpr uint32_t BASE_R = M / NC_M;
        constexpr uint32_t REM_R  = M % NC_M;
        uint32_t cur_r = 0u;
        for (uint32_t m = 0; m < NC_M; m++) {
            const uint32_t cnt = BASE_R + (m < REM_R ? 1u : 0u);
            if (m == cid) {
                for (uint32_t ri = 0; ri < cnt; ri++) {
                    const uint32_t row   = cur_r + ri;
                    const uint32_t mt    = row >> 5;
                    const uint32_t r_in  = row & 31u;
                    const uint32_t fpair = (r_in >> 4) * 2048u;
                    const uint32_t roff  = (r_in & 15u) * 64u;
                    const uint32_t s0    = ps + mt * FP_PAGE + fpair + roff;
                    const uint32_t s1    = s0 + 1024u;
                    const uint32_t d0    = lg_l1 + ri * (NT * 128u) + nt * 128u;
                    const volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(s0);
                    const volatile tt_l1_ptr uint32_t* p1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(s1);
                    volatile tt_l1_ptr uint32_t* q0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d0);
                    volatile tt_l1_ptr uint32_t* q1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d0 + 64u);
                    for (uint32_t w = 0; w < 16u; w++) {
                        q0[w] = p0[w];
                        q1[w] = p1[w];
                    }
                }
                asm volatile("fence" ::: "memory");
            } else {
                const uint32_t nt_m = m & 15u;
                const uint32_t ks_m = m >> 4;
                const uint32_t cx_m = (nt_m < 11u) ? nt_m : (nt_m - 11u);
                const uint32_t cy_m = (nt_m < 11u) ? ks_m : (ks_m + 5u);
                const uint32_t px_m = get_common_arg_val<uint32_t>(7u + cx_m);
                const uint32_t py_m = get_common_arg_val<uint32_t>(18u + cy_m);
                for (uint32_t ri = 0; ri < cnt; ri++) {
                    const uint32_t row   = cur_r + ri;
                    const uint32_t mt    = row >> 5;
                    const uint32_t r_in  = row & 31u;
                    const uint32_t fpair = (r_in >> 4) * 2048u;
                    const uint32_t roff  = (r_in & 15u) * 64u;
                    const uint32_t s0    = ps + mt * FP_PAGE + fpair + roff;
                    const uint32_t s1    = s0 + 1024u;
                    const uint32_t d0    = lg_l1 + ri * (NT * 128u) + nt * 128u;
                    noc_async_write(s0, get_noc_addr(px_m, py_m, d0), 64u);
                    noc_async_write(s1, get_noc_addr(px_m, py_m, d0 + 64u), 64u);
                }
            }
            cur_r += cnt;
        }
        noc_async_write_barrier();
        for (uint32_t m = 0; m < NC_M; m++) {
            if (m == cid) continue;
            const uint32_t nt_m = m & 15u;
            const uint32_t ks_m = m >> 4;
            const uint32_t cx_m = (nt_m < 11u) ? nt_m : (nt_m - 11u);
            const uint32_t cy_m = (nt_m < 11u) ? ks_m : (ks_m + 5u);
            const uint32_t px_m = get_common_arg_val<uint32_t>(7u + cx_m);
            const uint32_t py_m = get_common_arg_val<uint32_t>(18u + cy_m);
            noc_semaphore_inc(get_noc_addr(px_m, py_m, get_semaphore(SEM_ROW)), 1);
        }
        noc_async_atomic_barrier();
        csum.pop_front(MT);
    }

    if (cid >= NC_M) {
        return;
    }

    // Merge core cid in [0..NC_M-1]: wait for all NT columns, exact FP32 top-10 + softmax
    const uint32_t exp_row = (ks == 0u) ? (NT - 1u) : NT;
    volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROW));
    noc_semaphore_wait(sem_r, exp_row);
    noc_semaphore_set(sem_r, 0);
    invalidate_l1_cache();
    asm volatile("fence" ::: "memory");

    for (uint32_t ri = 0; ri < r_cnt; ri++) {
        const uint32_t row = r0 + ri;
        volatile tt_l1_ptr uint16_t* fi = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_l1 + row * SCR_STRIDE);
        volatile tt_l1_ptr uint16_t* fw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_l1 + row * SCR_STRIDE + 32u);
        if (row >= valid) {
            for (uint32_t k = 0; k < KK; k++) {
                fi[k] = 0u;
                fw[k] = 0u;
            }
            continue;
        }
        const uint32_t r_lg = lg_l1 + ri * (NT * 128u);
        const volatile tt_l1_ptr uint32_t* lbits = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(r_lg);
        int32_t topk[KK];
        uint16_t topi[KK];
        for (uint32_t k = 0; k < KK; k++) {
            topk[k] = static_cast<int32_t>(0x80000001u);
            topi[k] = 0;
        }
        int32_t kth = topk[KK - 1];
        for (uint32_t e = 0; e < ER; e++) {
            const int32_t kv = f2key(lbits[e]);
            if (kv > kth) {
                uint32_t pos = KK - 1;
                while (pos > 0 && kv > topk[pos - 1]) {
                    topk[pos] = topk[pos - 1];
                    topi[pos] = topi[pos - 1];
                    pos--;
                }
                topk[pos] = kv;
                topi[pos] = static_cast<uint16_t>(e);
                kth = topk[KK - 1];
            }
        }

        const volatile tt_l1_ptr float* logits = reinterpret_cast<const volatile tt_l1_ptr float*>(r_lg);
        const float mx = logits[topi[0]];
        float ex[KK];
        float sum = 0.0f;
        for (uint32_t k = 0; k < KK; k++) {
            ex[k] = fast_expf(logits[topi[k]] - mx);
            sum += ex[k];
        }
        const float inv_s = 1.0f / sum;
        for (uint32_t k = 0; k < KK; k++) {
            fi[k] = topi[k];
            fw[k] = f32_to_bf16_rne(ex[k] * inv_s);
        }
    }
    asm volatile("fence" ::: "memory");

    const uint32_t c0x = get_common_arg_val<uint32_t>(7u);
    const uint32_t c0y = get_common_arg_val<uint32_t>(18u);

    if (cid != 0u) {
        if (r_cnt > 0u) {
            const uint32_t off = r0 * SCR_STRIDE;
            noc_async_write(scr_l1 + off, get_noc_addr(c0x, c0y, scr_l1 + off), r_cnt * SCR_STRIDE);
            noc_async_write_barrier();
        }
        noc_semaphore_inc(get_noc_addr(c0x, c0y, get_semaphore(SEM_DONE)), 1);
        noc_async_atomic_barrier();
        return;
    }

    // =========================================================================
    // CORE 0 ROLE 1: Wait gather + ROLE 0 prefill -> 5x-u32 croute planner -> Dual-NOC gidx write!
    // =========================================================================
    if constexpr (NC_M > 1) {
        volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_DONE));
        noc_semaphore_wait(done, NC_M - 1u);
        noc_semaphore_set(done, 0);
    }
    CircularBuffer c_pf(cb_c0_pf), c_ns(cb_c0_ns), c_cnt(cb_cnt), c_bw(cb_bw), c_gi(cb_gi);
    c_pf.wait_front(1);
    c_pf.pop_front(1);
    invalidate_l1_cache();
    asm volatile("fence" ::: "memory");

    const uint32_t cnt_l1 = c_cnt.get_write_ptr();
    const uint32_t bw_l1  = c_bw.get_write_ptr();
    const uint32_t gi_l1  = c_gi.get_write_ptr();

    uint32_t* cnt_out = reinterpret_cast<uint32_t*>(cnt_l1);
    uint32_t* cur_pos = reinterpret_cast<uint32_t*>(cnt_l1 + (ER + 32u) * 4u);
#ifdef CROUTE_COMPACT_Y
    uint32_t* cur_pos_y = reinterpret_cast<uint32_t*>(cnt_l1 + (ER + 32u + ER) * 4u);
#endif

    // 1. Fast 5x-u32 histogram over valid * 10 assignments
    for (uint32_t m = 0; m < valid; m++) {
        const uint32_t* id32 = reinterpret_cast<const uint32_t*>(scr_l1 + (m << 6));
        const uint32_t w0 = id32[0], w1 = id32[1], w2 = id32[2], w3 = id32[3], w4 = id32[4];
        cnt_out[w0 & 0xFFFFu]++; cnt_out[w0 >> 16]++;
        cnt_out[w1 & 0xFFFFu]++; cnt_out[w1 >> 16]++;
        cnt_out[w2 & 0xFFFFu]++; cnt_out[w2 >> 16]++;
        cnt_out[w3 & 0xFFFFu]++; cnt_out[w3 >> 16]++;
        cnt_out[w4 & 0xFFFFu]++; cnt_out[w4 >> 16]++;
    }

    // 2. Prefix sum -> padded gidx slot starts & optional compact y_rm offsets
    uint32_t nslot = 0u;
#ifdef CROUTE_COMPACT_Y
    uint32_t y_off = 0u;
#endif
    for (uint32_t e = 0; e < ER; e++) {
        cur_pos[e] = nslot << 5;
        nslot += (cnt_out[e] + 31u) >> 5;
#ifdef CROUTE_COMPACT_Y
        cur_pos_y[e] = y_off;
        y_off += cnt_out[e];
#endif
    }
    cnt_out[ER] = nslot;
    asm volatile("fence" ::: "memory");

    const auto cnT = TensorAccessor(cn_a, cn_addr, (ER + 32u) * 4u);
    noc_async_write(cnt_l1, cnT.get_noc_addr(0), (ER + 32u) * 4u);

    // 3. Single pass tile-by-tile: pack wt, build back & gidx (already 0xFF-prefilled!), stream wt & back!
    const uint32_t wt_bytes_tot = MT * 640u;
    uint32_t* wt_out32 = reinterpret_cast<uint32_t*>(bw_l1);
    uint32_t* bk_out   = reinterpret_cast<uint32_t*>(bw_l1 + wt_bytes_tot);
    uint32_t* gi_out   = reinterpret_cast<uint32_t*>(gi_l1);
    const auto wtT = TensorAccessor(wt_a, wt_addr, 640u);
    const auto bkT = TensorAccessor(bk_a, bk_addr, 1280u);

    for (uint32_t tr = 0; tr < MT; tr++) {
        const uint32_t m_end = (tr + 1u) << 5;
        for (uint32_t m = tr << 5; m < m_end; m++) {
            uint32_t* wdst = wt_out32 + m * 5u;
            uint32_t* bdst = bk_out + m * KK;
            if (m < valid) {
                const uint32_t* id32 = reinterpret_cast<const uint32_t*>(scr_l1 + (m << 6));
                const uint32_t* wt32 = reinterpret_cast<const uint32_t*>(scr_l1 + (m << 6) + 32u);
                wdst[0] = wt32[0]; wdst[1] = wt32[1]; wdst[2] = wt32[2]; wdst[3] = wt32[3]; wdst[4] = wt32[4];
                const uint32_t w0 = id32[0], w1 = id32[1], w2 = id32[2], w3 = id32[3], w4 = id32[4];
#ifdef CROUTE_COMPACT_Y
                uint32_t eid, p;
                eid = w0 & 0xFFFFu; p = cur_pos[eid]++; gi_out[p] = m; bdst[0] = cur_pos_y[eid]++;
                eid = w0 >> 16;     p = cur_pos[eid]++; gi_out[p] = m; bdst[1] = cur_pos_y[eid]++;
                eid = w1 & 0xFFFFu; p = cur_pos[eid]++; gi_out[p] = m; bdst[2] = cur_pos_y[eid]++;
                eid = w1 >> 16;     p = cur_pos[eid]++; gi_out[p] = m; bdst[3] = cur_pos_y[eid]++;
                eid = w2 & 0xFFFFu; p = cur_pos[eid]++; gi_out[p] = m; bdst[4] = cur_pos_y[eid]++;
                eid = w2 >> 16;     p = cur_pos[eid]++; gi_out[p] = m; bdst[5] = cur_pos_y[eid]++;
                eid = w3 & 0xFFFFu; p = cur_pos[eid]++; gi_out[p] = m; bdst[6] = cur_pos_y[eid]++;
                eid = w3 >> 16;     p = cur_pos[eid]++; gi_out[p] = m; bdst[7] = cur_pos_y[eid]++;
                eid = w4 & 0xFFFFu; p = cur_pos[eid]++; gi_out[p] = m; bdst[8] = cur_pos_y[eid]++;
                eid = w4 >> 16;     p = cur_pos[eid]++; gi_out[p] = m; bdst[9] = cur_pos_y[eid]++;
#else
                uint32_t p;
                p = cur_pos[w0 & 0xFFFFu]++; bdst[0] = p; gi_out[p] = m;
                p = cur_pos[w0 >> 16]++;     bdst[1] = p; gi_out[p] = m;
                p = cur_pos[w1 & 0xFFFFu]++; bdst[2] = p; gi_out[p] = m;
                p = cur_pos[w1 >> 16]++;     bdst[3] = p; gi_out[p] = m;
                p = cur_pos[w2 & 0xFFFFu]++; bdst[4] = p; gi_out[p] = m;
                p = cur_pos[w2 >> 16]++;     bdst[5] = p; gi_out[p] = m;
                p = cur_pos[w3 & 0xFFFFu]++; bdst[6] = p; gi_out[p] = m;
                p = cur_pos[w3 >> 16]++;     bdst[7] = p; gi_out[p] = m;
                p = cur_pos[w4 & 0xFFFFu]++; bdst[8] = p; gi_out[p] = m;
                p = cur_pos[w4 >> 16]++;     bdst[9] = p; gi_out[p] = m;
#endif
            } else {
                wdst[0] = 0u; wdst[1] = 0u; wdst[2] = 0u; wdst[3] = 0u; wdst[4] = 0u;
                for (uint32_t k = 0; k < KK; k++) bdst[k] = 0xFFFFFFFFu;
            }
        }
        asm volatile("fence" ::: "memory");
        noc_async_write(bw_l1 + tr * 640u,                 wtT.get_noc_addr(tr), 640u);
        noc_async_write(bw_l1 + wt_bytes_tot + tr * 1280u, bkT.get_noc_addr(tr), 1280u);
    }

    // 4. Wake Core 0 ROLE 0 (NOC_0 writes 0..mid-1) while ROLE 1 writes mid..nslot-1 on NOC_1!
    c_ns.reserve_back(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ns.get_write_ptr()) = nslot;
    asm volatile("fence" ::: "memory");
    c_ns.push_back(1);

    const uint32_t mid = nslot >> 1;
    if (mid < nslot) {
        const auto giT = TensorAccessor(gi_a, gi_addr, 128u);
        for (uint32_t s = mid; s < nslot; s++) {
            noc_async_write(gi_l1 + (s << 7), giT.get_noc_addr(s), 128u);
        }
    }
    noc_async_write_barrier();
}
