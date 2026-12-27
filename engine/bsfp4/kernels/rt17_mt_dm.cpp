// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// rt17_mt_dm.cpp: 80-core (16 N-tiles x 5 K-splits) Single-Program Fused Multi-Tile Router17 Dataflow
// for M in {32, 64, 128} (MT in {1, 2, 4}), H=2560 (KT=80, HALF=8), E=512 (NT=16), K=10.
//
// Phase 1 (80 cores, Dual-RISC):
//   - Optional 1D row multicast of xm (MCAST_A=1) from nt==0 across each ks row while all 16 cores
//     read disjoint W_pk tiles in parallel (1x DRAM weight read + 1x DRAM activation read!).
//   - ks=1..4 write MT FP32 partial tiles -> (nt, 0) cb_kred; (nt, 0) TRISC sums 5 partials in FP32.
// Phase 2 (80 cores -> NC_M=min(M,80) merge cores -> Core 0):
//   - Direct all-to-all row scatter of exact FP32 logits (128 B/row/nt) from 16 ks=0 cores to NC_M cores.
//   - NC_M cores run exact integer-key FP32 top-K + exact FP32 softmax (identical to route_mt_dm.cpp / route8v_dm.cpp).
//   - Gather to core 0, pack & write ids_out & wts_out (RouteMT bf16 RM if OUT_BF16_RM==1, else Route8Verify fp32 TILE).
//
// CTAs: [ROLE, M, MT, KK, KT, NT, KS, HALF, NC_M, WPAGE, XM_PAGE, ID_PAD, OUT_BF16_RM, MCAST_A]
//       + TensorAccessorArgs(xm, w_pk, ids_out, wts_out)
// Common RTAs: [xm_addr, w_addr, ids_addr, wts_addr, col_x[0..10], row_y[0..9]]
// Per-core RTA: [nt, ks, rx, ry, r0, r_cnt, ldr_x, ldr_y, n_mrects, (rx0, ry, rx1, rn) x 4]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a0   = 0;
constexpr uint32_t cb_a1   = 1;
constexpr uint32_t cb_w0   = 2;
constexpr uint32_t cb_w1   = 3;
constexpr uint32_t cb_p    = 4;
constexpr uint32_t cb_kred = 5;
constexpr uint32_t cb_sum  = 6;
constexpr uint32_t cb_lg   = 7;
constexpr uint32_t cb_scr  = 8;
constexpr uint32_t cb_out  = 9;
constexpr uint32_t cb_flag = 10;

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
    // Defensively restore default atomic return scratch addr on write_at_cmd_buf
    while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);

    constexpr uint32_t ROLE        = get_compile_time_arg_val(0);
    constexpr uint32_t M           = get_compile_time_arg_val(1);
    constexpr uint32_t MT          = get_compile_time_arg_val(2);
    constexpr uint32_t KK          = get_compile_time_arg_val(3);
    constexpr uint32_t KT          = get_compile_time_arg_val(4);
    constexpr uint32_t NT          = get_compile_time_arg_val(5);
    constexpr uint32_t KS          = get_compile_time_arg_val(6);
    constexpr uint32_t HALF        = get_compile_time_arg_val(7);
    constexpr uint32_t NC_M        = get_compile_time_arg_val(8);
    constexpr uint32_t WPAGE       = get_compile_time_arg_val(9);
    constexpr uint32_t XM_PAGE     = get_compile_time_arg_val(10);
    constexpr uint32_t ID_PAD      = get_compile_time_arg_val(11);
    constexpr uint32_t OUT_BF16_RM = get_compile_time_arg_val(12);
    constexpr uint32_t MCAST_A     = get_compile_time_arg_val(13);

    constexpr uint32_t ER       = NT * 32u;
    constexpr uint32_t NS       = M * KK;
    constexpr uint32_t ID_BYTES = ID_PAD * 2u;
    constexpr uint32_t NWT      = (NS + 31u) / 32u;

    constexpr auto xm_a = TensorAccessorArgs<14>();
    constexpr auto w_a  = TensorAccessorArgs<xm_a.next_compile_time_args_offset()>();
    constexpr auto id_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto wt_a = TensorAccessorArgs<id_a.next_compile_time_args_offset()>();

    const uint32_t xm_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t id_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t wt_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t nt       = get_arg_val<uint32_t>(0);
    const uint32_t ks       = get_arg_val<uint32_t>(1);
    const uint32_t rx       = get_arg_val<uint32_t>(2);
    const uint32_t ry       = get_arg_val<uint32_t>(3);
    const uint32_t r0       = get_arg_val<uint32_t>(4);
    const uint32_t r_cnt    = get_arg_val<uint32_t>(5);
    const uint32_t ldr_x    = get_arg_val<uint32_t>(6);
    const uint32_t ldr_y    = get_arg_val<uint32_t>(7);
    const uint32_t n_mrects = get_arg_val<uint32_t>(8);

    const uint32_t cid     = ks * NT + nt;
    const uint32_t swap    = ks & 1u;
    const uint32_t k_base  = ks * (2u * HALF);
    const uint32_t my_off  = (ROLE ^ swap) ? HALF : 0u;
    const uint32_t my_k0   = k_base + my_off;
    const uint32_t w_base  = nt * KT + my_k0;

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
        return;
    }

    // =========================================================================
    // ROLE 1 (BRISC): K-reduction handoff + Phase 2 All-to-All Top-K + Softmax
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
        // ks == 0 reducer: collect KS-1 partials -> TRISC sums -> scatter rows to NC_M merge cores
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
                const uint32_t px_m = get_common_arg_val<uint32_t>(4u + cx_m);
                const uint32_t py_m = get_common_arg_val<uint32_t>(15u + cy_m);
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
            const uint32_t px_m = get_common_arg_val<uint32_t>(4u + cx_m);
            const uint32_t py_m = get_common_arg_val<uint32_t>(15u + cy_m);
            noc_semaphore_inc(get_noc_addr(px_m, py_m, get_semaphore(SEM_ROW)), 1);
        }
        noc_async_atomic_barrier();
        csum.pop_front(MT);
    }

    if (cid >= NC_M) {
        return;
    }

    // Merge core cid in [0..NC_M-1]: wait for all NT columns, exact FP32 top-K + softmax
    const uint32_t exp_row = (ks == 0u) ? (NT - 1u) : NT;
    volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROW));
    noc_semaphore_wait(sem_r, exp_row);
    noc_semaphore_set(sem_r, 0);
    invalidate_l1_cache();
    asm volatile("fence" ::: "memory");

    for (uint32_t ri = 0; ri < r_cnt; ri++) {
        const uint32_t row  = r0 + ri;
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

        if constexpr (OUT_BF16_RM == 1) {
            volatile tt_l1_ptr uint16_t* fi = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_l1 + row * SCR_STRIDE);
            volatile tt_l1_ptr uint16_t* fw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_l1 + row * SCR_STRIDE + 32u);
            for (uint32_t k = 0; k < KK; k++) {
                fi[k] = topi[k];
                fw[k] = f32_to_bf16_rne(ex[k] * inv_s);
            }
        } else {
            volatile tt_l1_ptr float* fw    = reinterpret_cast<volatile tt_l1_ptr float*>(scr_l1 + row * SCR_STRIDE);
            volatile tt_l1_ptr uint16_t* fi = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_l1 + row * SCR_STRIDE + 40u);
            for (uint32_t k = 0; k < KK; k++) {
                fw[k] = ex[k] * inv_s;
                fi[k] = topi[k];
            }
        }
    }
    asm volatile("fence" ::: "memory");

    const uint32_t c0x = get_common_arg_val<uint32_t>(4u);
    const uint32_t c0y = get_common_arg_val<uint32_t>(15u);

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

    // Core 0 (cid == 0): gather all M rows, pack & write ids_out & wts_out
    if constexpr (NC_M > 1) {
        volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_DONE));
        noc_semaphore_wait(done, NC_M - 1u);
        noc_semaphore_set(done, 0);
    }
    invalidate_l1_cache();
    asm volatile("fence" ::: "memory");

    CircularBuffer cout(cb_out);
    cout.reserve_back(1);
    const uint32_t ob = cout.get_write_ptr();

    if constexpr (OUT_BF16_RM == 1) {
        volatile tt_l1_ptr uint16_t* id_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob);
        volatile tt_l1_ptr uint16_t* wt_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob + ID_BYTES);
        for (uint32_t r = 0; r < M; r++) {
            const volatile tt_l1_ptr uint16_t* rfi = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scr_l1 + r * SCR_STRIDE);
            const volatile tt_l1_ptr uint16_t* rfw = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scr_l1 + r * SCR_STRIDE + 32u);
            const uint32_t rb = r * KK;
            for (uint32_t k = 0; k < KK; k++) {
                id_out[rb + k] = rfi[k];
                wt_out[rb + k] = rfw[k];
            }
        }
        for (uint32_t s = NS; s < ID_PAD; s++) {
            id_out[s] = 0xFFFFu;
            wt_out[s] = 0u;
        }
        asm volatile("fence" ::: "memory");

        const auto id_acc = TensorAccessor(id_a, id_addr, ID_BYTES);
        const auto wt_acc = TensorAccessor(wt_a, wt_addr, ID_BYTES);
        noc_async_write(ob,            id_acc.get_noc_addr(0), ID_BYTES);
        noc_async_write(ob + ID_BYTES, wt_acc.get_noc_addr(0), ID_BYTES);
        noc_async_write_barrier();
    } else {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        constexpr uint32_t OUT_BYTES = ID_BYTES + NWT * FP_PAGE;
        for (uint32_t o = 0; o < OUT_BYTES; o += 512u) {
            const uint32_t len = (OUT_BYTES - o < 512u) ? (OUT_BYTES - o) : 512u;
            noc_async_read(zeros, ob + o, len);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        volatile tt_l1_ptr uint16_t* id_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob);
        const uint32_t wt_buf = ob + ID_BYTES;
        for (uint32_t r = 0; r < M; r++) {
            const volatile tt_l1_ptr float* rfw    = reinterpret_cast<const volatile tt_l1_ptr float*>(scr_l1 + r * SCR_STRIDE);
            const volatile tt_l1_ptr uint16_t* rfi = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scr_l1 + r * SCR_STRIDE + 40u);
            for (uint32_t k = 0; k < KK; k++) {
                const uint32_t s = r * KK + k;
                id_out[s] = rfi[k];
                const uint32_t sr   = s & 31u;
                const uint32_t woff = (s >> 5) * FP_PAGE + (sr >> 4) * 2048u + (sr & 15u) * 64u;
                *reinterpret_cast<volatile tt_l1_ptr float*>(wt_buf + woff) = rfw[k];
            }
        }
        asm volatile("fence" ::: "memory");

        const auto id_acc = TensorAccessor(id_a, id_addr, ID_BYTES);
        const auto wt_acc = TensorAccessor(wt_a, wt_addr, FP_PAGE);
        noc_async_write(ob, id_acc.get_noc_addr(0), ID_BYTES);
        for (uint32_t q = 0; q < NWT; q++) {
            noc_async_write(wt_buf + q * FP_PAGE, wt_acc.get_noc_addr(q), FP_PAGE);
        }
        noc_async_write_barrier();
    }
}
