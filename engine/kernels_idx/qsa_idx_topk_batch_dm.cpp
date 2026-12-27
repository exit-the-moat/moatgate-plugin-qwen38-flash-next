// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_topk_batch_dm.cpp: Multi-stream 110-core 1-Pass Fused bfloat8_b QSA Lightning Indexer!
//
// Generalizes qsa_idx_topk_r8_dm.cpp to per-stream page tables (pt_all [1,1,B_TOT,PT_COLS]):
//   - Wave has R_ACT <= 8 query rows belonging to W_B streams (R_ACT = W_B * R_PER_STR).
//   - Shared-page fast path: when all active rows in the wave share the same physical 1024-tok page
//     (100% of shared prefix pages & 100% of single-stream DFlash2 pages!), reads k_page ONCE and scores
//     all R_ACT rows simultaneously in ONE matmul!
//   - Divergent-page exact path: when streams diverge on a page (tail pages or independent prompts),
//     reads each unique physical page once and updates only the matching rows' min-heaps!
//   - Reuses qsa_idx_topk_r8_compute.cpp 100% UNMODIFIED!
//
// CTAs: [ROLE, R_ACT, R_PER_STR, W_B, NC, TOPK_OUT, PT_BYTES, acc(q), acc(k), acc(vlen), acc(out), acc(pt_all)]
// Common RTAs: [q_a, k_a, vlen_a, out_a, m0_x, m0_y, ..., m7_x, m7_y, pt_all_a, base_stream_b] (22 uint32s)
// Per-core RTA: [cid]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_q     = 0;  // 4 tiles bf16 (2048 B)
constexpr uint32_t cb_k     = 1;  // 32 tiles bf8 (1088 B), 2x 16-tile double buffer
constexpr uint32_t cb_ctl   = 2;  // 1 page 64 B (ROLE 0 -> COMPUTE my_total_k)
constexpr uint32_t cb_vlen0 = 3;  // 1 page 64 B (ROLE 0 vlen)
constexpr uint32_t cb_vlen1 = 4;  // 1 page 64 B (ROLE 1 vlen)
constexpr uint32_t cb_tx    = 5;  // 1 page R*256 B
constexpr uint32_t cb_merge = 6;  // 1 page NC*256 B
constexpr uint32_t cb_outl1 = 7;  // 1 page 4096 B
constexpr uint32_t cb_pt0   = 8;  // W_B * PT_BYTES (ROLE 0 page tables)
constexpr uint32_t cb_pt1   = 9;  // W_B * PT_BYTES (ROLE 1 page tables)
constexpr uint32_t cb_sc    = 16; // 8 tiles bf16 (2048 B), 2x 4-tile double buffer

constexpr uint32_t SEM_MERGE = 0;
constexpr uint32_t KL = 32u;

struct Cand {
    uint32_t blk;
    uint16_t key;
    uint16_t pad;
};

static inline uint16_t raw_to_key(uint32_t raw16) {
    return (raw16 >= 0x7F80u) ? 1u : static_cast<uint16_t>(raw16 + 1u);
}

static inline void sift_down_32(uint16_t* sc, uint32_t* bk, uint32_t idx, uint16_t k, uint32_t b) {
    while (true) {
        const uint32_t l = (idx << 1) + 1u;
        if (l >= KL) break;
        const uint32_t r = l + 1u;
        const uint32_t sm = (r < KL && sc[r] < sc[l]) ? r : l;
        if (sc[sm] >= k) break;
        sc[idx] = sc[sm];
        bk[idx] = bk[sm];
        idx = sm;
    }
    sc[idx] = k;
    bk[idx] = b;
}

static inline void build_heap_32(uint16_t* sc, uint32_t* bk) {
    for (int32_t i = (int32_t)(KL / 2u) - 1; i >= 0; i--) {
        uint16_t k = sc[i];
        uint32_t b = bk[i];
        sift_down_32(sc, bk, (uint32_t)i, k, b);
    }
}

template <uint32_t R_ACT, uint32_t R_PER_STR, uint32_t PT_COLS>
FORCE_INLINE uint32_t gather_unique_phys(
    const volatile tt_l1_ptr uint32_t* pt_l1,
    const uint32_t* vlen,
    uint32_t b_base,
    uint32_t lp,
    uint32_t* uniq_p,
    uint8_t* uniq_m
) {
    uint32_t n_uniq = 0u;
    for (uint32_t r = 0; r < R_ACT; r++) {
        if (b_base >= vlen[r]) continue;
        const uint32_t lb = (R_PER_STR == 1u) ? r : (r / R_PER_STR);
        const uint32_t pp = pt_l1[lb * PT_COLS + lp];
        uint32_t found = n_uniq;
        for (uint32_t u = 0; u < n_uniq; u++) {
            if (uniq_p[u] == pp) {
                found = u;
                break;
            }
        }
        if (found == n_uniq) {
            uniq_p[n_uniq] = pp;
            uniq_m[n_uniq] = static_cast<uint8_t>(1u << r);
            n_uniq++;
        } else {
            uniq_m[found] |= static_cast<uint8_t>(1u << r);
        }
    }
    return n_uniq;
}

void kernel_main() {
    constexpr uint32_t ROLE      = get_compile_time_arg_val(0);
    constexpr uint32_t R_ACT     = get_compile_time_arg_val(1); // 1..8
    constexpr uint32_t R_PER_STR = get_compile_time_arg_val(2); // 1 or 8
    constexpr uint32_t W_B       = get_compile_time_arg_val(3); // R_ACT / R_PER_STR
    constexpr uint32_t NC        = get_compile_time_arg_val(4); // 110
    constexpr uint32_t TOPK_OUT  = get_compile_time_arg_val(5); // 512
    constexpr uint32_t PT_BYTES  = get_compile_time_arg_val(6);
    constexpr uint32_t PT_COLS   = PT_BYTES >> 2;

    constexpr uint32_t TB_BF16 = 2048u;
    constexpr uint32_t PB_K    = 4352u;
    constexpr uint32_t ROW_TXB = KL * sizeof(Cand); // 256 B

    constexpr auto q_a    = TensorAccessorArgs<7>();
    constexpr auto k_a    = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto vlen_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto out_a  = TensorAccessorArgs<vlen_a.next_compile_time_args_offset()>();
    constexpr auto pt_a   = TensorAccessorArgs<out_a.next_compile_time_args_offset()>();

    const uint32_t q_addr        = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr        = get_common_arg_val<uint32_t>(1);
    const uint32_t vlen_addr     = get_common_arg_val<uint32_t>(2);
    const uint32_t out_addr      = get_common_arg_val<uint32_t>(3);
    const uint32_t pt_addr       = get_common_arg_val<uint32_t>(20);
    const uint32_t base_stream_b = get_common_arg_val<uint32_t>(21);
    const uint32_t cid           = get_arg_val<uint32_t>(0);

    const auto vlenT = TensorAccessor(vlen_a, vlen_addr, 64u);
    const auto ptT   = TensorAccessor(pt_a,   pt_addr,   PT_BYTES);

    if constexpr (ROLE == 0) {
        CircularBuffer cv(cb_vlen0), cctl(cb_ctl), cq(cb_q), ck(cb_k), cpt(cb_pt0);
        cv.reserve_back(1);
        cpt.reserve_back(1);
        const uint32_t vl_l1 = cv.get_write_ptr();
        const uint32_t pt_l1 = cpt.get_write_ptr();
        noc_async_read(vlenT.get_noc_addr(0), vl_l1, 64u);
        for (uint32_t lb = 0; lb < W_B; lb++) {
            noc_async_read(ptT.get_noc_addr(base_stream_b + lb), pt_l1 + lb * PT_BYTES, PT_BYTES);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        uint32_t vlen[R_ACT];
        uint32_t vmax = 0u;
        const volatile tt_l1_ptr uint32_t* vp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(vl_l1);
        const volatile tt_l1_ptr uint32_t* pt_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pt_l1);
        for (uint32_t r = 0; r < R_ACT; r++) {
            vlen[r] = vp[r];
            if (vlen[r] > vmax) vmax = vlen[r];
        }
        const uint32_t bt_tot = (vmax + 31u) >> 5;

        // Pass 1: count exact total k_pages for this core (shared pages=1, divergent pages<=W_B)
        uint32_t my_total_k = 0u;
        uint32_t uniq_p[8];
        uint8_t  uniq_m[8];
        for (uint32_t bt = cid; bt < bt_tot; bt += NC) {
            my_total_k += gather_unique_phys<R_ACT, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt << 5, bt >> 3, uniq_p, uniq_m);
        }

        cctl.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr()) = my_total_k;
        asm volatile("fence" ::: "memory");
        cctl.push_back(1);
        if (my_total_k == 0u) return;

        // Read Q_pack (4 bf16 tiles = 8 KB) into cb_q
        const auto qT = TensorAccessor(q_a, q_addr, TB_BF16);
        cq.reserve_back(4);
        const uint32_t q_l1 = cq.get_write_ptr();
        for (uint32_t t = 0; t < 4u; t++) {
            noc_async_read(qT.get_noc_addr(t), q_l1 + t * TB_BF16, TB_BF16);
        }
        noc_async_read_barrier();
        cq.push_back(4);

        // Pass 2: stream k_pages in 4-page bursts (exact 16-tile stride matching compute!)
        const auto kT = TensorAccessor(k_a, k_addr, PB_K);
        uint32_t q_phys[4];
        uint32_t q_len = 0u;
        for (uint32_t bt = cid; bt < bt_tot; bt += NC) {
            const uint32_t sub = bt & 7u;
            const uint32_t n_u = gather_unique_phys<R_ACT, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt << 5, bt >> 3, uniq_p, uniq_m);
            for (uint32_t u = 0; u < n_u; u++) {
                q_phys[q_len++] = (uniq_p[u] << 3) | sub;
                if (q_len == 4u) {
                    ck.reserve_back(16);
                    const uint32_t k_l1 = ck.get_write_ptr();
                    for (uint32_t j = 0; j < 4u; j++) {
                        noc_async_read(kT.get_noc_addr(q_phys[j]), k_l1 + j * PB_K, PB_K);
                    }
                    noc_async_read_barrier();
                    ck.push_back(16);
                    q_len = 0u;
                }
            }
        }
        if (q_len > 0u) {
            ck.reserve_back(16);
            const uint32_t k_l1 = ck.get_write_ptr();
            for (uint32_t j = 0; j < q_len; j++) {
                noc_async_read(kT.get_noc_addr(q_phys[j]), k_l1 + j * PB_K, PB_K);
            }
            noc_async_read_barrier();
            ck.push_back(16);
        }
    } else {
        CircularBuffer cv(cb_vlen1), ctx(cb_tx), cmerge(cb_merge), csc(cb_sc), cpt(cb_pt1);
        const uint32_t merge_base = cmerge.get_write_ptr();
        if (cid < R_ACT) {
            cmerge.reserve_back(1);
        }

        cv.reserve_back(1);
        cpt.reserve_back(1);
        const uint32_t vl_l1 = cv.get_write_ptr();
        const uint32_t pt_l1 = cpt.get_write_ptr();
        noc_async_read(vlenT.get_noc_addr(0), vl_l1, 64u);
        for (uint32_t lb = 0; lb < W_B; lb++) {
            noc_async_read(ptT.get_noc_addr(base_stream_b + lb), pt_l1 + lb * PT_BYTES, PT_BYTES);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        uint32_t vlen[R_ACT];
        uint32_t vmax = 0u;
        const volatile tt_l1_ptr uint32_t* vp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(vl_l1);
        const volatile tt_l1_ptr uint32_t* pt_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pt_l1);
        for (uint32_t r = 0; r < R_ACT; r++) {
            vlen[r] = vp[r];
            if (vlen[r] > vmax) vmax = vlen[r];
        }
        const uint32_t bt_tot = (vmax + 31u) >> 5;

        uint16_t h_sc[R_ACT][KL];
        uint32_t h_bk[R_ACT][KL];
        uint32_t h_cnt[R_ACT];
        for (uint32_t r = 0; r < R_ACT; r++) h_cnt[r] = 0u;

        auto consume_burst = [&](const uint32_t* q_bt, const uint8_t* q_rm, uint32_t nb) {
            csc.wait_front(4);
            invalidate_l1_cache();
            const uint32_t sc_base = csc.get_read_ptr();
            for (uint32_t j = 0; j < nb; j++) {
                const uint32_t b_base = q_bt[j] << 5;
                const uint8_t  rmask  = q_rm[j];
                const uint32_t tile_addr = sc_base + j * TB_BF16;

                for (uint32_t r = 0; r < R_ACT; r++) {
                    if (((rmask >> r) & 1u) == 0u) continue;
                    const uint32_t vr = vlen[r];
                    if (b_base >= vr) continue;
                    const uint32_t rem  = vr - b_base;
                    const uint32_t lim  = (rem >= 32u) ? 32u : rem;
                    const uint32_t lim0 = (lim >= 16u) ? 16u : lim;
                    const uint32_t lim1 = (lim > 16u) ? (lim - 16u) : 0u;

                    uint16_t* sc_arr = h_sc[r];
                    uint32_t* bk_arr = h_bk[r];
                    uint32_t cnt = h_cnt[r];

                    const uint32_t* f0_32 = reinterpret_cast<const uint32_t*>(tile_addr + r * 32u);
                    const uint32_t* f1_32 = reinterpret_cast<const uint32_t*>(tile_addr + 512u + r * 32u);

                    if (cnt == KL && lim == 32u) {
                        uint16_t min_k = sc_arr[0];
#pragma GCC unroll 4
                        for (uint32_t p = 0; p < 8u; p++) {
                            const uint32_t w = f0_32[p];
                            const uint16_t k0 = raw_to_key(w & 0xFFFFu);
                            if (k0 > min_k) {
                                sift_down_32(sc_arr, bk_arr, 0u, k0, b_base + (p << 1));
                                min_k = sc_arr[0];
                            }
                            const uint16_t k1 = raw_to_key(w >> 16);
                            if (k1 > min_k) {
                                sift_down_32(sc_arr, bk_arr, 0u, k1, b_base + (p << 1) + 1u);
                                min_k = sc_arr[0];
                            }
                        }
#pragma GCC unroll 4
                        for (uint32_t p = 0; p < 8u; p++) {
                            const uint32_t w = f1_32[p];
                            const uint16_t k0 = raw_to_key(w & 0xFFFFu);
                            if (k0 > min_k) {
                                sift_down_32(sc_arr, bk_arr, 0u, k0, b_base + 16u + (p << 1));
                                min_k = sc_arr[0];
                            }
                            const uint16_t k1 = raw_to_key(w >> 16);
                            if (k1 > min_k) {
                                sift_down_32(sc_arr, bk_arr, 0u, k1, b_base + 16u + (p << 1) + 1u);
                                min_k = sc_arr[0];
                            }
                        }
                    } else {
                        const uint16_t* f0_16 = reinterpret_cast<const uint16_t*>(f0_32);
                        const uint16_t* f1_16 = reinterpret_cast<const uint16_t*>(f1_32);
                        for (uint32_t t = 0; t < lim0; t++) {
                            const uint16_t k = raw_to_key(f0_16[t]);
                            if (cnt < KL) {
                                sc_arr[cnt] = k;
                                bk_arr[cnt] = b_base + t;
                                cnt++;
                                if (cnt == KL) build_heap_32(sc_arr, bk_arr);
                            } else if (k > sc_arr[0]) {
                                sift_down_32(sc_arr, bk_arr, 0u, k, b_base + t);
                            }
                        }
                        for (uint32_t t = 0; t < lim1; t++) {
                            const uint16_t k = raw_to_key(f1_16[t]);
                            if (cnt < KL) {
                                sc_arr[cnt] = k;
                                bk_arr[cnt] = b_base + 16u + t;
                                cnt++;
                                if (cnt == KL) build_heap_32(sc_arr, bk_arr);
                            } else if (k > sc_arr[0]) {
                                sift_down_32(sc_arr, bk_arr, 0u, k, b_base + 16u + t);
                            }
                        }
                        h_cnt[r] = cnt;
                    }
                }
            }
            csc.pop_front(4);
        };

        uint32_t uniq_p[8];
        uint8_t  uniq_m[8];
        uint32_t q_bt[4];
        uint8_t  q_rm[4];
        uint32_t q_len = 0u;
        for (uint32_t bt = cid; bt < bt_tot; bt += NC) {
            const uint32_t n_u = gather_unique_phys<R_ACT, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt << 5, bt >> 3, uniq_p, uniq_m);
            for (uint32_t u = 0; u < n_u; u++) {
                q_bt[q_len] = bt;
                q_rm[q_len] = uniq_m[u];
                q_len++;
                if (q_len == 4u) {
                    consume_burst(q_bt, q_rm, 4u);
                    q_len = 0u;
                }
            }
        }
        if (q_len > 0u) {
            consume_burst(q_bt, q_rm, q_len);
        }

        // Pack local Top-32 candidates into cb_tx
        ctx.reserve_back(1);
        const uint32_t tx_base = ctx.get_write_ptr();
        for (uint32_t r = 0; r < R_ACT; r++) {
            volatile tt_l1_ptr Cand* dst_c = reinterpret_cast<volatile tt_l1_ptr Cand*>(tx_base + r * ROW_TXB);
            const uint32_t cnt = h_cnt[r];
            for (uint32_t k = 0; k < cnt; k++) {
                dst_c[k].blk = h_bk[r][k];
                dst_c[k].key = h_sc[r][k];
                dst_c[k].pad = 0u;
            }
            for (uint32_t k = cnt; k < KL; k++) {
                dst_c[k].blk = 0xFFFFFFFFu;
                dst_c[k].key = 0u;
                dst_c[k].pad = 0u;
            }
        }
        asm volatile("fence" ::: "memory");

        for (uint32_t r = 0; r < R_ACT; r++) {
            const uint32_t src_r = tx_base + r * ROW_TXB;
            if (cid == r) {
                const volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_r);
                volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(merge_base + cid * ROW_TXB);
                for (uint32_t w = 0; w < ROW_TXB / 4u; w++) d32[w] = s32[w];
            } else {
                const uint32_t mx = get_common_arg_val<uint32_t>(4u + 2u * r);
                const uint32_t my = get_common_arg_val<uint32_t>(5u + 2u * r);
                noc_async_write(src_r, get_noc_addr(mx, my, merge_base + cid * ROW_TXB), ROW_TXB);
            }
        }
        noc_async_write_barrier();
        for (uint32_t r = 0; r < R_ACT; r++) {
            if (cid != r) {
                const uint32_t mx = get_common_arg_val<uint32_t>(4u + 2u * r);
                const uint32_t my = get_common_arg_val<uint32_t>(5u + 2u * r);
                noc_semaphore_inc(get_noc_addr(mx, my, get_semaphore(SEM_MERGE)), 1);
            }
        }
        noc_async_atomic_barrier();

        if (cid >= R_ACT) return;

        // PARALLEL MERGE CORE r = cid (0..R_ACT-1): O(N) 2-Pass uint16 Radix Select
        volatile tt_l1_ptr uint32_t* sem_m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_MERGE));
        noc_semaphore_wait(sem_m, NC - 1u);
        noc_semaphore_set(sem_m, 0);
        invalidate_l1_cache();

        const Cand* cands = reinterpret_cast<const Cand*>(merge_base);
        const uint32_t n_act_w = (bt_tot < NC) ? bt_tot : NC;
        const uint32_t n_cand_act = n_act_w * KL;
        CircularBuffer coutl1(cb_outl1);
        coutl1.reserve_back(1);
        const uint32_t out_l1 = coutl1.get_write_ptr();
        volatile tt_l1_ptr uint32_t* out_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
        uint32_t* tie_b = reinterpret_cast<uint32_t*>(out_l1 + TOPK_OUT * 4u);

        uint16_t hist_hi[129];
        for (uint32_t b = 0; b < 129u; b++) hist_hi[b] = 0u;
        uint32_t n_valid = 0u;
        for (uint32_t i = 0; i < n_cand_act; i++) {
            const uint16_t k = cands[i].key;
            if (k != 0u) {
                hist_hi[k >> 8]++;
                n_valid++;
            }
        }

        if (n_valid <= TOPK_OUT) {
            uint32_t pos = 0u;
            for (uint32_t i = 0; i < n_cand_act; i++) {
                if (cands[i].key != 0u) out_b[pos++] = cands[i].blk;
            }
            while (pos < TOPK_OUT) out_b[pos++] = 0xFFFFFFFFu;
        } else {
            uint32_t acc = 0u;
            uint32_t hi_cut = 0u;
            for (int32_t b = 128; b >= 0; b--) {
                if (acc + hist_hi[b] >= TOPK_OUT) {
                    hi_cut = static_cast<uint32_t>(b);
                    break;
                }
                acc += hist_hi[b];
            }
            const uint32_t need_hi = TOPK_OUT - acc;

            uint16_t hist_lo[256];
            for (uint32_t b = 0; b < 256u; b++) hist_lo[b] = 0u;
            for (uint32_t i = 0; i < n_cand_act; i++) {
                const uint16_t k = cands[i].key;
                if (k != 0u && (static_cast<uint32_t>(k) >> 8) == hi_cut) {
                    hist_lo[k & 0xFFu]++;
                }
            }
            uint32_t acc2 = 0u;
            uint32_t lo_cut = 0u;
            for (int32_t b = 255; b >= 0; b--) {
                if (acc2 + hist_lo[b] >= need_hi) {
                    lo_cut = static_cast<uint32_t>(b);
                    break;
                }
                acc2 += hist_lo[b];
            }
            const uint16_t cut_key = static_cast<uint16_t>((hi_cut << 8) | lo_cut);

            uint32_t emitted = 0u;
            uint32_t n_ties  = 0u;
            for (uint32_t i = 0; i < n_cand_act; i++) {
                const uint16_t k = cands[i].key;
                if (k > cut_key) {
                    out_b[emitted++] = cands[i].blk;
                } else if (k == cut_key && n_ties < TOPK_OUT) {
                    tie_b[n_ties++] = cands[i].blk;
                }
            }
            for (uint32_t t = 0; emitted < TOPK_OUT && t < n_ties; t++) {
                out_b[emitted++] = tie_b[t];
            }
            while (emitted < TOPK_OUT) out_b[emitted++] = 0xFFFFFFFFu;
        }
        asm volatile("fence" ::: "memory");

        const auto outT = TensorAccessor(out_a, out_addr, TOPK_OUT * 4u);
        noc_async_write(out_l1, outT.get_noc_addr(cid), TOPK_OUT * 4u);
        noc_async_write_barrier();
    }
}
