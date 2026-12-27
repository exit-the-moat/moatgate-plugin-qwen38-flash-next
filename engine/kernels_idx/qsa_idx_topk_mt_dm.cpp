// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_topk_mt_dm.cpp: Dual-RISC Parallel 110-core 1-PASS multi-subgroup (R_ACT=1..512) Batched Lightning Indexer!
//   - Single DRAM read of pt_all/vlen/mxy by ROLE 0 -> shared via CB with ROLE 1 (2x less metadata traffic!)
//   - Dual-RISC split-subgroup scanning: ROLE 1 scans sg = 0..N_SG_LO-1 (cb_sc_lo) IN PARALLEL with
//     ROLE 0 scanning sg = N_SG_LO..N_SG-1 (cb_sc_hi) while overlapping next K-burst DRAM reads!
//   - 32-bit per-stream mask uniq_smask[W_B] (W_B <= 32, supports up to R_ACT=256+ with 4x faster dedup!)
//   - Multi-pass Dual-half parallel merge for R_ACT > 64 (64 rows/sub-pass per RISC on cores 0..63, disjoint
//     cb_merge slots + semaphores -> 1-wave R_ACT=256 with ZERO merge_xy_d changes and <450B RISC-V stack!)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#if defined(IDX_ANYHIT) && !defined(IDX_FPU_FAST)
#define IDX_FPU_FAST 1
#endif
#if defined(IDX_FPU_FAST) && !defined(IDX_FAST_SCAN)
#define IDX_FAST_SCAN 1
#endif
#if defined(IDX_FPU_MIN_K_OV)
constexpr uint32_t FPU_FAST_MIN_K = IDX_FPU_MIN_K_OV;
#elif defined(IDX_C_OPT)
constexpr uint32_t FPU_FAST_MIN_K = 8u;
#elif defined(IDX_OPT3)
constexpr uint32_t FPU_FAST_MIN_K = 4u;
#elif defined(IDX_ANYHIT) || defined(IDX_QMCAST)
constexpr uint32_t FPU_FAST_MIN_K = 6u;
#else
constexpr uint32_t FPU_FAST_MIN_K = 4u;
#endif
#ifdef IDX_MERGE_110C
constexpr uint32_t MXY_BYTES_C = 1024u;
#else
constexpr uint32_t MXY_BYTES_C = 512u;
#endif

constexpr uint32_t cb_q         = 0;
constexpr uint32_t cb_k         = 1;
constexpr uint32_t cb_ctl       = 2;
constexpr uint32_t cb_meta      = 3;  // shared metadata CB: vlen + mxy + sh_end + my_total_k
constexpr uint32_t cb_pt        = 4;  // shared pt_all CB (read ONCE by ROLE 0!)
constexpr uint32_t cb_tx        = 5;  // [R_ACT * 256] disjoint halves: ROLE 1 uses [0..R_LO), ROLE 0 uses [R_LO..R_ACT)
constexpr uint32_t cb_merge     = 6;  // [NC * 256] (or [2 * NC * 256] when R_ACT > 64)
constexpr uint32_t cb_outl1     = 7;  // [TOPK_OUT * 8] (or [2 * TOPK_OUT * 8] when R_ACT > 64)
constexpr uint32_t cb_heap      = 8;  // [R_ACT * 256] disjoint halves: ROLE 1 uses [0..R_LO), ROLE 0 uses [R_LO..R_ACT)
#ifdef IDX_FPU_FAST
constexpr uint32_t cb_th        = 9;  // [N_SG * 2048] live per-row bf16 thresholds (disjoint halves: ROLE 1 [0..N_SG_LO), ROLE 0 [N_SG_LO..N_SG))
constexpr uint32_t cb_eye       = 10; // [1 * 1088] bf8 broadcast eye[0..15, 0] = 1.0f
#endif
constexpr uint32_t cb_sc_lo     = 16;
constexpr uint32_t cb_sc_hi     = 17;
constexpr uint32_t SEM_MERGE_LO = 0;
constexpr uint32_t SEM_MERGE_HI = 1;
#ifndef IDX_KL
#define IDX_KL 32u
#endif
constexpr uint32_t KL           = IDX_KL;
constexpr uint32_t HEAP_BK_OFF  = (KL * 2u + 31u) & ~31u;
constexpr uint32_t HEAP_STRIDE  = (HEAP_BK_OFF + KL * 4u + 63u) & ~63u;
constexpr uint32_t ROW_TXB_C    = KL * 8u;

struct Cand {
    uint32_t blk;
    uint16_t key;
    uint16_t pad;
};

static FORCE_INLINE uint16_t raw_to_key(uint32_t raw16) {
    return (raw16 >= 0x7F80u) ? 1u : static_cast<uint16_t>(raw16 + 1u);
}

#define IDX_FUNC_ATTR FORCE_INLINE
#ifdef IDX_FPU_FAST
#define IDX_CONSUME_ATTR __attribute__((noinline))
#else
#define IDX_CONSUME_ATTR FORCE_INLINE
#endif

static IDX_FUNC_ATTR void sift_down_32(uint16_t* __restrict sc, uint32_t* __restrict bk, uint32_t idx, uint16_t k, uint32_t b, uint32_t kl_lim = KL) {
    while (true) {
        uint32_t l = (idx << 1) + 1u;
        if (l >= kl_lim) break;
        uint32_t r = l + 1u;
        uint32_t sm = (r < kl_lim && sc[r] < sc[l]) ? r : l;
        if (sc[sm] >= k) break;
        sc[idx] = sc[sm];
        bk[idx] = bk[sm];
        idx = sm;
    }
    sc[idx] = k;
    bk[idx] = b;
}

static IDX_FUNC_ATTR void build_heap_32(uint16_t* __restrict sc, uint32_t* __restrict bk, uint32_t kl_lim = KL) {
    for (int32_t i = static_cast<int32_t>(kl_lim >> 1) - 1; i >= 0; i--) {
        uint16_t k = sc[i];
        uint32_t b = bk[i];
        sift_down_32(sc, bk, static_cast<uint32_t>(i), k, b, kl_lim);
    }
}

#if defined(IDX_FPU_FAST) && !defined(IDX_ANYHIT)
// Fused De Bruijn ctz32 -> actual column index col_idx = (bit&16) | ((bit&7)<<1) | ((bit>>3)&1)!
static constexpr uint8_t DEBRUIJN_COL[32] = {
    0,  2, 25,  4, 27, 13, 17,  6, 29, 28, 24, 15, 19, 18,  8,  1,
   31, 23, 11, 30, 26, 22, 16, 14, 21,  9, 20, 12,  7, 10,  5,  3
};

static FORCE_INLINE uint32_t fast_ctz_col(uint32_t v) {
    return DEBRUIJN_COL[((v & static_cast<uint32_t>(-static_cast<int32_t>(v))) * 0x077CB531u) >> 27];
}
#endif

#ifdef IDX_FAST_SCAN
// Pure-RISC-V SWAR slow path (noinline to keep hot scan loop tiny & register-clean).
// Mathematically 100.000% bit-exact for all 2^32 uint32 words and min_raw in [0, 0x7F7F].
static __attribute__((noinline)) void scan_face_slow(
    const uint32_t* __restrict f_32,
    uint16_t* __restrict sc_arr,
    uint32_t* __restrict bk_arr,
    uint32_t b_base,
    uint32_t& min_raw,
    uint32_t& m2,
    uint32_t kl_lim = KL
) {
    for (uint32_t p = 0; p < 8u; p++) {
        const uint32_t w = f_32[p];
        if (__builtin_expect(((m2 - w) & 0x80008000u) != 0x80008000u, 0)) {
            const uint32_t lo = w & 0xFFFFu;
            if (lo > min_raw && lo < 0x7F80u) {
                sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(lo + 1u), b_base + (p << 1), kl_lim);
                min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                const uint32_t m1 = min_raw | 0x8000u;
                m2 = (m1 << 16) | m1;
            }
            const uint32_t hi = w >> 16;
            if (hi > min_raw && hi < 0x7F80u) {
                sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(hi + 1u), b_base + (p << 1) + 1u, kl_lim);
                min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                const uint32_t m1 = min_raw | 0x8000u;
                m2 = (m1 << 16) | m1;
            }
        }
    }
}

static FORCE_INLINE void scan_face_swar(
    const uint32_t* __restrict f_32,
    uint16_t* __restrict sc_arr,
    uint32_t* __restrict bk_arr,
    uint32_t b_base,
    uint32_t& min_raw,
    uint32_t& m2,
    uint32_t kl_lim = KL
) {
    const uint32_t a0 = (m2 - f_32[0]) & (m2 - f_32[1]);
    const uint32_t a1 = (m2 - f_32[2]) & (m2 - f_32[3]);
    const uint32_t a2 = (m2 - f_32[4]) & (m2 - f_32[5]);
    const uint32_t a3 = (m2 - f_32[6]) & (m2 - f_32[7]);
    if (__builtin_expect(((a0 & a1 & a2 & a3) & 0x80008000u) != 0x80008000u, 0)) {
        scan_face_slow(f_32, sc_arr, bk_arr, b_base, min_raw, m2, kl_lim);
    }
}
#endif

template <uint32_t W_B, uint32_t PT_COLS>
static FORCE_INLINE uint32_t compute_shared_bt_lim(const uint32_t* pt_l1, uint32_t vmin) {
    const uint32_t full_pages = vmin >> 8;
    uint32_t sp = 0u;
    for (; sp < full_pages; sp++) {
        const uint32_t p0 = pt_l1[sp];
        bool same = true;
        for (uint32_t lb = 1u; lb < W_B; lb++) {
            if (pt_l1[lb * PT_COLS + sp] != p0) {
                same = false;
                break;
            }
        }
        if (!same) break;
    }
    return sp << 3;
}

template <uint32_t W_B, uint32_t R_PER_STR, uint32_t PT_COLS>
static IDX_FUNC_ATTR uint32_t gather_unique_phys_mt(
    const uint32_t* pt_l1,
    const uint32_t* vlen,
    uint32_t b_base,
    uint32_t lp,
    uint32_t* uniq_p,
    uint32_t* uniq_smask
) {
    uint32_t n_uniq = 0u;
    for (uint32_t lb = 0; lb < W_B; lb++) {
        // Within stream lb, pos = p0 + r is monotonically increasing so the last row has max vlen.
        if (b_base >= vlen[(lb + 1u) * R_PER_STR - 1u]) continue;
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
            uniq_smask[n_uniq] = (1u << lb);
            n_uniq++;
        } else {
            uniq_smask[found] |= (1u << lb);
        }
    }
    return n_uniq;
}

template <uint32_t R_START, uint32_t R_END, uint32_t SG_START, uint32_t SG_COUNT>
static IDX_CONSUME_ATTR void consume_burst_shared_half(
    CircularBuffer& csc,
    uint8_t* hp_base,
    uint8_t* h_cnt,
    const uint32_t* q_bt,
    uint32_t nb,
    uint32_t th_base = 0u,
    bool has_mask = true,
    uint32_t kl_lim = KL
) {
#ifndef IDX_KL_ADAPT
    (void)kl_lim;
    constexpr uint32_t kl_act = KL;
#else
    const uint32_t kl_act = kl_lim;
#endif
    constexpr uint32_t TB_BF16 = 2048u;
    for (uint32_t sgi = 0; sgi < SG_COUNT; sgi++) {
        const uint32_t sg = SG_START + sgi;
        csc.wait_front(4);
#ifdef IDX_FAST_SCAN
        // cb_sc has max(8, min(16, SG_COUNT) * 4) tiles -> up to 16 subgroups per burst are disjoint in L1!
        // Invalidate D-cache ONCE per 16-subgroup window so hp_base & metadata stay warm!
        if ((sgi & 15u) == 0u) invalidate_l1_cache();
#else
        invalidate_l1_cache();
#endif
        const uint32_t sc_base = csc.get_read_ptr();
        const uint32_t r_base = sg * 8u;
        const uint32_t r_lim  = (r_base + 8u <= R_END) ? 8u : (R_END - r_base);
#ifdef IDX_FPU_FAST
        volatile tt_l1_ptr uint16_t* th_sg = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(th_base + sg * TB_BF16);
        uint32_t any_th_upd = 0u;
#endif

        for (uint32_t lr = 0; lr < r_lim; lr++) {
            const uint32_t r = r_base + lr;
            uint16_t* __restrict sc_arr = reinterpret_cast<uint16_t*>(hp_base + r * HEAP_STRIDE);
            uint32_t* __restrict bk_arr = reinterpret_cast<uint32_t*>(hp_base + r * HEAP_STRIDE + HEAP_BK_OFF);
            uint32_t cnt = h_cnt[r - R_START];
#ifdef IDX_FAST_SCAN
            uint32_t min_raw = 0u;
            uint32_t m2 = 0x80008000u;
#ifdef IDX_FPU_FAST
            uint32_t min_raw_start = 0xFFFFFFFFu;
#endif
            if (__builtin_expect(cnt == kl_act, 1)) {
                min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                const uint32_t m1 = min_raw | 0x8000u;
                m2 = (m1 << 16) | m1;
#ifdef IDX_FPU_FAST
                min_raw_start = min_raw;
#endif
            }
#endif

            for (uint32_t j = 0; j < nb; j++) {
                const uint32_t b_base = q_bt[j] << 5;
                const uint32_t tile_addr = sc_base + j * TB_BF16;
                const uint32_t* __restrict f0_32 = reinterpret_cast<const uint32_t*>(tile_addr + lr * 32u);
                const uint32_t* __restrict f1_32 = reinterpret_cast<const uint32_t*>(tile_addr + 512u + lr * 32u);

                if (__builtin_expect(cnt == kl_act, 1)) {
#ifdef IDX_ANYHIT
                    if (has_mask) {
                        const uint32_t m_addr = tile_addr + (8u + lr) * 32u;
                        if (__builtin_expect(*reinterpret_cast<const uint16_t*>(m_addr) == 0u, 1)) continue;
                    }
                    scan_face_swar(f0_32, sc_arr, bk_arr, b_base, min_raw, m2, kl_act);
                    scan_face_swar(f1_32, sc_arr, bk_arr, b_base + 16u, min_raw, m2, kl_act);
#elif defined(IDX_FPU_FAST)
                    if (has_mask) {
                        // Hardware SFPU 1-load zero-skip + De Bruijn ctz direct hit jump!
                        const uint32_t m_addr = tile_addr + (8u + lr) * 32u;
                        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(m_addr);
                        if (__builtin_expect((w0 & 0xFFFFu) == 0u, 1)) continue;
                        const uint32_t* m32 = reinterpret_cast<const uint32_t*>(m_addr);
                        uint32_t bm = (w0 & 0xFFu)
                                    | ((m32[1] & 0xFFu) << 8)
                                    | ((m32[2] & 0xFFu) << 16)
                                    | ((m32[3] & 0xFFu) << 24);
                        if (__builtin_expect(bm == 0xFFFFFFFFu, 0)) {
                            scan_face_swar(f0_32, sc_arr, bk_arr, b_base, min_raw, m2, kl_act);
                            scan_face_swar(f1_32, sc_arr, bk_arr, b_base + 16u, min_raw, m2, kl_act);
                        } else {
                            while (bm) {
                                const uint32_t col_idx = fast_ctz_col(bm);
                                bm &= bm - 1u;
                                const uint32_t sc_off = ((col_idx & 16u) << 5) + lr * 32u + ((col_idx & 15u) << 1);
                                const uint32_t raw = *reinterpret_cast<const uint16_t*>(tile_addr + sc_off);
                                if (raw > min_raw && raw < 0x7F80u) {
                                    sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(raw + 1u), b_base + col_idx, kl_act);
                                    min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                                    const uint32_t m1 = min_raw | 0x8000u;
                                    m2 = (m1 << 16) | m1;
                                }
                            }
                        }
                    } else {
                        scan_face_swar(f0_32, sc_arr, bk_arr, b_base, min_raw, m2, kl_act);
                        scan_face_swar(f1_32, sc_arr, bk_arr, b_base + 16u, min_raw, m2, kl_act);
                    }
#elif defined(IDX_FAST_SCAN)
                    scan_face_swar(f0_32, sc_arr, bk_arr, b_base, min_raw, m2, kl_act);
                    scan_face_swar(f1_32, sc_arr, bk_arr, b_base + 16u, min_raw, m2, kl_act);
#else
                    uint32_t min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
#pragma GCC unroll 8
                    for (uint32_t p = 0; p < 8u; p++) {
                        const uint32_t w = f0_32[p];
                        const uint32_t lo = w & 0xFFFFu;
                        if (__builtin_expect(lo > min_raw, 0)) {
                            if (__builtin_expect(lo < 0x7F80u, 1)) {
                                sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(lo + 1u), b_base + (p << 1), kl_act);
                                min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                            }
                        }
                        const uint32_t hi = w >> 16;
                        if (__builtin_expect(hi > min_raw, 0)) {
                            if (__builtin_expect(hi < 0x7F80u, 1)) {
                                sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(hi + 1u), b_base + (p << 1) + 1u, kl_act);
                                min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                            }
                        }
                    }
#pragma GCC unroll 8
                    for (uint32_t p = 0; p < 8u; p++) {
                        const uint32_t w = f1_32[p];
                        const uint32_t lo = w & 0xFFFFu;
                        if (__builtin_expect(lo > min_raw, 0)) {
                            if (__builtin_expect(lo < 0x7F80u, 1)) {
                                sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(lo + 1u), b_base + 16u + (p << 1), kl_act);
                                min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                            }
                        }
                        const uint32_t hi = w >> 16;
                        if (__builtin_expect(hi > min_raw, 0)) {
                            if (__builtin_expect(hi < 0x7F80u, 1)) {
                                sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(hi + 1u), b_base + 16u + (p << 1) + 1u, kl_act);
                                min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                            }
                        }
                    }
#endif
                } else {
                    const uint16_t* f0_16 = reinterpret_cast<const uint16_t*>(f0_32);
                    const uint16_t* f1_16 = reinterpret_cast<const uint16_t*>(f1_32);
#ifndef IDX_KL_ADAPT
                    if constexpr (KL == 32u) {
                        for (uint32_t t = 0; t < 16u; t++) {
                            sc_arr[t] = raw_to_key(f0_16[t]);
                            bk_arr[t] = b_base + t;
                            sc_arr[16u + t] = raw_to_key(f1_16[t]);
                            bk_arr[16u + t] = b_base + 16u + t;
                        }
                        build_heap_32(sc_arr, bk_arr);
                        cnt = KL;
#ifdef IDX_FAST_SCAN
                        min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                        const uint32_t m1 = min_raw | 0x8000u;
                        m2 = (m1 << 16) | m1;
#endif
                    } else if constexpr (KL == 16u) {
                        for (uint32_t t = 0; t < 16u; t++) {
                            sc_arr[t] = raw_to_key(f0_16[t]);
                            bk_arr[t] = b_base + t;
                        }
                        build_heap_32(sc_arr, bk_arr);
                        cnt = KL;
#ifdef IDX_FAST_SCAN
                        min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                        const uint32_t m1 = min_raw | 0x8000u;
                        m2 = (m1 << 16) | m1;
                        scan_face_swar(f1_32, sc_arr, bk_arr, b_base + 16u, min_raw, m2);
#else
                        for (uint32_t t = 0; t < 16u; t++) {
                            const uint16_t k = raw_to_key(f1_16[t]);
                            if (k > sc_arr[0]) sift_down_32(sc_arr, bk_arr, 0u, k, b_base + 16u + t);
                        }
#endif
                    } else
#endif
                    {
                        for (uint32_t t = 0; t < 16u; t++) {
                            const uint16_t k = raw_to_key(f0_16[t]);
                            if (cnt < kl_act) {
                                sc_arr[cnt] = k; bk_arr[cnt] = b_base + t; cnt++;
                                if (cnt == kl_act) build_heap_32(sc_arr, bk_arr, kl_act);
                            } else if (k > sc_arr[0]) {
                                sift_down_32(sc_arr, bk_arr, 0u, k, b_base + t, kl_act);
                            }
                        }
                        for (uint32_t t = 0; t < 16u; t++) {
                            const uint16_t k = raw_to_key(f1_16[t]);
                            if (cnt < kl_act) {
                                sc_arr[cnt] = k; bk_arr[cnt] = b_base + 16u + t; cnt++;
                                if (cnt == kl_act) build_heap_32(sc_arr, bk_arr, kl_act);
                            } else if (k > sc_arr[0]) {
                                sift_down_32(sc_arr, bk_arr, 0u, k, b_base + 16u + t, kl_act);
                            }
                        }
#ifdef IDX_FAST_SCAN
                        if (cnt == kl_act) {
                            min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                            const uint32_t m1 = min_raw | 0x8000u;
                            m2 = (m1 << 16) | m1;
                        }
#endif
                    }
                }
            }
            h_cnt[r - R_START] = static_cast<uint8_t>(cnt);
#ifdef IDX_FPU_FAST
            if (th_base != 0u && cnt == kl_act && min_raw != min_raw_start) {
                th_sg[lr * 16u] = static_cast<uint16_t>(min_raw);
                any_th_upd = 1u;
            }
#endif
        }
#ifdef IDX_FPU_FAST
        if (any_th_upd) {
            asm volatile("fence" ::: "memory");
        }
#endif
        csc.pop_front(4);
    }
}

template <uint32_t R_START, uint32_t R_END, uint32_t SG_START, uint32_t SG_COUNT, uint32_t R_PER_STR>
static IDX_CONSUME_ATTR void consume_burst_gen_half(
    CircularBuffer& csc,
    uint8_t* hp_base,
    uint8_t* h_cnt,
    const uint32_t* vlen,
    const uint32_t* q_bt,
    const uint32_t* q_smask,
    uint32_t nb,
    uint32_t th_base = 0u,
    bool has_mask = true,
    uint32_t kl_lim = KL
) {
#ifndef IDX_KL_ADAPT
    (void)kl_lim;
    constexpr uint32_t kl_act = KL;
#else
    const uint32_t kl_act = kl_lim;
#endif
    constexpr uint32_t TB_BF16 = 2048u;
    for (uint32_t sgi = 0; sgi < SG_COUNT; sgi++) {
        const uint32_t sg = SG_START + sgi;
        csc.wait_front(4);
#ifdef IDX_FAST_SCAN
        if ((sgi & 15u) == 0u) invalidate_l1_cache();
#else
        invalidate_l1_cache();
#endif
        const uint32_t sc_base = csc.get_read_ptr();
        const uint32_t r_base = sg * 8u;
        const uint32_t r_lim  = (r_base + 8u <= R_END) ? 8u : (R_END - r_base);
        const uint32_t lb_lo  = (R_PER_STR == 1u) ? r_base : (r_base / R_PER_STR);
        const uint32_t lb_hi  = (R_PER_STR == 1u) ? (r_base + r_lim - 1u) : ((r_base + r_lim - 1u) / R_PER_STR);
        const uint32_t n_lb   = lb_hi - lb_lo + 1u;
        const uint32_t sg_smask = (n_lb >= 32u) ? 0xFFFFFFFFu : (((1u << n_lb) - 1u) << lb_lo);
#ifdef IDX_FPU_FAST
        volatile tt_l1_ptr uint16_t* th_sg = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(th_base + sg * TB_BF16);
        uint32_t any_th_upd = 0u;
#endif

        for (uint32_t j = 0; j < nb; j++) {
            const uint32_t sm = q_smask[j];
            if ((sm & sg_smask) == 0u) continue;
            const uint32_t b_base = q_bt[j] << 5;
            const uint32_t tile_addr = sc_base + j * TB_BF16;

            for (uint32_t lr = 0; lr < r_lim; lr++) {
                const uint32_t r = r_base + lr;
                const uint32_t lb = (R_PER_STR == 1u) ? r : (r / R_PER_STR);
                if (((sm >> lb) & 1u) == 0u) continue;
                const uint32_t vr = vlen[r];
                if (b_base >= vr) continue;
                const uint32_t rem  = vr - b_base;
                const uint32_t lim  = (rem >= 32u) ? 32u : rem;
                const uint32_t lim0 = (lim >= 16u) ? 16u : lim;
                const uint32_t lim1 = (lim > 16u) ? (lim - 16u) : 0u;

                uint16_t* __restrict sc_arr = reinterpret_cast<uint16_t*>(hp_base + r * HEAP_STRIDE);
                uint32_t* __restrict bk_arr = reinterpret_cast<uint32_t*>(hp_base + r * HEAP_STRIDE + HEAP_BK_OFF);
                uint32_t cnt = h_cnt[r - R_START];

                const uint32_t* f0_32 = reinterpret_cast<const uint32_t*>(tile_addr + lr * 32u);
                const uint32_t* f1_32 = reinterpret_cast<const uint32_t*>(tile_addr + 512u + lr * 32u);

#ifdef IDX_ANYHIT
                if (cnt == kl_act && has_mask) {
                    const uint32_t m_addr = tile_addr + (8u + lr) * 32u;
                    if (__builtin_expect(*reinterpret_cast<const uint16_t*>(m_addr) == 0u, 1)) continue;
                    uint32_t min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                    const uint32_t min_raw_0 = min_raw;
                    if (__builtin_expect(lim == 32u, 1)) {
                        const uint32_t m1 = min_raw | 0x8000u;
                        uint32_t m2 = (m1 << 16) | m1;
                        scan_face_swar(f0_32, sc_arr, bk_arr, b_base, min_raw, m2, kl_act);
                        scan_face_swar(f1_32, sc_arr, bk_arr, b_base + 16u, min_raw, m2, kl_act);
                    } else {
                        const uint16_t* f0_16 = reinterpret_cast<const uint16_t*>(f0_32);
                        const uint16_t* f1_16 = reinterpret_cast<const uint16_t*>(f1_32);
                        for (uint32_t t = 0; t < lim0; t++) {
                            const uint32_t raw = f0_16[t];
                            if (raw > min_raw && raw < 0x7F80u) {
                                sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(raw + 1u), b_base + t, kl_act);
                                min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                            }
                        }
                        for (uint32_t t = 0; t < lim1; t++) {
                            const uint32_t raw = f1_16[t];
                            if (raw > min_raw && raw < 0x7F80u) {
                                sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(raw + 1u), b_base + 16u + t, kl_act);
                                min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                            }
                        }
                    }
                    if (th_base != 0u && min_raw != min_raw_0) {
                        th_sg[lr * 16u] = static_cast<uint16_t>(min_raw);
                        any_th_upd = 1u;
                    }
                } else if (cnt == kl_act && lim == 32u) {
                    uint32_t min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                    const uint32_t min_raw_0 = min_raw;
                    const uint32_t m1 = min_raw | 0x8000u;
                    uint32_t m2 = (m1 << 16) | m1;
                    scan_face_swar(f0_32, sc_arr, bk_arr, b_base, min_raw, m2, kl_act);
                    scan_face_swar(f1_32, sc_arr, bk_arr, b_base + 16u, min_raw, m2, kl_act);
                    if (th_base != 0u && min_raw != min_raw_0) {
                        th_sg[lr * 16u] = static_cast<uint16_t>(min_raw);
                        any_th_upd = 1u;
                    }
                } else {
                    const uint16_t* f0_16 = reinterpret_cast<const uint16_t*>(f0_32);
                    const uint16_t* f1_16 = reinterpret_cast<const uint16_t*>(f1_32);
                    for (uint32_t t = 0; t < lim0; t++) {
                        const uint16_t k = raw_to_key(f0_16[t]);
                        if (cnt < kl_act) {
                            sc_arr[cnt] = k; bk_arr[cnt] = b_base + t; cnt++;
                            if (cnt == kl_act) build_heap_32(sc_arr, bk_arr, kl_act);
                        } else if (k > sc_arr[0]) {
                            sift_down_32(sc_arr, bk_arr, 0u, k, b_base + t, kl_act);
                        }
                    }
                    for (uint32_t t = 0; t < lim1; t++) {
                        const uint16_t k = raw_to_key(f1_16[t]);
                        if (cnt < kl_act) {
                            sc_arr[cnt] = k; bk_arr[cnt] = b_base + 16u + t; cnt++;
                            if (cnt == kl_act) build_heap_32(sc_arr, bk_arr, kl_act);
                        } else if (k > sc_arr[0]) {
                            sift_down_32(sc_arr, bk_arr, 0u, k, b_base + 16u + t, kl_act);
                        }
                    }
                    h_cnt[r - R_START] = static_cast<uint8_t>(cnt);
                    if (th_base != 0u && cnt == kl_act) {
                        th_sg[lr * 16u] = static_cast<uint16_t>(static_cast<uint32_t>(sc_arr[0]) - 1u);
                        any_th_upd = 1u;
                    }
                }
#elif defined(IDX_FPU_FAST)
                if (cnt == kl_act && has_mask) {
                    const uint32_t m_addr = tile_addr + (8u + lr) * 32u;
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(m_addr);
                    if (__builtin_expect((w0 & 0xFFFFu) == 0u, 1)) continue;
                    uint32_t min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                    const uint32_t min_raw_0 = min_raw;
                    const uint32_t* m32 = reinterpret_cast<const uint32_t*>(m_addr);
                    uint32_t bm = (w0 & 0xFFu)
                                | ((m32[1] & 0xFFu) << 8)
                                | ((m32[2] & 0xFFu) << 16)
                                | ((m32[3] & 0xFFu) << 24);
                    if (__builtin_expect(bm == 0xFFFFFFFFu && lim == 32u, 0)) {
                        const uint32_t m1 = min_raw | 0x8000u;
                        uint32_t m2 = (m1 << 16) | m1;
                        scan_face_swar(f0_32, sc_arr, bk_arr, b_base, min_raw, m2, kl_act);
                        scan_face_swar(f1_32, sc_arr, bk_arr, b_base + 16u, min_raw, m2, kl_act);
                    } else {
                        while (bm) {
                            const uint32_t col_idx = fast_ctz_col(bm);
                            bm &= bm - 1u;
                            if (__builtin_expect(col_idx >= lim, 0)) continue;
                            const uint32_t sc_off = ((col_idx & 16u) << 5) + lr * 32u + ((col_idx & 15u) << 1);
                            const uint32_t raw = *reinterpret_cast<const uint16_t*>(tile_addr + sc_off);
                            if (raw > min_raw && raw < 0x7F80u) {
                                sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(raw + 1u), b_base + col_idx, kl_act);
                                min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                            }
                        }
                    }
                    if (th_base != 0u && min_raw != min_raw_0) {
                        th_sg[lr * 16u] = static_cast<uint16_t>(min_raw);
                        any_th_upd = 1u;
                    }
                } else if (cnt == kl_act && lim == 32u) {
                    uint32_t min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
                    const uint32_t min_raw_0 = min_raw;
                    const uint32_t m1 = min_raw | 0x8000u;
                    uint32_t m2 = (m1 << 16) | m1;
                    scan_face_swar(f0_32, sc_arr, bk_arr, b_base, min_raw, m2, kl_act);
                    scan_face_swar(f1_32, sc_arr, bk_arr, b_base + 16u, min_raw, m2, kl_act);
                    if (th_base != 0u && min_raw != min_raw_0) {
                        th_sg[lr * 16u] = static_cast<uint16_t>(min_raw);
                        any_th_upd = 1u;
                    }
                } else {
                    const uint16_t* f0_16 = reinterpret_cast<const uint16_t*>(f0_32);
                    const uint16_t* f1_16 = reinterpret_cast<const uint16_t*>(f1_32);
                    for (uint32_t t = 0; t < lim0; t++) {
                        const uint16_t k = raw_to_key(f0_16[t]);
                        if (cnt < kl_act) {
                            sc_arr[cnt] = k; bk_arr[cnt] = b_base + t; cnt++;
                            if (cnt == kl_act) build_heap_32(sc_arr, bk_arr, kl_act);
                        } else if (k > sc_arr[0]) {
                            sift_down_32(sc_arr, bk_arr, 0u, k, b_base + t, kl_act);
                        }
                    }
                    for (uint32_t t = 0; t < lim1; t++) {
                        const uint16_t k = raw_to_key(f1_16[t]);
                        if (cnt < kl_act) {
                            sc_arr[cnt] = k; bk_arr[cnt] = b_base + 16u + t; cnt++;
                            if (cnt == kl_act) build_heap_32(sc_arr, bk_arr, kl_act);
                        } else if (k > sc_arr[0]) {
                            sift_down_32(sc_arr, bk_arr, 0u, k, b_base + 16u + t, kl_act);
                        }
                    }
                    h_cnt[r - R_START] = static_cast<uint8_t>(cnt);
                    if (th_base != 0u && cnt == kl_act) {
                        th_sg[lr * 16u] = static_cast<uint16_t>(static_cast<uint32_t>(sc_arr[0]) - 1u);
                        any_th_upd = 1u;
                    }
                }
#else
                if (cnt == kl_act && lim == 32u) {
                    uint32_t min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u;
#ifdef IDX_FAST_SCAN
                    const uint32_t m1 = min_raw | 0x8000u;
                    uint32_t m2 = (m1 << 16) | m1;
                    scan_face_swar(f0_32, sc_arr, bk_arr, b_base, min_raw, m2, kl_act);
                    scan_face_swar(f1_32, sc_arr, bk_arr, b_base + 16u, min_raw, m2, kl_act);
#else
                    for (uint32_t p = 0; p < 8u; p++) {
                        const uint32_t w = f0_32[p];
                        const uint32_t lo = w & 0xFFFFu;
                        if (lo > min_raw && lo < 0x7F80u) { sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(lo + 1u), b_base + (p << 1), kl_act); min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u; }
                        const uint32_t hi = w >> 16;
                        if (hi > min_raw && hi < 0x7F80u) { sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(hi + 1u), b_base + (p << 1) + 1u, kl_act); min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u; }
                    }
                    for (uint32_t p = 0; p < 8u; p++) {
                        const uint32_t w = f1_32[p];
                        const uint32_t lo = w & 0xFFFFu;
                        if (lo > min_raw && lo < 0x7F80u) { sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(lo + 1u), b_base + 16u + (p << 1), kl_act); min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u; }
                        const uint32_t hi = w >> 16;
                        if (hi > min_raw && hi < 0x7F80u) { sift_down_32(sc_arr, bk_arr, 0u, static_cast<uint16_t>(hi + 1u), b_base + 16u + (p << 1) + 1u, kl_act); min_raw = static_cast<uint32_t>(sc_arr[0]) - 1u; }
                    }
#endif
                } else {
                    const uint16_t* f0_16 = reinterpret_cast<const uint16_t*>(f0_32);
                    const uint16_t* f1_16 = reinterpret_cast<const uint16_t*>(f1_32);
                    for (uint32_t t = 0; t < lim0; t++) {
                        const uint16_t k = raw_to_key(f0_16[t]);
                        if (cnt < kl_act) {
                            sc_arr[cnt] = k; bk_arr[cnt] = b_base + t; cnt++;
                            if (cnt == kl_act) build_heap_32(sc_arr, bk_arr, kl_act);
                        } else if (k > sc_arr[0]) {
                            sift_down_32(sc_arr, bk_arr, 0u, k, b_base + t, kl_act);
                        }
                    }
                    for (uint32_t t = 0; t < lim1; t++) {
                        const uint16_t k = raw_to_key(f1_16[t]);
                        if (cnt < kl_act) {
                            sc_arr[cnt] = k; bk_arr[cnt] = b_base + 16u + t; cnt++;
                            if (cnt == kl_act) build_heap_32(sc_arr, bk_arr, kl_act);
                        } else if (k > sc_arr[0]) {
                            sift_down_32(sc_arr, bk_arr, 0u, k, b_base + 16u + t, kl_act);
                        }
                    }
                    h_cnt[r - R_START] = static_cast<uint8_t>(cnt);
                }
#endif
            }
        }
#ifdef IDX_FPU_FAST
        if (any_th_upd) {
            asm volatile("fence" ::: "memory");
        }
#endif
        csc.pop_front(4);
    }
}

template <uint32_t R_START, uint32_t R_END, uint32_t M_BASE, uint32_t SEM_BASE, uint32_t NC, uint32_t TOPK_OUT, bool HI_STAGGER = false, typename OutT>
static IDX_FUNC_ATTR void scatter_and_merge_half(
    uint32_t cid,
    uint32_t bt_tot,
    uint32_t row0_out,
    uint8_t* hp_base,
    const uint8_t* h_cnt,
    uint32_t tx_base,
    uint32_t merge_ptr,
    uint32_t out_ptr,
    const uint32_t* mxy_ptr,
    const OutT& outT,
    uint32_t kl_lim = KL
) {
#ifndef IDX_KL_ADAPT
    (void)kl_lim;
    constexpr uint32_t kl_act = KL;
#else
    const uint32_t kl_act = kl_lim;
#endif
    constexpr uint32_t ROW_TXB = KL * sizeof(Cand);
    const uint32_t row_txb_act = kl_act * sizeof(Cand);
    constexpr uint32_t R_CNT   = R_END - R_START;
#ifdef IDX_MERGE_110C
    constexpr uint32_t MERGE_W = NC;
#else
    constexpr uint32_t MERGE_W = 64u;
#endif
    constexpr uint32_t N_MPASS = (R_CNT + MERGE_W - 1u) / MERGE_W;
    const uint32_t n_act_w = (bt_tot < NC) ? bt_tot : NC;

#ifdef IDX_OPT3
    const bool do_send = (cid < n_act_w);
#else
    constexpr bool do_send = true;
#endif
    if (do_send) {
        for (uint32_t ri = 0; ri < R_CNT; ri++) {
            const uint32_t r = R_START + ri;
            const uint16_t* sc_arr = reinterpret_cast<const uint16_t*>(hp_base + r * HEAP_STRIDE);
            const uint32_t* bk_arr = reinterpret_cast<const uint32_t*>(hp_base + r * HEAP_STRIDE + HEAP_BK_OFF);
            volatile tt_l1_ptr Cand* dst_c = reinterpret_cast<volatile tt_l1_ptr Cand*>(tx_base + r * ROW_TXB);
            const uint32_t cnt = h_cnt[ri];
            for (uint32_t k = 0; k < cnt; k++) {
                dst_c[k].blk = bk_arr[k];
                dst_c[k].key = sc_arr[k];
                dst_c[k].pad = 0u;
            }
            for (uint32_t k = cnt; k < kl_act; k++) {
                dst_c[k].blk = 0xFFFFFFFFu;
                dst_c[k].key = 0u;
                dst_c[k].pad = 0u;
            }
        }
        asm volatile("fence" ::: "memory");

        // Staggered NOC scatter across all N_MPASS sub-passes into disjoint cb_merge slots!
        for (uint32_t mp = 0u; mp < N_MPASS; mp++) {
            const uint32_t ri0 = mp * MERGE_W;
            const uint32_t p_cnt = (ri0 + MERGE_W <= R_CNT) ? MERGE_W : (R_CNT - ri0);
            const uint32_t m_base_p = HI_STAGGER ? (NC - p_cnt) : M_BASE;
            const uint32_t m_dst_base = merge_ptr + mp * NC * ROW_TXB;
            for (uint32_t step = 0u; step < p_cnt; step++) {
                const uint32_t lri = (cid + step) % p_cnt;
                const uint32_t r   = R_START + ri0 + lri;
                const uint32_t mc  = m_base_p + lri;
                const uint32_t src_r = tx_base + r * ROW_TXB;
                if (cid == mc) {
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src_r);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(m_dst_base + cid * row_txb_act);
                    for (uint32_t w = 0; w < (row_txb_act >> 2); w++) d32[w] = s32[w];
                } else {
                    const uint32_t mx = mxy_ptr[2u * mc];
                    const uint32_t my = mxy_ptr[2u * mc + 1u];
                    noc_async_write(src_r, get_noc_addr(mx, my, m_dst_base + cid * row_txb_act), row_txb_act);
                }
            }
        }
        noc_async_write_barrier();
        for (uint32_t mp = 0u; mp < N_MPASS; mp++) {
            const uint32_t ri0 = mp * MERGE_W;
            const uint32_t p_cnt = (ri0 + MERGE_W <= R_CNT) ? MERGE_W : (R_CNT - ri0);
            const uint32_t m_base_p = HI_STAGGER ? (NC - p_cnt) : M_BASE;
            const uint32_t sem_id = SEM_BASE + mp;
            for (uint32_t step = 0u; step < p_cnt; step++) {
                const uint32_t lri = (cid + step) % p_cnt;
                const uint32_t mc  = m_base_p + lri;
                if (cid != mc) {
                    const uint32_t mx = mxy_ptr[2u * mc];
                    const uint32_t my = mxy_ptr[2u * mc + 1u];
                    noc_semaphore_inc(get_noc_addr(mx, my, get_semaphore(sem_id)), 1);
                }
            }
        }
        noc_async_atomic_barrier();
    }

    const uint32_t n_cand_act = n_act_w * kl_act;
    volatile tt_l1_ptr uint32_t* out_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_ptr);
    uint32_t* tie_b = reinterpret_cast<uint32_t*>(out_ptr + TOPK_OUT * 4u);
    // Reuse out_ptr L1 scratch (4 KB) for radix histograms (disjoint lifetime before out_b/tie_b writes -> 0 stack!)
    uint16_t* hist_hi = reinterpret_cast<uint16_t*>(out_ptr);
    uint16_t* hist_lo = reinterpret_cast<uint16_t*>(out_ptr + 512u);

    for (uint32_t mp = 0u; mp < N_MPASS; mp++) {
        const uint32_t ri0 = mp * MERGE_W;
        const uint32_t p_cnt = (ri0 + MERGE_W <= R_CNT) ? MERGE_W : (R_CNT - ri0);
        const uint32_t m_base_p = HI_STAGGER ? (NC - p_cnt) : M_BASE;
        if (cid < m_base_p || cid >= m_base_p + p_cnt) continue;
        const uint32_t my_row = R_START + ri0 + (cid - m_base_p);
        const uint32_t sem_id = SEM_BASE + mp;
        const uint32_t m_src  = merge_ptr + mp * NC * ROW_TXB;

        volatile tt_l1_ptr uint32_t* sem_m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
#ifdef IDX_OPT3
        const uint32_t exp_acks = (cid < n_act_w) ? ((n_act_w > 0u) ? (n_act_w - 1u) : 0u) : n_act_w;
        if (exp_acks > 0u) {
            noc_semaphore_wait(sem_m, exp_acks);
            noc_semaphore_set(sem_m, 0);
        }
#else
        noc_semaphore_wait(sem_m, NC - 1u);
        noc_semaphore_set(sem_m, 0);
#endif
        invalidate_l1_cache();

        const Cand* cands = reinterpret_cast<const Cand*>(m_src);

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
            asm volatile("" ::: "memory");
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
            asm volatile("" ::: "memory");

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

        noc_async_write(out_ptr, outT.get_noc_addr(row0_out + my_row), TOPK_OUT * 4u);
        noc_async_write_barrier();
    }
}

void kernel_main() {
    constexpr uint32_t ROLE       = get_compile_time_arg_val(0);
    constexpr uint32_t R_ACT      = get_compile_time_arg_val(1);
    constexpr uint32_t R_PER_STR  = get_compile_time_arg_val(2);
    constexpr uint32_t W_B        = get_compile_time_arg_val(3);
    constexpr uint32_t N_SG       = get_compile_time_arg_val(4);
    constexpr uint32_t NC         = get_compile_time_arg_val(5);
    constexpr uint32_t TOPK_OUT   = get_compile_time_arg_val(6);
    constexpr uint32_t PT_BYTES   = get_compile_time_arg_val(7);
    constexpr uint32_t VLEN_BYTES = get_compile_time_arg_val(8);
    constexpr uint32_t PT_COLS    = PT_BYTES >> 2;

    constexpr uint32_t N_SG_LO    = (N_SG + 1u) >> 1;
    constexpr uint32_t N_SG_HI    = N_SG - N_SG_LO;
    constexpr uint32_t R_LO       = (N_SG_LO * 8u < R_ACT) ? (N_SG_LO * 8u) : R_ACT;
    constexpr uint32_t R_HI_CNT   = R_ACT - R_LO;

    constexpr bool     DUAL_MERGE = (R_ACT > 64u);
#ifdef IDX_MERGE_110C
    constexpr uint32_t MERGE_W_K  = NC;
    constexpr bool     HI_STAG_K  = DUAL_MERGE;
#else
    constexpr uint32_t MERGE_W_K  = 64u;
    constexpr bool     HI_STAG_K  = false;
#endif
    constexpr uint32_t N_MPASS_LO = (R_LO + MERGE_W_K - 1u) / MERGE_W_K;
    constexpr uint32_t N_MPASS_HI = (R_HI_CNT > 0u) ? ((R_HI_CNT + MERGE_W_K - 1u) / MERGE_W_K) : 0u;
    constexpr uint32_t M_MULT     = DUAL_MERGE ? (N_MPASS_LO + N_MPASS_HI) : 1u;
    constexpr uint32_t M_BASE_HI  = DUAL_MERGE ? 0u : R_LO;
    constexpr uint32_t SEM_HI     = DUAL_MERGE ? N_MPASS_LO : SEM_MERGE_LO;
#ifdef IDX_QMCAST
    constexpr uint32_t SEM_QMCAST_RDY = M_MULT;
    constexpr uint32_t SEM_QMCAST_VAL = M_MULT + 1u;
#endif

    constexpr uint32_t TB_BF16    = 2048u;
    constexpr uint32_t PB_K       = 4352u;
    constexpr uint32_t ALL_S      = (W_B >= 32u) ? 0xFFFFFFFFu : ((1u << W_B) - 1u);

    constexpr auto q_a    = TensorAccessorArgs<9>();
    constexpr auto k_a    = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto vlen_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto out_a  = TensorAccessorArgs<vlen_a.next_compile_time_args_offset()>();
    constexpr auto pt_a   = TensorAccessorArgs<out_a.next_compile_time_args_offset()>();
    constexpr auto mxy_a  = TensorAccessorArgs<pt_a.next_compile_time_args_offset()>();
#ifdef IDX_FPU_FAST
    constexpr auto eye_a  = TensorAccessorArgs<mxy_a.next_compile_time_args_offset()>();
#endif

    const uint32_t q_addr        = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr        = get_common_arg_val<uint32_t>(1);
    const uint32_t vlen_addr     = get_common_arg_val<uint32_t>(2);
    const uint32_t out_addr      = get_common_arg_val<uint32_t>(3);
    const uint32_t pt_addr       = get_common_arg_val<uint32_t>(4);
    const uint32_t mxy_addr      = get_common_arg_val<uint32_t>(5);
    const uint32_t base_stream_b = get_common_arg_val<uint32_t>(6);
    const uint32_t sg0           = get_common_arg_val<uint32_t>(7);
    const uint32_t row0_vlen     = get_common_arg_val<uint32_t>(8);
    const uint32_t row0_out      = get_common_arg_val<uint32_t>(9);
#ifdef IDX_FPU_FAST
    const uint32_t eye_addr      = get_common_arg_val<uint32_t>(10);
    const uint32_t th_base       = get_write_ptr(cb_th);
#else
    const uint32_t th_base       = 0u;
#endif
    const uint32_t cid           = get_arg_val<uint32_t>(0);

    const auto outT = TensorAccessor(out_a, out_addr, TOPK_OUT * 4u);
    // All CB base addresses are identical across ROLE 0 & ROLE 1!
    const uint32_t tx_base    = get_write_ptr(cb_tx);
    const uint32_t merge_base = get_write_ptr(cb_merge);
    const uint32_t out_l1     = get_write_ptr(cb_outl1);
    const uint32_t merge_hi   = DUAL_MERGE ? (merge_base + N_MPASS_LO * NC * ROW_TXB_C) : merge_base;
    const uint32_t out_hi     = DUAL_MERGE ? (out_l1 + TOPK_OUT * 8u) : out_l1;
    uint8_t* const hp_base    = reinterpret_cast<uint8_t*>(get_write_ptr(cb_heap));

    if constexpr (ROLE == 0) {
        CircularBuffer cmeta(cb_meta), cpt(cb_pt), cctl(cb_ctl), cq(cb_q), ck(cb_k), csc_hi(cb_sc_hi);
        const auto vlenT = TensorAccessor(vlen_a, vlen_addr, VLEN_BYTES);
        const auto ptT   = TensorAccessor(pt_a,   pt_addr,   PT_BYTES);
        const auto mxyT  = TensorAccessor(mxy_a,  mxy_addr,  MXY_BYTES_C);

        cmeta.reserve_back(1);
        cpt.reserve_back(1);
        const uint32_t meta_l1 = cmeta.get_write_ptr();
        const uint32_t pt_l1   = cpt.get_write_ptr();
        // meta_l1 layout: [0..VLEN_BYTES) vlen | [VLEN_BYTES..+512) mxy | [VLEN_BYTES+512..+64) header {my_total_k, sh_end, bt_tot}
        constexpr uint32_t NQ_T = N_SG * 4u;
        const auto qT = TensorAccessor(q_a, q_addr, TB_BF16);
        cq.reserve_back(NQ_T);
        const uint32_t q_l1 = cq.get_write_ptr();
        const uint32_t q_pg0 = sg0 * 4u;

        uint32_t vmax = 0u, vmin = 0xFFFFFFFFu;
        const uint32_t* vlen = reinterpret_cast<const uint32_t*>(meta_l1) + row0_vlen;
        const uint32_t* mxy_ptr = reinterpret_cast<const uint32_t*>(meta_l1 + VLEN_BYTES);
        const uint32_t* pt_ptr = reinterpret_cast<const uint32_t*>(pt_l1);

#ifdef IDX_FAST_SCAN
        // Compact dynamic pt_all read (100% trace-safe!): read tiny vlen+mxy first, then read ONLY active pages!
        noc_async_read(vlenT.get_noc_addr(0), meta_l1, VLEN_BYTES);
        noc_async_read(mxyT.get_noc_addr(0),  meta_l1 + VLEN_BYTES, MXY_BYTES_C);
        noc_async_read_barrier();
        invalidate_l1_cache();

        for (uint32_t r = 0; r < R_ACT; r++) {
            const uint32_t vr = vlen[r];
            if (vr > vmax) vmax = vr;
            if (vr < vmin) vmin = vr;
        }
        const uint32_t n_act_pg = (vmax + 255u) >> 8;
        uint32_t pt_rd = ((n_act_pg << 2) + 63u) & ~63u;
        if (pt_rd > PT_BYTES) pt_rd = PT_BYTES;
#ifdef IDX_QMCAST
        // 2-leader NOC_0 multicast of qi_all: ONLY 2 leaders read qi_all from DRAM (-345 MB redundant DRAM reads!)
        const uint32_t is_ldr  = get_arg_val<uint32_t>(1);
        const uint32_t ldr_x   = get_arg_val<uint32_t>(2);
        const uint32_t ldr_y   = get_arg_val<uint32_t>(3);
        const uint32_t rx0     = get_arg_val<uint32_t>(4);
        const uint32_t ry0     = get_arg_val<uint32_t>(5);
        const uint32_t rx1     = get_arg_val<uint32_t>(6);
        const uint32_t ry1     = get_arg_val<uint32_t>(7);
        const uint32_t n_dests = get_arg_val<uint32_t>(8);
        if (!is_ldr) {
            noc_semaphore_inc(get_noc_addr(ldr_x, ldr_y, get_semaphore(SEM_QMCAST_RDY)), 1u);
            noc_async_atomic_barrier();
        }
        if (pt_rd > 0u) {
            for (uint32_t lb = 0; lb < W_B; lb++) {
                const uint32_t llb = (lb + cid) % W_B;
                noc_async_read(ptT.get_noc_addr(base_stream_b + llb), pt_l1 + llb * PT_BYTES, pt_rd);
            }
        }
        if (is_ldr) {
            for (uint32_t t = 0; t < NQ_T; t++) {
                noc_async_read(qT.get_noc_addr(q_pg0 + t), q_l1 + t * TB_BF16, TB_BF16);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (is_ldr && n_dests > 0u) {
            const uint32_t val_l1 = meta_l1 + VLEN_BYTES + MXY_BYTES_C + 32u;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_l1) = 1u;
            volatile tt_l1_ptr uint32_t* rdy_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_QMCAST_RDY));
            noc_semaphore_wait(rdy_p, n_dests);
            noc_semaphore_set(rdy_p, 0u);
            asm volatile("fence" ::: "memory");
            const uint64_t mc_q = get_noc_multicast_addr(rx0, ry0, rx1, ry1, q_l1);
            noc_async_write_multicast(q_l1, mc_q, NQ_T * TB_BF16, n_dests, false);
            noc_async_write_barrier();
            const uint64_t mc_s = get_noc_multicast_addr(rx0, ry0, rx1, ry1, get_semaphore(SEM_QMCAST_VAL));
            noc_semaphore_set_multicast(val_l1, mc_s, n_dests, false);
            noc_async_write_barrier();
        }
#else
        if (pt_rd > 0u) {
            for (uint32_t lb = 0; lb < W_B; lb++) {
                const uint32_t llb = (lb + cid) % W_B;
                noc_async_read(ptT.get_noc_addr(base_stream_b + llb), pt_l1 + llb * PT_BYTES, pt_rd);
            }
        }
        for (uint32_t t = 0; t < NQ_T; t++) {
            const uint32_t tt = (t + cid * 7u) % NQ_T;
            noc_async_read(qT.get_noc_addr(q_pg0 + tt), q_l1 + tt * TB_BF16, TB_BF16);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
#endif
#else
        noc_async_read(vlenT.get_noc_addr(0), meta_l1, VLEN_BYTES);
        noc_async_read(mxyT.get_noc_addr(0),  meta_l1 + VLEN_BYTES, MXY_BYTES_C);
        for (uint32_t lb = 0; lb < W_B; lb++) {
            const uint32_t llb = (lb + cid) % W_B;
            noc_async_read(ptT.get_noc_addr(base_stream_b + llb), pt_l1 + llb * PT_BYTES, PT_BYTES);
        }
        // Overlap staggered Q read with metadata read!
        for (uint32_t t = 0; t < NQ_T; t++) {
            const uint32_t tt = (t + cid * 7u) % NQ_T;
            noc_async_read(qT.get_noc_addr(q_pg0 + tt), q_l1 + tt * TB_BF16, TB_BF16);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        for (uint32_t r = 0; r < R_ACT; r++) {
            const uint32_t vr = vlen[r];
            if (vr > vmax) vmax = vr;
            if (vr < vmin) vmin = vr;
        }
#endif
        const uint32_t bt_tot = (vmax + 31u) >> 5;
        const uint32_t sh_lim = compute_shared_bt_lim<W_B, PT_COLS>(pt_ptr, vmin);
        const uint32_t sh_end = (sh_lim < bt_tot) ? sh_lim : bt_tot;

        uint32_t my_total_k = 0u;
        if (cid < sh_end) {
            my_total_k = ((sh_end - 1u - cid) / NC) + 1u;
        }
        uint32_t uniq_p[W_B], uniq_smask[W_B];
#ifdef IDX_DIV_STRIPE
        // 110-core flat striping of divergent (bt, u) pairs when (bt_tot - sh_end) < NC:
        // eliminates the 1-core tail straggler (e.g. 32 private tail pages piled onto cid=sh_end%110!).
        const bool use_div_stripe = (bt_tot > sh_end) && ((bt_tot - sh_end) < NC);
        uint32_t n_tot_k = bt_tot;
        if (use_div_stripe) {
            const uint32_t rem = sh_end % NC;
            uint32_t next_mine = (cid >= rem) ? (cid - rem) : (cid + NC - rem);
            uint32_t div_tot = 0u;
            for (uint32_t bt_d = sh_end; bt_d < bt_tot; bt_d++) {
                const uint32_t n_u = gather_unique_phys_mt<W_B, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt_d << 5, bt_d >> 3, uniq_p, uniq_smask);
                while (next_mine < div_tot + n_u) {
                    my_total_k++;
                    next_mine += NC;
                }
                div_tot += n_u;
            }
            n_tot_k = sh_end + div_tot;
        } else {
            for (uint32_t bt = cid + my_total_k * NC; bt < bt_tot; bt += NC) {
                my_total_k += gather_unique_phys_mt<W_B, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt << 5, bt >> 3, uniq_p, uniq_smask);
            }
        }
#else
        const uint32_t n_tot_k = bt_tot;
        for (uint32_t bt = cid + my_total_k * NC; bt < bt_tot; bt += NC) {
            my_total_k += gather_unique_phys_mt<W_B, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt << 5, bt >> 3, uniq_p, uniq_smask);
        }
#endif

#ifdef IDX_KL_ADAPT
        // Depth-adaptive runtime kl inside a single trace (KL_MAX=12 CBs): kl=12 when <64k, kl=10 when >=64k!
        const uint32_t kl_act = (vmax >= 16384u) ? ((KL < 10u) ? KL : 10u) : KL;
#else
        constexpr uint32_t kl_act = KL;
#endif
        volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1 + VLEN_BYTES + MXY_BYTES_C);
        hdr[0] = my_total_k;
        hdr[1] = sh_end;
        hdr[2] = bt_tot;
        hdr[3] = kl_act;
        hdr[4] = n_tot_k;
        asm volatile("fence" ::: "memory");
        cpt.push_back(1);
        cmeta.push_back(1);

#ifdef IDX_QMCAST
        if (!is_ldr) {
            volatile tt_l1_ptr uint32_t* val_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_QMCAST_VAL));
            noc_semaphore_wait(val_p, 1u);
            noc_semaphore_set(val_p, 0u);
            asm volatile("fence" ::: "memory");
        }
#endif

        cctl.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr()) = my_total_k;
        asm volatile("fence" ::: "memory");
        cctl.push_back(1);

        if (my_total_k > 0u) {
#ifdef IDX_FPU_FAST
            if (my_total_k > FPU_FAST_MIN_K) {
                CircularBuffer cth(cb_th), ceye(cb_eye);
                constexpr uint32_t TB_BF8 = 1088u;
                const auto eyeT = TensorAccessor(eye_a, eye_addr, TB_BF8);
                ceye.reserve_back(1);
                noc_async_read(eyeT.get_noc_addr(0), ceye.get_write_ptr(), TB_BF8);
                cth.reserve_back(N_SG);
#if defined(IDX_ANYHIT) || defined(IDX_QMCAST)
                // Only rows 0..7 of Face 0 [0..255] & Face 1 [512..767] participate in cb_th[sg] @ cb_eye^T!
                // Zero 256-B template once and blast-copy via local L1->L1 NOC DMA overlapped with eyeT DRAM read!
                {
                    uint32_t* z256 = reinterpret_cast<uint32_t*>(th_base);
#pragma GCC unroll 8
                    for (uint32_t i = 0; i < 64u; i++) z256[i] = 0u;
                    asm volatile("fence" ::: "memory");
#ifdef IDX_OPT3
                    const uint64_t loc_th = get_noc_addr(my_x[noc_index], my_y[noc_index], 0u);
                    noc_async_write_one_packet_set_state<true>(loc_th, 256u);
                    for (uint32_t sg = 0; sg < N_SG; sg++) {
                        const uint32_t t_sg = th_base + sg * TB_BF16;
                        if (sg > 0u) noc_async_write_one_packet_with_state<true>(th_base, t_sg);
                        noc_async_write_one_packet_with_state<true>(th_base, t_sg + 512u);
                    }
                    noc_async_posted_writes_flushed();
                    noc_async_write(th_base, get_noc_addr(my_x[noc_index], my_y[noc_index], th_base + 512u), 256u);
                    noc_async_write_barrier();
#else
                    noc_async_write_one_packet_set_state<false>(get_noc_addr(my_x[noc_index], my_y[noc_index], 0u), 256u);
                    for (uint32_t sg = 0; sg < N_SG; sg++) {
                        const uint32_t t_sg = th_base + sg * TB_BF16;
                        if (sg > 0u) noc_async_write_one_packet_with_state<false>(th_base, t_sg);
                        noc_async_write_one_packet_with_state<false>(th_base, t_sg + 512u);
                    }
                    noc_async_write_barrier();
#endif
                }
                for (uint32_t sg = 0; sg < N_SG; sg++) {
                    volatile tt_l1_ptr uint16_t* th_sg = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(th_base + sg * TB_BF16);
                    for (uint32_t lr = 0; lr < 8u; lr++) th_sg[lr * 16u] = 0xBF80u;
                }
#else
                volatile tt_l1_ptr uint32_t* th_z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(th_base);
                for (uint32_t i = 0; i < (N_SG * TB_BF16) / 4u; i++) th_z[i] = 0u;
                for (uint32_t sg = 0; sg < N_SG; sg++) {
                    volatile tt_l1_ptr uint16_t* th_sg = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(th_base + sg * TB_BF16);
                    for (uint32_t lr = 0; lr < 8u; lr++) th_sg[lr * 16u] = 0xBF80u;
                }
#endif
                noc_async_read_barrier();
                asm volatile("fence" ::: "memory");
                ceye.push_back(1);
                cth.push_back(N_SG);
            }
#endif
            cq.push_back(NQ_T);
        } else {
            // Still must participate in scatter/merge if N_SG_HI > 0!
            if constexpr (N_SG_HI > 0u) {
                uint8_t h_cnt[R_HI_CNT > 0u ? R_HI_CNT : 1u];
                for (uint32_t i = 0; i < R_HI_CNT; i++) h_cnt[i] = 0u;
                scatter_and_merge_half<R_LO, R_ACT, M_BASE_HI, SEM_HI, NC, TOPK_OUT, HI_STAG_K>(
                    cid, n_tot_k, row0_out, hp_base, h_cnt, tx_base, merge_hi, out_hi, mxy_ptr, outT, kl_act
                );
            }
            return;
        }

        const auto kT = TensorAccessor(k_a, k_addr, PB_K);
        if constexpr (N_SG_HI == 0u) {
            // Single subgroup: ROLE 0 only streams K-pages!
            uint32_t q_phys[4];
            uint32_t q_len = 0u;
            uint32_t bt = cid;
            for (; bt < sh_end; bt += NC) {
                q_phys[q_len++] = (pt_ptr[bt >> 3] << 3) | (bt & 7u);
                if (q_len == 4u) {
                    ck.reserve_back(16);
                    const uint32_t k_l1 = ck.get_write_ptr();
                    for (uint32_t j = 0; j < 4u; j++) noc_async_read(kT.get_noc_addr(q_phys[j]), k_l1 + j * PB_K, PB_K);
                    noc_async_read_barrier();
                    ck.push_back(16);
                    q_len = 0u;
                }
            }
#ifdef IDX_DIV_STRIPE
            if (use_div_stripe) {
                const uint32_t rem = sh_end % NC;
                uint32_t next_mine = (cid >= rem) ? (cid - rem) : (cid + NC - rem);
                uint32_t div_tot = 0u;
                for (uint32_t bt_d = sh_end; bt_d < bt_tot; bt_d++) {
                    const uint32_t sub = bt_d & 7u;
                    const uint32_t n_u = gather_unique_phys_mt<W_B, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt_d << 5, bt_d >> 3, uniq_p, uniq_smask);
                    while (next_mine < div_tot + n_u) {
                        const uint32_t u = next_mine - div_tot;
                        q_phys[q_len++] = (uniq_p[u] << 3) | sub;
                        if (q_len == 4u) {
                            ck.reserve_back(16);
                            const uint32_t k_l1 = ck.get_write_ptr();
                            for (uint32_t j = 0; j < 4u; j++) noc_async_read(kT.get_noc_addr(q_phys[j]), k_l1 + j * PB_K, PB_K);
                            noc_async_read_barrier();
                            ck.push_back(16);
                            q_len = 0u;
                        }
                        next_mine += NC;
                    }
                    div_tot += n_u;
                }
            } else
#endif
            for (; bt < bt_tot; bt += NC) {
                const uint32_t sub = bt & 7u;
                const uint32_t n_u = gather_unique_phys_mt<W_B, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt << 5, bt >> 3, uniq_p, uniq_smask);
                for (uint32_t u = 0; u < n_u; u++) {
                    q_phys[q_len++] = (uniq_p[u] << 3) | sub;
                    if (q_len == 4u) {
                        ck.reserve_back(16);
                        const uint32_t k_l1 = ck.get_write_ptr();
                        for (uint32_t j = 0; j < 4u; j++) noc_async_read(kT.get_noc_addr(q_phys[j]), k_l1 + j * PB_K, PB_K);
                        noc_async_read_barrier();
                        ck.push_back(16);
                        q_len = 0u;
                    }
                }
            }
            if (q_len > 0u) {
                ck.reserve_back(16);
                const uint32_t k_l1 = ck.get_write_ptr();
                for (uint32_t j = 0; j < q_len; j++) noc_async_read(kT.get_noc_addr(q_phys[j]), k_l1 + j * PB_K, PB_K);
                noc_async_read_barrier();
                ck.push_back(16);
            }
        } else {
            // Dual-RISC pipelined: prefetch burst b+1 asynchronously WHILE scanning cb_sc_hi for burst b!
            uint8_t h_cnt[R_HI_CNT];
            for (uint32_t i = 0; i < R_HI_CNT; i++) h_cnt[i] = 0u;

            bool has_prev = false;
            bool prev_is_sh = true;
            uint32_t prev_nb = 0u;
            uint32_t prev_bt[4], prev_smask[4];
#ifdef IDX_FPU_FAST
            uint32_t burst_idx = 0u;
            const bool use_fpu_mask = (my_total_k > FPU_FAST_MIN_K);
            const uint32_t th_act = use_fpu_mask ? th_base : 0u;
#else
            const uint32_t th_act = 0u;
#endif

            auto submit_burst = [&](const uint32_t* q_phys, const uint32_t* q_bt, const uint32_t* q_smask, uint32_t nb, bool is_sh) {
                ck.reserve_back(16);
                const uint32_t k_l1 = ck.get_write_ptr();
                for (uint32_t j = 0; j < nb; j++) {
                    noc_async_read(kT.get_noc_addr(q_phys[j]), k_l1 + j * PB_K, PB_K);
                }
#ifdef IDX_FPU_FAST
#ifdef IDX_C_OPT
                // ZERO Burst 0->1 compute stall! Push every burst immediately into 3-burst cb_k;
                // SFPU masking starts at Burst 2 (i >= 8u), after Burst 0 scan has already populated cb_th!
                noc_async_read_barrier();
                ck.push_back(16);
                if (has_prev) {
                    const bool prev_mask = use_fpu_mask && (burst_idx > 2u);
                    if (prev_is_sh) {
                        consume_burst_shared_half<R_LO, R_ACT, N_SG_LO, N_SG_HI>(csc_hi, hp_base, h_cnt, prev_bt, prev_nb, th_act, prev_mask, kl_act);
                    } else {
                        consume_burst_gen_half<R_LO, R_ACT, N_SG_LO, N_SG_HI, R_PER_STR>(csc_hi, hp_base, h_cnt, vlen, prev_bt, prev_smask, prev_nb, th_act, prev_mask, kl_act);
                    }
                }
#else
                // Burst 0: push immediately (no SFPU mask on burst 0!).
                // Burst 1 (when use_fpu_mask): scan burst 0 first (populating live cb_th!) before pushing burst 1.
                // Burst >= 2 (or !use_fpu_mask): push IMMEDIATELY into 3-burst cb_k BEFORE scanning burst b-1 -> ZERO compute stall!
                if (use_fpu_mask && burst_idx == 1u) {
                    if (prev_is_sh) {
                        consume_burst_shared_half<R_LO, R_ACT, N_SG_LO, N_SG_HI>(csc_hi, hp_base, h_cnt, prev_bt, prev_nb, th_act, false, kl_act);
                    } else {
                        consume_burst_gen_half<R_LO, R_ACT, N_SG_LO, N_SG_HI, R_PER_STR>(csc_hi, hp_base, h_cnt, vlen, prev_bt, prev_smask, prev_nb, th_act, false, kl_act);
                    }
                    noc_async_read_barrier();
                    ck.push_back(16);
                } else {
                    noc_async_read_barrier();
                    ck.push_back(16);
                    if (has_prev) {
                        const bool prev_mask = use_fpu_mask && (burst_idx > 1u);
                        if (prev_is_sh) {
                            consume_burst_shared_half<R_LO, R_ACT, N_SG_LO, N_SG_HI>(csc_hi, hp_base, h_cnt, prev_bt, prev_nb, th_act, prev_mask, kl_act);
                        } else {
                            consume_burst_gen_half<R_LO, R_ACT, N_SG_LO, N_SG_HI, R_PER_STR>(csc_hi, hp_base, h_cnt, vlen, prev_bt, prev_smask, prev_nb, th_act, prev_mask, kl_act);
                        }
                    }
                }
#endif
                burst_idx++;
#else
                if (has_prev) {
                    if (prev_is_sh) {
                        consume_burst_shared_half<R_LO, R_ACT, N_SG_LO, N_SG_HI>(csc_hi, hp_base, h_cnt, prev_bt, prev_nb, th_act, true, kl_act);
                    } else {
                        consume_burst_gen_half<R_LO, R_ACT, N_SG_LO, N_SG_HI, R_PER_STR>(csc_hi, hp_base, h_cnt, vlen, prev_bt, prev_smask, prev_nb, th_act, true, kl_act);
                    }
                }
                noc_async_read_barrier();
                ck.push_back(16);
#endif
                has_prev = true;
                prev_is_sh = is_sh;
                prev_nb = nb;
                for (uint32_t j = 0; j < nb; j++) {
                    prev_bt[j] = q_bt[j];
                    prev_smask[j] = q_smask[j];
                }
            };

            uint32_t q_phys[4], q_bt[4], q_smask[4];
            uint32_t q_len = 0u;
            uint32_t bt = cid;
            for (; bt < sh_end; bt += NC) {
                q_phys[q_len]  = (pt_ptr[bt >> 3] << 3) | (bt & 7u);
                q_bt[q_len]    = bt;
                q_smask[q_len] = ALL_S;
                q_len++;
                if (q_len == 4u) {
                    submit_burst(q_phys, q_bt, q_smask, 4u, true);
                    q_len = 0u;
                }
            }
#ifdef IDX_DIV_STRIPE
            if (use_div_stripe) {
                const uint32_t rem = sh_end % NC;
                uint32_t next_mine = (cid >= rem) ? (cid - rem) : (cid + NC - rem);
                uint32_t div_tot = 0u;
                for (uint32_t bt_d = sh_end; bt_d < bt_tot; bt_d++) {
                    const uint32_t sub = bt_d & 7u;
                    const uint32_t n_u = gather_unique_phys_mt<W_B, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt_d << 5, bt_d >> 3, uniq_p, uniq_smask);
                    while (next_mine < div_tot + n_u) {
                        const uint32_t u = next_mine - div_tot;
                        q_phys[q_len]  = (uniq_p[u] << 3) | sub;
                        q_bt[q_len]    = bt_d;
                        q_smask[q_len] = uniq_smask[u];
                        q_len++;
                        if (q_len == 4u) {
                            submit_burst(q_phys, q_bt, q_smask, 4u, false);
                            q_len = 0u;
                        }
                        next_mine += NC;
                    }
                    div_tot += n_u;
                }
            } else
#endif
            for (; bt < bt_tot; bt += NC) {
                const uint32_t sub = bt & 7u;
                const uint32_t n_u = gather_unique_phys_mt<W_B, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt << 5, bt >> 3, uniq_p, uniq_smask);
                for (uint32_t u = 0; u < n_u; u++) {
                    q_phys[q_len]  = (uniq_p[u] << 3) | sub;
                    q_bt[q_len]    = bt;
                    q_smask[q_len] = uniq_smask[u];
                    q_len++;
                    if (q_len == 4u) {
                        submit_burst(q_phys, q_bt, q_smask, 4u, false);
                        q_len = 0u;
                    }
                }
            }
            if (q_len > 0u) {
                submit_burst(q_phys, q_bt, q_smask, q_len, false);
            }
            if (has_prev) {
#ifdef IDX_FPU_FAST
#ifdef IDX_C_OPT
                const bool last_has_mask = use_fpu_mask && (burst_idx > 2u);
#else
                const bool last_has_mask = use_fpu_mask && (burst_idx > 1u);
#endif
                if (prev_is_sh) {
                    consume_burst_shared_half<R_LO, R_ACT, N_SG_LO, N_SG_HI>(csc_hi, hp_base, h_cnt, prev_bt, prev_nb, th_act, last_has_mask, kl_act);
                } else {
                    consume_burst_gen_half<R_LO, R_ACT, N_SG_LO, N_SG_HI, R_PER_STR>(csc_hi, hp_base, h_cnt, vlen, prev_bt, prev_smask, prev_nb, th_act, last_has_mask, kl_act);
                }
#else
                if (prev_is_sh) {
                    consume_burst_shared_half<R_LO, R_ACT, N_SG_LO, N_SG_HI>(csc_hi, hp_base, h_cnt, prev_bt, prev_nb, th_act, true, kl_act);
                } else {
                    consume_burst_gen_half<R_LO, R_ACT, N_SG_LO, N_SG_HI, R_PER_STR>(csc_hi, hp_base, h_cnt, vlen, prev_bt, prev_smask, prev_nb, th_act, true, kl_act);
                }
#endif
            }
            scatter_and_merge_half<R_LO, R_ACT, M_BASE_HI, SEM_HI, NC, TOPK_OUT, HI_STAG_K>(
                cid, n_tot_k, row0_out, hp_base, h_cnt, tx_base, merge_hi, out_hi, mxy_ptr, outT, kl_act
            );
        }
    } else {
        // ROLE 1 (NCRISC, NOC_1): waits for ROLE 0's shared metadata/pt_all (ZERO redundant DRAM read!),
        // scans sg = 0..N_SG_LO-1 (rows 0..R_LO-1), scatters & merges cid in [0..R_LO)!
        CircularBuffer cmeta(cb_meta), cpt(cb_pt), csc_lo(cb_sc_lo);
        cpt.wait_front(1);
        cmeta.wait_front(1);
        invalidate_l1_cache();

        const uint32_t meta_l1 = cmeta.get_read_ptr();
        const uint32_t pt_l1   = cpt.get_read_ptr();
        const uint32_t* vlen    = reinterpret_cast<const uint32_t*>(meta_l1) + row0_vlen;
        const uint32_t* mxy_ptr = reinterpret_cast<const uint32_t*>(meta_l1 + VLEN_BYTES);
        const uint32_t* hdr     = reinterpret_cast<const uint32_t*>(meta_l1 + VLEN_BYTES + MXY_BYTES_C);
        const uint32_t* pt_ptr  = reinterpret_cast<const uint32_t*>(pt_l1);

        const uint32_t my_total_k = hdr[0];
        const uint32_t sh_end     = hdr[1];
        const uint32_t bt_tot     = hdr[2];
#ifdef IDX_KL_ADAPT
        const uint32_t kl_act     = hdr[3];
#else
        constexpr uint32_t kl_act = KL;
#endif
        const uint32_t n_tot_k    = hdr[4];

        uint8_t h_cnt[R_LO];
        for (uint32_t r = 0; r < R_LO; r++) h_cnt[r] = 0u;

        if (my_total_k > 0u) {
            uint32_t uniq_p[W_B], uniq_smask[W_B];
            uint32_t q_bt[4], q_smask[4];
            uint32_t q_len = 0u;
            uint32_t bt = cid;
            const bool use_fpu_mask = (my_total_k > FPU_FAST_MIN_K);
            const uint32_t th_act = use_fpu_mask ? th_base : 0u;
            uint32_t b_idx = 0u;
#ifdef IDX_C_OPT
            constexpr uint32_t MASK_START_B = 2u;
#else
            constexpr uint32_t MASK_START_B = 1u;
#endif
            for (; bt < sh_end; bt += NC) {
                q_bt[q_len]    = bt;
                q_smask[q_len] = ALL_S;
                q_len++;
                if (q_len == 4u) {
                    consume_burst_shared_half<0u, R_LO, 0u, N_SG_LO>(csc_lo, hp_base, h_cnt, q_bt, 4u, th_act, use_fpu_mask && (b_idx >= MASK_START_B), kl_act);
                    b_idx++;
                    q_len = 0u;
                }
            }
#ifdef IDX_DIV_STRIPE
            const bool use_div_stripe = (bt_tot > sh_end) && ((bt_tot - sh_end) < NC);
            if (use_div_stripe) {
                const uint32_t rem = sh_end % NC;
                uint32_t next_mine = (cid >= rem) ? (cid - rem) : (cid + NC - rem);
                uint32_t div_tot = 0u;
                for (uint32_t bt_d = sh_end; bt_d < bt_tot; bt_d++) {
                    const uint32_t n_u = gather_unique_phys_mt<W_B, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt_d << 5, bt_d >> 3, uniq_p, uniq_smask);
                    while (next_mine < div_tot + n_u) {
                        const uint32_t u = next_mine - div_tot;
                        q_bt[q_len]    = bt_d;
                        q_smask[q_len] = uniq_smask[u];
                        q_len++;
                        if (q_len == 4u) {
                            consume_burst_gen_half<0u, R_LO, 0u, N_SG_LO, R_PER_STR>(csc_lo, hp_base, h_cnt, vlen, q_bt, q_smask, 4u, th_act, use_fpu_mask && (b_idx >= MASK_START_B), kl_act);
                            b_idx++;
                            q_len = 0u;
                        }
                        next_mine += NC;
                    }
                    div_tot += n_u;
                }
            } else
#endif
            for (; bt < bt_tot; bt += NC) {
                const uint32_t n_u = gather_unique_phys_mt<W_B, R_PER_STR, PT_COLS>(pt_ptr, vlen, bt << 5, bt >> 3, uniq_p, uniq_smask);
                for (uint32_t u = 0; u < n_u; u++) {
                    q_bt[q_len]    = bt;
                    q_smask[q_len] = uniq_smask[u];
                    q_len++;
                    if (q_len == 4u) {
                        consume_burst_gen_half<0u, R_LO, 0u, N_SG_LO, R_PER_STR>(csc_lo, hp_base, h_cnt, vlen, q_bt, q_smask, 4u, th_act, use_fpu_mask && (b_idx >= MASK_START_B), kl_act);
                        b_idx++;
                        q_len = 0u;
                    }
                }
            }
            if (q_len > 0u) {
                consume_burst_gen_half<0u, R_LO, 0u, N_SG_LO, R_PER_STR>(csc_lo, hp_base, h_cnt, vlen, q_bt, q_smask, q_len, th_act, use_fpu_mask && (b_idx >= MASK_START_B), kl_act);
            }
        }
        scatter_and_merge_half<0u, R_LO, 0u, SEM_MERGE_LO, NC, TOPK_OUT>(
            cid, n_tot_k, row0_out, hp_base, h_cnt, tx_base, merge_base, out_l1, mxy_ptr, outT, kl_act
        );
    }
}
