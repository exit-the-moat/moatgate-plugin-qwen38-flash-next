// SPDX-License-Identifier: Apache-2.0
// df2_lmh_dm.cpp: Dual-RISC Parallel Top-16 Multi-Tile (LMH_MT = 2, 4, or 8) DFlash2 LMHead kernel.
// Key optimizations:
//   1. Skips unused anchor rows (r % 8 == 0 -> -12.5% scan work & L1 footprint).
//   2. Dual-RISC parallel Top-16 scan: BRISC scans mt_l in {0, 1} while NCRISC scans mt_l in {2, 3}
//      in lockstep (overlapped with async DRAM weight prefetch for the next column tile!).
//   3. 1-instruction signed threshold filter ((int32_t)bb >= thr when mk >= 0x80000000u) -> bit-exact
//      for all IEEE-754 logits, 2 RV32IM instructions/logit in the hot loop instead of 7+.
//   4. Multi-row-per-core Stage-2 tree reduction (ar % NC == j) removes the rows <= NC cap.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_slot = 3, cb_out = 16;

#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 8u
#endif
constexpr uint32_t DF2_S_PER_T = 32u / DF2_BLOCK_SZ;
constexpr uint32_t DF2_R_ACT_PT = DF2_S_PER_T * (DF2_BLOCK_SZ - 1u);

#ifndef LMH_AF
#define LMH_AF 88
#endif
#ifndef LMH_MT
#define LMH_MT 4
#endif
#ifndef LMH_TOPK
#define LMH_TOPK 16
#endif
#ifndef LMH_TREE_G
#define LMH_TREE_G 5
#endif

static __attribute__((noinline)) void heap_offer_tk(uint32_t* hk, uint32_t* hc, uint32_t key, uint32_t col) {
    constexpr uint32_t TK = LMH_TOPK;
    const uint32_t rk = hk[0], rc = hc[0];
    if (rc != 0xFFFFFFFFu && (key < rk || (key == rk && col >= rc))) return;
    uint32_t p = 0;
    while (true) {
        const uint32_t l = (p << 1) + 1u;
        if (l >= TK) break;
        uint32_t w = l;
        const uint32_t rch = l + 1u;
        if (rch < TK) {
            const uint32_t lk = hk[l], lc = hc[l], rk2 = hk[rch], rc2 = hc[rch];
            if (lc != 0xFFFFFFFFu && (rc2 == 0xFFFFFFFFu || rk2 < lk || (rk2 == lk && rc2 > lc))) w = rch;
        }
        const uint32_t wk = hk[w], wc = hc[w];
        if (wc == 0xFFFFFFFFu || wk < key || (wk == key && wc > col)) {
            hk[p] = wk; hc[p] = wc;
            p = w;
        } else {
            break;
        }
    }
    hk[p] = key; hc[p] = col;
}

static FORCE_INLINE void scan_half_chunk(
    uint32_t (*tk)[LMH_TOPK],
    uint32_t (*tc)[LMH_TOPK],
    uint32_t co_base,
    uint32_t c0,
    uint32_t lim,
    uint32_t pass,
    uint32_t mt_l_start,
    uint32_t mt_l_end
) {
    constexpr uint32_t CHUNK = (LMH_MT > 4) ? 4u : LMH_MT;
    const uint32_t lim0 = (lim < 16u) ? lim : 16u;
    const uint32_t lim1 = (lim > 16u) ? (lim - 16u) : 0u;

    for (uint32_t mt_l = mt_l_start; mt_l < mt_l_end; mt_l++) {
        const uint32_t mt_g = pass * CHUNK + mt_l;
        const uint32_t* v = reinterpret_cast<const uint32_t*>(co_base + (mt_l << 12));
        uint32_t ar = mt_g * DF2_R_ACT_PT;
        for (uint32_t s = 0; s < DF2_S_PER_T; s++) {
            for (uint32_t e = 1u; e < DF2_BLOCK_SZ; e++, ar++) {
                const uint32_t rr = s * DF2_BLOCK_SZ + e;
                const uint32_t* f0 = v + ((rr >> 4) * 2u) * 256u + (rr & 15u) * 16u;
                const uint32_t* f1 = f0 + 256u;
                uint32_t* hk = tk[ar];
                uint32_t* hc = tc[ar];
                uint32_t mk = hk[0];
                if (__builtin_expect(mk >= 0x80000000u, 1)) {
                    int32_t thr = static_cast<int32_t>(mk & 0x7FFFFFFFu);
                    #pragma GCC unroll 8
                    for (uint32_t i = 0; i < lim0; i++) {
                        const int32_t bb = static_cast<int32_t>(f0[i]);
                        if (__builtin_expect(bb >= thr, 0)) {
                            heap_offer_tk(hk, hc, static_cast<uint32_t>(bb) | 0x80000000u, c0 + i);
                            mk = hk[0];
                            thr = static_cast<int32_t>(mk & 0x7FFFFFFFu);
                        }
                    }
                    #pragma GCC unroll 8
                    for (uint32_t i = 0; i < lim1; i++) {
                        const int32_t bb = static_cast<int32_t>(f1[i]);
                        if (__builtin_expect(bb >= thr, 0)) {
                            heap_offer_tk(hk, hc, static_cast<uint32_t>(bb) | 0x80000000u, c0 + 16u + i);
                            mk = hk[0];
                            thr = static_cast<int32_t>(mk & 0x7FFFFFFFu);
                        }
                    }
                } else {
                    #pragma GCC unroll 4
                    for (uint32_t i = 0; i < lim0; i++) {
                        const uint32_t bb = f0[i];
                        const uint32_t key = bb ^ (((uint32_t)((int32_t)bb >> 31)) | 0x80000000u);
                        if (__builtin_expect(key >= mk, 0)) {
                            heap_offer_tk(hk, hc, key, c0 + i);
                            mk = hk[0];
                        }
                    }
                    #pragma GCC unroll 4
                    for (uint32_t i = 0; i < lim1; i++) {
                        const uint32_t bb = f1[i];
                        const uint32_t key = bb ^ (((uint32_t)((int32_t)bb >> 31)) | 0x80000000u);
                        if (__builtin_expect(key >= mk, 0)) {
                            heap_offer_tk(hk, hc, key, c0 + 16u + i);
                            mk = hk[0];
                        }
                    }
                }
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT   = get_compile_time_arg_val(1);
    constexpr uint32_t BK   = get_compile_time_arg_val(2);
    constexpr uint32_t TB   = get_compile_time_arg_val(3);
    constexpr uint32_t X_TB = get_compile_time_arg_val(4);
    (void)BK;

    constexpr auto x_a = TensorAccessorArgs<5>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto a_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();

    const uint32_t n0 = get_arg_val<uint32_t>(2);
    const uint32_t nn = get_arg_val<uint32_t>(3);
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(1), TB);

    static_assert(KT % NUM_DRAM_BANKS == 0, "df2_lmh needs KT % NUM_DRAM_BANKS == 0");
    constexpr uint32_t J = KT / NUM_DRAM_BANKS;
    constexpr uint32_t TK = LMH_TOPK;
    constexpr uint32_t CHUNK = (LMH_MT > 4) ? 4u : LMH_MT;
    constexpr uint32_t HALF_CHUNK = CHUNK >> 1; // 1 for MT=2 (0 / 1), 2 for MT=4|8 (0..1 / 2..3)
    constexpr uint32_t NPASS = (LMH_MT > 4) ? 2u : 1u;
    constexpr uint32_t R_ACT = LMH_MT * DF2_R_ACT_PT;

    const uint32_t na = (((nn * LMH_AF + 50) / 100) > (nn + 1) / 2 ? ((nn * LMH_AF + 50) / 100) : (nn + 1) / 2);
    const uint32_t nb = nn - na;

    const uint32_t slots = CircularBuffer(cb_slot).get_write_ptr();
    const uint32_t tk_l1_base = slots + LMH_TK_L1_OFF;
    uint32_t (*tk)[TK] = reinterpret_cast<uint32_t (*)[TK]>(tk_l1_base);
    uint32_t (*tc)[TK] = reinterpret_cast<uint32_t (*)[TK]>(tk_l1_base + R_ACT * TK * 4u);
    volatile tt_l1_ptr uint32_t* mb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + LMH_MB_OFF);
    volatile tt_l1_ptr uint32_t* sem_req = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* sem_ack = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));

    if constexpr (ROLE == 0) {
        // 1. Read x into cb_x
        const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), X_TB);
        CircularBuffer cx(cb_x);
        cx.reserve_back(LMH_MT * KT);
        const uint32_t x_base = cx.get_write_ptr();
        for (uint32_t k = 0; k < LMH_MT * KT; k++) {
            noc_async_read(xx.get_noc_addr(k), x_base + k * X_TB, X_TB);
        }

        // Initialize NCRISC's half of tk/tc (mt_l in [HALF_CHUNK..CHUNK)) while x reads are in flight!
        for (uint32_t pass = 0; pass < NPASS; pass++) {
            for (uint32_t mt_l = HALF_CHUNK; mt_l < CHUNK; mt_l++) {
                uint32_t ar0 = (pass * CHUNK + mt_l) * DF2_R_ACT_PT;
                for (uint32_t r = ar0; r < ar0 + DF2_R_ACT_PT; r++) {
                    for (uint32_t k = 0; k < TK; k++) {
                        tk[r][k] = 0u;
                        tc[r][k] = 0xFFFFFFFFu;
                    }
                }
            }
        }
        noc_async_read_barrier();
        cx.push_back(LMH_MT * KT);

        // 2. Load A0 synchronously so TRISC can immediately start qq = 0!
        CircularBuffer cw(cb_w);
        uint32_t q_a = 0;
        if (na > 0u) {
            cw.reserve_back(KT);
            const uint32_t p = cw.get_write_ptr();
            const uint32_t page0 = n0 * KT;
            for (uint32_t b = 0; b < NUM_DRAM_BANKS; b++) {
                noc_async_read(ww.get_noc_addr(page0 + b), p + b * J * TB, J * TB);
            }
            noc_async_read_barrier();
            cw.push_back(KT);
            q_a = 1u;
        }

        // 3. Lockstep Dual-RISC loop: overlap next A_{q_a} DRAM prefetch with parallel Top-16 scan of mt_l=[2,3]!
        uint32_t seq = 0;
        bool in_flight = false;
        for (uint32_t qq = 0; qq < nn; qq++) {
            const bool fromB = (qq < 2u * nb) && ((qq & 1u) == 1u);
            if (!fromB && q_a < na && !in_flight) {
                cw.reserve_back(KT);
                const uint32_t p = cw.get_write_ptr();
                const uint32_t page0 = (n0 + q_a) * KT;
                for (uint32_t b = 0; b < NUM_DRAM_BANKS; b++) {
                    noc_async_read(ww.get_noc_addr(page0 + b), p + b * J * TB, J * TB);
                }
                in_flight = true;
                q_a++;
            }

            for (uint32_t pass = 0; pass < NPASS; pass++) {
                seq++;
                while (true) {
                    invalidate_l1_cache();
                    if (*sem_req >= seq) break;
                }
                const uint32_t co_base = mb[0];
                const uint32_t c0      = mb[1];
                const uint32_t lim     = mb[2];
                const uint32_t p_id    = mb[3];
                scan_half_chunk(tk, tc, co_base, c0, lim, p_id, HALF_CHUNK, CHUNK);
                asm volatile("fence" ::: "memory");
                *sem_ack = seq;
                asm volatile("fence" ::: "memory");
            }

            if (!fromB && in_flight) {
                noc_async_read_barrier();
                cw.push_back(KT);
                in_flight = false;
            }
        }
    } else {
        // ROLE == 1 (BRISC)
        // 1. Preload all nb weight tiles into cb_w2 (nb <= 2 at AF=88; cb_w2 sized to max(2, nb_max)*KT!)
        CircularBuffer cw2(cb_w2);
        for (uint32_t q = na; q < nn; q++) {
            cw2.reserve_back(KT);
            const uint32_t p = cw2.get_write_ptr();
            const uint32_t page0 = (n0 + q) * KT;
            for (uint32_t b = 0; b < NUM_DRAM_BANKS; b++) {
                noc_async_read(ww.get_noc_addr(page0 + b), p + b * J * TB, J * TB);
            }
            noc_async_read_barrier();
            cw2.push_back(KT);
        }

        // Initialize BRISC's half of tk/tc (mt_l in [0..HALF_CHUNK))
        for (uint32_t pass = 0; pass < NPASS; pass++) {
            for (uint32_t mt_l = 0; mt_l < HALF_CHUNK; mt_l++) {
                uint32_t ar0 = (pass * CHUNK + mt_l) * DF2_R_ACT_PT;
                for (uint32_t r = ar0; r < ar0 + DF2_R_ACT_PT; r++) {
                    for (uint32_t k = 0; k < TK; k++) {
                        tk[r][k] = 0u;
                        tc[r][k] = 0xFFFFFFFFu;
                    }
                }
            }
        }

        constexpr uint32_t NC = LMH_NC;
        constexpr uint32_t VALID = LMH_VALID;
        constexpr uint32_t G = LMH_TREE_G;
        constexpr uint32_t NL = (NC + G - 1u) / G;
        constexpr uint32_t ROW_U32 = TK * 2u;
        constexpr uint32_t ROW_B = ROW_U32 * 4u;
        constexpr uint32_t STRIDE_U32 = R_ACT * ROW_U32;
        constexpr uint32_t STRIDE_B = STRIDE_U32 * 4u;

        CircularBuffer co(cb_out);
        volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots);

        uint32_t seq = 0;
        for (uint32_t qq = 0; qq < nn; qq++) {
            const uint32_t qx = (qq < 2u * nb) ? (((qq & 1u) == 0u) ? (qq >> 1) : (na + (qq >> 1))) : (nb + (qq - 2u * nb));
            const uint32_t c0 = (n0 + qx) * 32u;
            const uint32_t lim = (c0 + 32u <= VALID) ? 32u : (c0 < VALID ? (VALID - c0) : 0u);

            for (uint32_t pass = 0; pass < NPASS; pass++) {
                co.wait_front(CHUNK);
                const uint32_t co_base = co.get_read_ptr();
                seq++;
                mb[0] = co_base;
                mb[1] = c0;
                mb[2] = lim;
                mb[3] = pass;
                asm volatile("fence" ::: "memory");
                *sem_req = seq;
                asm volatile("fence" ::: "memory");

                // Scan BRISC's half (mt_l = 0..HALF_CHUNK-1) in parallel with NCRISC!
                scan_half_chunk(tk, tc, co_base, c0, lim, pass, 0u, HALF_CHUNK);

                while (true) {
                    invalidate_l1_cache();
                    if (*sem_ack >= seq) break;
                }
                co.pop_front(CHUNK);
            }
        }
        // Ensure NCRISC's final tk/tc updates are visible before Stage-1 reduction
        invalidate_l1_cache();

        // 2-stage tree reduction across NC cores, supporting R_ACT > NC via multi-row-per-core (ar % NC == j)
        const uint32_t ao = get_arg_val<uint32_t>(4);
        const uint32_t j  = get_arg_val<uint32_t>(5);
        const uint32_t lx = get_arg_val<uint32_t>(6);
        const uint32_t ly = get_arg_val<uint32_t>(7);
        const uint32_t g_id = j / G;
        const uint32_t g_off = j % G;
        const uint32_t g_sz = ((g_id + 1u) * G <= NC) ? G : (NC - g_id * G);

        const uint32_t s2_src_base = slots + (G - 1u) * STRIDE_B;
        const uint32_t s2_dst_base = s2_src_base + R_ACT * ROW_B;

        if (g_off != 0u) {
            const uint32_t s1_idx = g_off - 1u;
            uint32_t off = s1_idx * STRIDE_U32;
            for (uint32_t r = 0; r < R_ACT; r++) {
                for (uint32_t k = 0; k < TK; k++) {
                    sl[off++] = tk[r][k];
                    sl[off++] = tc[r][k];
                }
            }
            asm volatile("fence" ::: "memory");
            noc_async_write(slots + s1_idx * STRIDE_B, get_noc_addr(lx, ly, slots + s1_idx * STRIDE_B), STRIDE_B);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(lx, ly, get_semaphore(0)), 1u);
            noc_async_atomic_barrier();
        } else {
            if (g_sz > 1u) {
                volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
                noc_semaphore_wait(sem0, g_sz - 1u);
                noc_semaphore_set(sem0, 0u);
                invalidate_l1_cache();
                for (uint32_t q = 0; q < g_sz - 1u; q++) {
                    uint32_t off = q * STRIDE_U32;
                    for (uint32_t r = 0; r < R_ACT; r++) {
                        uint32_t* hk = tk[r];
                        uint32_t* hc = tc[r];
                        uint32_t mk = hk[0];
                        for (uint32_t k = 0; k < TK; k++) {
                            const uint32_t key = sl[off++];
                            const uint32_t col = sl[off++];
                            if (col == 0xFFFFFFFFu) continue;
                            if (key >= mk) {
                                heap_offer_tk(hk, hc, key, col);
                                mk = hk[0];
                            }
                        }
                    }
                }
            }
            volatile tt_l1_ptr uint32_t* src_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s2_src_base);
            for (uint32_t r = 0; r < R_ACT; r++) {
                uint32_t off = r * ROW_U32;
                for (uint32_t k = 0; k < TK; k++) {
                    src_p[off++] = tk[r][k];
                    src_p[off++] = tc[r][k];
                }
                const uint32_t dst_c = r % NC;
                const uint32_t loc_idx = r / NC;
                const uint32_t cxy = get_common_arg_val<uint32_t>(dst_c);
                const uint32_t rx = cxy >> 16;
                const uint32_t ry = cxy & 0xFFFFu;
                noc_async_write(s2_src_base + r * ROW_B, get_noc_addr(rx, ry, s2_dst_base + (loc_idx * NL + g_id) * ROW_B), ROW_B);
            }
            noc_async_write_barrier();
            constexpr uint32_t N_RECV = (R_ACT < NC) ? R_ACT : NC;
            for (uint32_t c = 0; c < N_RECV; c++) {
                const uint32_t cxy = get_common_arg_val<uint32_t>(c);
                noc_semaphore_inc(get_noc_addr(cxy >> 16, cxy & 0xFFFFu, get_semaphore(1)), 1u);
            }
            noc_async_atomic_barrier();
        }

        if (j < R_ACT) {
            volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            noc_semaphore_wait(sem1, NL);
            noc_semaphore_set(sem1, 0u);
            invalidate_l1_cache();

            const auto out = TensorAccessor(a_a, ao, ROW_B);
            volatile tt_l1_ptr uint32_t* out_stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s2_src_base);

            uint32_t loc_idx = 0;
            for (uint32_t ar = j; ar < R_ACT; ar += NC, loc_idx++) {
                uint32_t fk[TK], fc[TK];
                for (uint32_t k = 0; k < TK; k++) { fk[k] = 0u; fc[k] = 0xFFFFFFFFu; }
                volatile tt_l1_ptr uint32_t* dst_p =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s2_dst_base + loc_idx * NL * ROW_B);
                uint32_t mk = 0u;
                for (uint32_t q = 0; q < NL; q++) {
                    uint32_t off = q * ROW_U32;
                    for (uint32_t k = 0; k < TK; k++) {
                        const uint32_t key = dst_p[off++];
                        const uint32_t col = dst_p[off++];
                        if (col == 0xFFFFFFFFu) continue;
                        if (key >= mk) {
                            heap_offer_tk(fk, fc, key, col);
                            mk = fk[0];
                        }
                    }
                }
                for (uint32_t a = 0; a < TK; a++) {
                    uint32_t bi = a;
                    for (uint32_t b = a + 1u; b < TK; b++) {
                        if (fc[b] != 0xFFFFFFFFu &&
                            (fc[bi] == 0xFFFFFFFFu || fk[b] > fk[bi] ||
                             (fk[b] == fk[bi] && fc[b] < fc[bi]))) {
                            bi = b;
                        }
                    }
                    if (bi != a) {
                        uint32_t tk_ = fk[a]; fk[a] = fk[bi]; fk[bi] = tk_;
                        uint32_t tc_ = fc[a]; fc[a] = fc[bi]; fc[bi] = tc_;
                    }
                }
                const uint32_t st_off = loc_idx * ROW_U32;
                for (uint32_t k = 0; k < TK; k++) {
                    const uint32_t key = fk[k];
                    const uint32_t f32_bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
                    out_stage[st_off + k] = f32_bits;
                    out_stage[st_off + TK + k] = fc[k];
                }
                asm volatile("fence" ::: "memory");
                noc_async_write(s2_src_base + loc_idx * ROW_B, out.get_noc_addr(ar), ROW_B);
            }
            noc_async_write_barrier();
        }
    }
}
