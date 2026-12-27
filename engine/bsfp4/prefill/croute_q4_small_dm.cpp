// SPDX-License-Identifier: Apache-2.0
// croute_q4_small_dm.cpp (v3): Ultra-fast L1-Staged Dual-NOC on-card MoE router + Dual-NOC Core-0 planner (E=512, K=10, C<=512)!
// Opt-in via PFL_CROUTE_SMALL=1 or PFL_PFG_DECODE_FAST=1 (default OFF).
// Architecture:
//   1. MT staging cores (me = rt*CPTR, 4 cores @ M=128, 8 @ M=256, 16 @ M=512) read each 32 KB tile-row ONCE from DRAM
//      (ROLE 0 tiles 0..7 on NOC_0, ROLE 1 tiles 8..15 on NOC_1 -> 8 full 2KB tile reads/RISC, 16x less DRAM traffic!).
//   2. 64 worker cores (128 Dual-NOC RISC threads: 1 row/RISC @ M=128, 2 @ M=256, 4 @ M=512) pull their contiguous rows
//      from their tile-row's staging core L1 (zero DRAM contention!) and compute bit-exact EXP_HI/EXP_LO LUT top-10 softmax.
//   3. While workers run Phase 1, Core 0 DMA-prefills gidx_l1 with 0xFFFFFFFF via local L1 NOC read (~0.9 us, 100% hidden!).
//   4. Single 1-hop L1 gather -> Core 0 runs 5x-u32 unrolled Pass 1+2 (overlapped wt+back DRAM writes), then BOTH
//      Core 0 ROLE 0 (NOC_0) and Core 0 ROLE 1 (NOC_1) write active nslot pages of gidx to DRAM in parallel!
// CTAs: [ROLE, NC, CPTR, RPT, SMAX] + acc(lgd, gidx, back, wt, cnt)
// Common RTAs: [lgd_addr, gidx_addr, back_addr, wt_addr, cnt_addr, MT, valid, c0_noc_x, c0_noc_y]
// Per-core RTA: [me, sx, sy, (staging cores only: wxy_1 .. wxy_{CPTR-1})]
// Semaphores: id 0 (SEM_LGD_RDY), id 1 (SEM_GATHER) — both initial_value=0 and reset to 0 before exit!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t E = 512, ET = 16, K = 10;
#ifndef LG_STRIDE
#define LG_STRIDE ET
#endif
#ifndef LG_COL0
#define LG_COL0 0
#endif

constexpr uint32_t SEM_LGD_RDY = 0;
constexpr uint32_t SEM_GATHER  = 1;

static const uint32_t EXP_HI[16] = {
    65536, 24109, 8869, 3263, 1200, 442, 162, 60, 22, 8, 3, 1, 0, 0, 0, 0
};

static const uint16_t EXP_LO[256] = {
    65535, 65280, 65026, 64772, 64520, 64268, 64018, 63768, 63520, 63272, 63025, 62780, 62535, 62291, 62048, 61806,
    61565, 61325, 61086, 60848, 60611, 60375, 60139, 59905, 59671, 59439, 59207, 58976, 58746, 58517, 58289, 58062,
    57835, 57610, 57385, 57162, 56939, 56717, 56496, 56275, 56056, 55837, 55620, 55403, 55187, 54972, 54757, 54544,
    54331, 54119, 53908, 53698, 53489, 53280, 53073, 52866, 52660, 52454, 52250, 52046, 51843, 51641, 51440, 51239,
    51039, 50841, 50642, 50445, 50248, 50052, 49857, 49663, 49469, 49276, 49084, 48893, 48702, 48512, 48323, 48135,
    47947, 47760, 47574, 47389, 47204, 47020, 46836, 46654, 46472, 46291, 46110, 45931, 45752, 45573, 45395, 45218,
    45042, 44867, 44692, 44517, 44344, 44171, 43999, 43827, 43656, 43486, 43317, 43148, 42980, 42812, 42645, 42479,
    42313, 42148, 41984, 41820, 41657, 41495, 41333, 41172, 41011, 40851, 40692, 40534, 40376, 40218, 40061, 39905,
    39750, 39595, 39440, 39286, 39133, 38981, 38829, 38677, 38527, 38376, 38227, 38078, 37929, 37781, 37634, 37487,
    37341, 37196, 37051, 36906, 36762, 36619, 36476, 36334, 36192, 36051, 35911, 35771, 35631, 35492, 35354, 35216,
    35079, 34942, 34806, 34670, 34535, 34400, 34266, 34133, 34000, 33867, 33735, 33604, 33473, 33342, 33212, 33083,
    32954, 32825, 32697, 32570, 32443, 32316, 32190, 32065, 31940, 31815, 31691, 31568, 31445, 31322, 31200, 31078,
    30957, 30836, 30716, 30596, 30477, 30358, 30240, 30122, 30005, 29888, 29771, 29655, 29539, 29424, 29310, 29195,
    29081, 28968, 28855, 28743, 28631, 28519, 28408, 28297, 28187, 28077, 27967, 27858, 27750, 27642, 27534, 27426,
    27319, 27213, 27107, 27001, 26896, 26791, 26687, 26583, 26479, 26376, 26273, 26170, 26068, 25967, 25866, 25765,
    25664, 25564, 25465, 25365, 25266, 25168, 25070, 24972, 24875, 24778, 24681, 24585, 24489, 24394, 24298, 24204,
};

static inline int32_t bf16_hi_key(int32_t x_hi) {
    return x_hi ^ ((x_hi >> 31) & 0x7FFF0000);
}

static inline int32_t bf16_to_q8(uint32_t b) {
    int32_t exp = static_cast<int32_t>((b >> 7) & 0xFFu) - 127;
    if (exp < -8) return 0;
    if (exp > 14) return (b & 0x8000u) ? -0x400000 : 0x400000;
    int32_t m = 128 | static_cast<int32_t>(b & 0x7Fu);
    int32_t v = (exp >= -1) ? (m << (exp + 1)) : (m >> (-1 - exp));
    return (b & 0x8000u) ? -v : v;
}

static inline uint16_t q15_to_bf16(uint32_t q) {
    if (q == 0) return 0;
    int32_t bit = 31 - __builtin_clz(q);
    int32_t exp = bit - 15 + 127;
    uint32_t mant = (bit >= 8) ? ((q + (1u << (bit - 8))) >> (bit - 7))
                  : (bit == 7) ? q
                               : (q << (7 - bit));
    if (mant >= 256u) {
        mant >>= 1;
        exp++;
    }
    return static_cast<uint16_t>((exp << 7) | (mant & 0x7Fu));
}

static inline void topk_insert(int32_t kv, uint32_t rv, uint32_t eid, int32_t* keys, uint32_t* raws, uint32_t* ids, int32_t& thr) {
    uint32_t p = K - 1;
    while (p > 0 && kv > keys[p - 1]) {
        keys[p] = keys[p - 1];
        raws[p] = raws[p - 1];
        ids[p]  = ids[p - 1];
        p--;
    }
    keys[p] = kv;
    raws[p] = rv;
    ids[p]  = eid;
    thr = keys[K - 1];
}

template <uint32_t TILE_STRIDE, uint32_t F1_OFF>
static inline void top10_row(uint32_t base_row, uint16_t* id_dst, uint16_t* wt_dst) {
    constexpr int32_t MIN_KEY = static_cast<int32_t>(0x80000000u);
    int32_t keys[K];
    uint32_t raws[K];
    uint32_t ids[K];
    for (uint32_t k = 0; k < K; k++) {
        keys[k] = MIN_KEY;
        raws[k] = 0;
        ids[k]  = 0;
    }
    int32_t thr = MIN_KEY;

    for (uint32_t et = 0; et < ET; et++) {
        const uint32_t tbase = base_row + et * TILE_STRIDE;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(tbase);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(tbase + F1_OFF);
        const uint32_t e0 = et << 5;
#pragma GCC unroll 8
        for (uint32_t c2 = 0; c2 < 8u; c2++) {
            const uint32_t pair = p0[c2];
            const int32_t kv0 = bf16_hi_key(static_cast<int32_t>(pair << 16));
            if (__builtin_expect(kv0 > thr, 0)) {
                topk_insert(kv0, pair & 0xFFFFu, e0 + (c2 << 1), keys, raws, ids, thr);
            }
            const int32_t kv1 = bf16_hi_key(static_cast<int32_t>(pair & 0xFFFF0000u));
            if (__builtin_expect(kv1 > thr, 0)) {
                topk_insert(kv1, pair >> 16, e0 + (c2 << 1) + 1u, keys, raws, ids, thr);
            }
        }
        const uint32_t e1 = e0 + 16u;
#pragma GCC unroll 8
        for (uint32_t c2 = 0; c2 < 8u; c2++) {
            const uint32_t pair = p1[c2];
            const int32_t kv0 = bf16_hi_key(static_cast<int32_t>(pair << 16));
            if (__builtin_expect(kv0 > thr, 0)) {
                topk_insert(kv0, pair & 0xFFFFu, e1 + (c2 << 1), keys, raws, ids, thr);
            }
            const int32_t kv1 = bf16_hi_key(static_cast<int32_t>(pair & 0xFFFF0000u));
            if (__builtin_expect(kv1 > thr, 0)) {
                topk_insert(kv1, pair >> 16, e1 + (c2 << 1) + 1u, keys, raws, ids, thr);
            }
        }
    }

    const int32_t qmax = bf16_to_q8(raws[0]);
    uint32_t ex[K];
    uint32_t sum = 0;
    for (uint32_t k = 0; k < K; k++) {
        const int32_t diff = qmax - bf16_to_q8(raws[k]);
        uint32_t ev = 0;
        if (diff < 4096) {
            const uint32_t d = diff < 0 ? 0u : static_cast<uint32_t>(diff);
            ev = (EXP_HI[d >> 8] * static_cast<uint32_t>(EXP_LO[d & 0xFFu])) >> 16;
        }
        ex[k] = ev;
        sum += ev;
    }
    if (sum == 0) sum = 1;
    const uint32_t inv_s = 0x40000000u / sum;
    for (uint32_t k = 0; k < K; k++) {
        id_dst[k] = static_cast<uint16_t>(ids[k]);
        const uint32_t q15 = (ex[k] * inv_s + 0x4000u) >> 15;
        wt_dst[k] = q15_to_bf16(q15);
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NC   = get_compile_time_arg_val(1);
    constexpr uint32_t CPTR = get_compile_time_arg_val(2);  // 16 (C<=128), 8 (C=256), 4 (C=512)
    constexpr uint32_t RPT  = get_compile_time_arg_val(3);  // 16 / CPTR = rows per RISC (1, 2, or 4)
    constexpr uint32_t SMAX = get_compile_time_arg_val(4);

    constexpr auto lg_a = TensorAccessorArgs<5>();
    constexpr auto gi_a = TensorAccessorArgs<lg_a.next_compile_time_args_offset()>();
    constexpr auto bk_a = TensorAccessorArgs<gi_a.next_compile_time_args_offset()>();
    constexpr auto wt_a = TensorAccessorArgs<bk_a.next_compile_time_args_offset()>();
    constexpr auto cn_a = TensorAccessorArgs<wt_a.next_compile_time_args_offset()>();

    const uint32_t lg_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t gi_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t bk_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t wt_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t cn_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t MT      = get_common_arg_val<uint32_t>(5);
    const uint32_t valid   = get_common_arg_val<uint32_t>(6);
    const uint32_t c0_x    = get_common_arg_val<uint32_t>(7);
    const uint32_t c0_y    = get_common_arg_val<uint32_t>(8);

    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t n_work = MT * CPTR;
    if (me >= n_work) return;

    const uint32_t sx      = get_arg_val<uint32_t>(1);
    const uint32_t sy      = get_arg_val<uint32_t>(2);
    const uint32_t rt      = me / CPTR;
    const uint32_t lc      = me - rt * CPTR;
    const uint32_t tid     = (me << 1) + ROLE;
    const uint32_t n_thr   = n_work << 1;
    const uint32_t i_start = ((lc << 1) + ROLE) * RPT;
    const uint32_t r0      = (rt << 5) + i_start;
    const uint32_t C       = MT << 5;

    // CB 0: 32768 B (staging core: 16 full 2KB tiles; worker core: ROLE 0 @ +0, ROLE 1 @ +16384)
    // CB 1: 2 * RPT * 64 + 512 B (ROLE 0/1 local pkt buffers + 512 B 0xFFFFFFFF DMA source on Core 0)
    // CB 2: C * 64 B (Core 0 gather buffer)
    // CB 3: (E + 32 + E) * 4 = 4224 B (Core 0: cnt_out[544] + cur_pos[512])
    // CB 4: MT * 1920 B (Core 0: wt_out[MT*640] + back_out[MT*1280])
    // CB 5: SMAX * 128 B (Core 0: gidx_out[SMAX*32 u32])
    // CB 6: 64 B (c_stg_r1: local ROLE 1 -> ROLE 0 sync on staging cores)
    // CB 7: 64 B (c_rdy: local ROLE 0 -> ROLE 1 sync on all active cores)
    // CB 8: 64 B (c_c0_nslot: local Core 0 ROLE 0 -> ROLE 1 nslot handoff)
    CircularBuffer c_stg(0), c_pkt(1), c_recv(2), c_stg_r1(6), c_rdy(7), c_c0_ns(8);
    const uint32_t stage_l1  = c_stg.get_write_ptr();
    const uint32_t pkt_base  = c_pkt.get_write_ptr() + ROLE * RPT * 64u;
    const uint32_t recv_base = c_recv.get_write_ptr();

    // =========================================================================
    // PHASE 1A: Staging cores (lc == 0) read 16 full 2KB tiles ONCE from DRAM
    //           (ROLE 0: tiles 0..7 on NOC_0; ROLE 1: tiles 8..15 on NOC_1).
    //           Core 0 overlaps cnt_out zeroing & 0xFF buffer init with DRAM read!
    // =========================================================================
    uint32_t ones_l1 = 0, cnt_l1 = 0, gi_l1 = 0;
    if (lc == 0u) {
        const auto lgT = TensorAccessor(lg_a, lg_addr, 2048u);
        const uint32_t tb = rt * LG_STRIDE + LG_COL0;
        if constexpr (ROLE == 0u) {
            for (uint32_t et = 0; et < 8u; et++) {
                noc_async_read(lgT.get_noc_addr(tb + et), stage_l1 + (et << 11), 2048u);
            }
            if (me == 0u) {
                CircularBuffer c_cnt(3), c_gi(5);
                cnt_l1  = c_cnt.get_write_ptr();
                gi_l1   = c_gi.get_write_ptr();
                ones_l1 = c_pkt.get_write_ptr() + 2u * RPT * 64u;
                uint32_t* op = reinterpret_cast<uint32_t*>(ones_l1);
                for (uint32_t u = 0; u < 128u; u++) op[u] = 0xFFFFFFFFu;
                uint32_t* cnt_out = reinterpret_cast<uint32_t*>(cnt_l1);
                for (uint32_t e = 0; e < E + 32u; e++) cnt_out[e] = 0u;
            }
            noc_async_read_barrier();
            // Wait for local ROLE 1 to finish tiles 8..15
            c_stg_r1.wait_front(1);
            c_stg_r1.pop_front(1);
            // Notify all CPTR-1 sibling workers AND local ROLE 1!
            const uint32_t sem_rdy = get_semaphore(SEM_LGD_RDY);
            for (uint32_t s = 1u; s < CPTR; s++) {
                const uint32_t wxy = get_arg_val<uint32_t>(2u + s);
                noc_semaphore_inc(get_noc_addr(wxy & 0xFFFFu, wxy >> 16, sem_rdy), 1);
            }
            c_rdy.reserve_back(1);
            c_rdy.push_back(1);
            // Overlap Core 0 gidx_l1 0xFFFFFFFF DMA prefill (~0.9 us!) behind Phase 1B!
            if (me == 0u) {
                asm volatile("fence" ::: "memory");
                const uint64_t ones_noc = get_noc_addr(ones_l1);
                const uint32_t gi_bytes = SMAX << 7;
                for (uint32_t z = 0; z < gi_bytes; z += 512u) {
                    const uint32_t sz = (gi_bytes - z >= 512u) ? 512u : (gi_bytes - z);
                    noc_async_read(ones_noc, gi_l1 + z, sz);
                }
            }
            noc_async_atomic_barrier();
        } else {
            for (uint32_t et = 8u; et < 16u; et++) {
                noc_async_read(lgT.get_noc_addr(tb + et), stage_l1 + (et << 11), 2048u);
            }
            noc_async_read_barrier();
            c_stg_r1.reserve_back(1);
            c_stg_r1.push_back(1);
            c_rdy.wait_front(1);
            c_rdy.pop_front(1);
        }
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");

        // Staging core computes its RPT rows directly from local stage_l1 (zero L1 copy!)
        for (uint32_t ri = 0; ri < RPT; ri++) {
            const uint32_t m = r0 + ri;
            uint16_t* id_dst = reinterpret_cast<uint16_t*>(pkt_base + (ri << 6));
            uint16_t* wt_dst = reinterpret_cast<uint16_t*>(pkt_base + (ri << 6) + 32u);
            if (m >= valid) {
                for (uint32_t k = 0; k < K; k++) { id_dst[k] = 0; wt_dst[k] = 0; }
            } else {
                const uint32_t i  = i_start + ri;
                const uint32_t fo = ((i >> 4) << 10) + ((i & 15u) << 5);
                top10_row<2048u, 512u>(stage_l1 + fo, id_dst, wt_dst);
            }
        }
    } else {
        // =====================================================================
        // PHASE 1B (Non-staging workers): wait for staging core -> pull RPT rows
        //           via fast L1-to-L1 NOC read (32/64/128B aligned!) -> top-10!
        // =====================================================================
        if constexpr (ROLE == 0u) {
            volatile tt_l1_ptr uint32_t* sr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LGD_RDY));
            noc_semaphore_wait(sr, 1);
            noc_semaphore_set(sr, 0);
            c_rdy.reserve_back(1);
            c_rdy.push_back(1);
        } else {
            c_rdy.wait_front(1);
            c_rdy.pop_front(1);
        }

        if (r0 >= valid) {
            uint32_t* p32 = reinterpret_cast<uint32_t*>(pkt_base);
            const uint32_t nw = RPT << 4;
            for (uint32_t u = 0; u < nw; u++) p32[u] = 0u;
        } else {
            constexpr uint32_t CHUNK = RPT << 5;          // 32B (RPT=1), 64B (RPT=2), 128B (RPT=4)
            constexpr uint32_t TSTR  = CHUNK << 1;        // 2 * CHUNK per tile
            const uint32_t lg_l1 = stage_l1 + (ROLE == 0u ? 0u : 16384u);
            const uint32_t fo = ((i_start >> 4) << 10) + ((i_start & 15u) << 5);
            for (uint32_t et = 0; et < ET; et++) {
                const uint64_t src_t = get_noc_addr(sx, sy, stage_l1 + (et << 11));
                noc_async_read(src_t + fo,        lg_l1 + et * TSTR,         CHUNK);
                noc_async_read(src_t + fo + 512u, lg_l1 + et * TSTR + CHUNK, CHUNK);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");

            for (uint32_t ri = 0; ri < RPT; ri++) {
                const uint32_t m = r0 + ri;
                uint16_t* id_dst = reinterpret_cast<uint16_t*>(pkt_base + (ri << 6));
                uint16_t* wt_dst = reinterpret_cast<uint16_t*>(pkt_base + (ri << 6) + 32u);
                if (m >= valid) {
                    for (uint32_t k = 0; k < K; k++) { id_dst[k] = 0; wt_dst[k] = 0; }
                } else {
                    top10_row<TSTR, CHUNK>(lg_l1 + (ri << 5), id_dst, wt_dst);
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");

    // =========================================================================
    // PHASE 2: 1-hop gather to Core 0 -> Fast 5x-u32 Core-0 plan + Dual-NOC gidx write!
    // =========================================================================
    if (tid != 0u) {
        noc_async_write(pkt_base, get_noc_addr(c0_x, c0_y, recv_base + (r0 << 6)), RPT << 6);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, get_semaphore(SEM_GATHER)), 1);
        noc_async_atomic_barrier();

        // Core 0 ROLE 1 helps write second half of gidx pages to DRAM on NOC_1!
        if constexpr (ROLE == 1u) {
            if (me == 0u) {
                c_c0_ns.wait_front(1);
                const uint32_t nslot = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_c0_ns.get_read_ptr());
                c_c0_ns.pop_front(1);
                const uint32_t mid = nslot >> 1;
                if (mid < nslot) {
                    CircularBuffer c_gi(5);
                    const uint32_t gi_l1_r1 = c_gi.get_write_ptr();
                    const auto giT = TensorAccessor(gi_a, gi_addr, 128u);
                    for (uint32_t s = mid; s < nslot; s++) {
                        noc_async_write(gi_l1_r1 + (s << 7), giT.get_noc_addr(s), 128u);
                    }
                    noc_async_write_barrier();
                }
            }
        }
        return;
    }

    // Core 0 ROLE 0 (tid == 0): finish overlapped 0xFF DMA prefill + wait for gather!
    noc_async_read_barrier();
    if (n_thr > 1u) {
        volatile tt_l1_ptr uint32_t* sg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GATHER));
        noc_semaphore_wait(sg, n_thr - 1u);
        noc_semaphore_set(sg, 0);
    }
    invalidate_l1_cache();
    asm volatile("fence" ::: "memory");

    // Copy tid==0's own local RPT rows from pkt_base into recv_base
    {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(pkt_base);
        uint32_t* dst32       = reinterpret_cast<uint32_t*>(recv_base);
        const uint32_t nw = RPT << 4;
        for (uint32_t u = 0; u < nw; u++) dst32[u] = src32[u];
    }

    uint32_t* cnt_out = reinterpret_cast<uint32_t*>(cnt_l1);
    uint32_t* cur_pos = reinterpret_cast<uint32_t*>(cnt_l1 + (E + 32u) * 4u);
#ifdef CROUTE_COMPACT_Y
    uint32_t* cur_pos_y = reinterpret_cast<uint32_t*>(cnt_l1 + (E + 32u + E) * 4u);
#endif

    // 1. Fast 5x-u32 histogram over all valid * 10 assignments
    for (uint32_t m = 0; m < valid; m++) {
        const uint32_t* id32 = reinterpret_cast<const uint32_t*>(recv_base + (m << 6));
        const uint32_t w0 = id32[0], w1 = id32[1], w2 = id32[2], w3 = id32[3], w4 = id32[4];
        cnt_out[w0 & 0xFFFFu]++; cnt_out[w0 >> 16]++;
        cnt_out[w1 & 0xFFFFu]++; cnt_out[w1 >> 16]++;
        cnt_out[w2 & 0xFFFFu]++; cnt_out[w2 >> 16]++;
        cnt_out[w3 & 0xFFFFu]++; cnt_out[w3 >> 16]++;
        cnt_out[w4 & 0xFFFFu]++; cnt_out[w4 >> 16]++;
    }

    // 2. Prefix sum -> slot starts & total active nslot (+ compact y_rm offsets when CROUTE_COMPACT_Y)
    uint32_t nslot = 0u;
#ifdef CROUTE_COMPACT_Y
    uint32_t y_off = 0u;
#endif
    for (uint32_t e = 0; e < E; e++) {
        cur_pos[e] = nslot << 5;
        nslot += (cnt_out[e] + 31u) >> 5;
#ifdef CROUTE_COMPACT_Y
        cur_pos_y[e] = y_off;
        y_off += cnt_out[e];
#endif
    }
    cnt_out[E] = nslot;
    asm volatile("fence" ::: "memory");

    const auto cnT = TensorAccessor(cn_a, cn_addr, (E + 32u) * 4u);
    noc_async_write(cnt_l1, cnT.get_noc_addr(0), (E + 32u) * 4u);

    // 3. Single pass tile-by-tile: pack wt, build back & gidx (already 0xFF-prefilled!), stream wt & back to DRAM!
    CircularBuffer c_bw(4);
    const uint32_t bw_l1        = c_bw.get_write_ptr();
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
            uint32_t* bdst = bk_out + m * K;
            if (m < valid) {
                const uint32_t* id32 = reinterpret_cast<const uint32_t*>(recv_base + (m << 6));
                const uint32_t* wt32 = reinterpret_cast<const uint32_t*>(recv_base + (m << 6) + 32u);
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
                for (uint32_t k = 0; k < K; k++) bdst[k] = 0xFFFFFFFFu;
            }
        }
        asm volatile("fence" ::: "memory");
        noc_async_write(bw_l1 + tr * 640u,                 wtT.get_noc_addr(tr), 640u);
        noc_async_write(bw_l1 + wt_bytes_tot + tr * 1280u, bkT.get_noc_addr(tr), 1280u);
    }

    // 4. Wake Core 0 ROLE 1 to write second half of active gidx pages on NOC_1 while ROLE 0 writes first half on NOC_0!
    c_c0_ns.reserve_back(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_c0_ns.get_write_ptr()) = nslot;
    asm volatile("fence" ::: "memory");
    c_c0_ns.push_back(1);

    const uint32_t mid = nslot >> 1;
    const auto giT = TensorAccessor(gi_a, gi_addr, 128u);
    for (uint32_t s = 0; s < mid; s++) {
        noc_async_write(gi_l1 + (s << 7), giT.get_noc_addr(s), 128u);
    }
    noc_async_write_barrier();
}
