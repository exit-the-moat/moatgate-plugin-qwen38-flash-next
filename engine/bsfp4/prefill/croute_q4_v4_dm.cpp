// SPDX-License-Identifier: Apache-2.0
// croute_q4_v4_dm.cpp: Hardware-Multicast LGD + Unsorted Min-Tracker Top-10 + Dedicated Dual-NOC Planner (E=512, K=10, C<=512)!
// Opt-in via PFL_CROUTE_V4=1 (default OFF).
// Architecture (Blackhole 11x10 grid):
//   1. MT tile-row leaders read 32 KB tile-row ONCE from DRAM (8 full 2KB tiles/RISC on Dual-NOC),
//      then hardware NOC_0 multicast stage_l1 (32 KB) + SEM_LGD_RDY to 1-2 physically contiguous worker rects!
//      -> ZERO remote L1-to-L1 read hotspot contention! Every worker reads its own local L1 stage_l1!
//   2. 128 Dual-NOC worker RISCs (1 row/RISC @ M=128, 2 @ M=256, 4 @ M=512) run fast unsorted min-tracker top-10
//      (zero raws[] array, zero insertion-sort shifts; recovers raw bf16 via bf16_hi_key involution!) + LUT softmax.
//   3. Dedicated planner core (4, 0) outside worker rects:
//      - Overlaps Dual-NOC 0xFFFFFFFF DMA prefill of gidx_l1 (~0.45 us) behind Phase 1!
//      - Waits SEM_GATHER == n_thr -> wakes ROLE 1 to pack & write all MT wt pages on NOC_1 IN PARALLEL with
//        ROLE 0's 5x-u32 Pass 1 (cnt) + prefix sum + Pass 2 (back + gidx)!
//      - Both ROLE 0 (NOC_0) and ROLE 1 (NOC_1) write active nslot pages of gidx to DRAM in parallel!
// CTAs: [ROLE, CPTR, RPT, SMAX] + acc(lgd, gidx, back, wt, cnt)
// Common RTAs: [lgd_addr, gidx_addr, back_addr, wt_addr, cnt_addr, MT, valid, c0_noc_x, c0_noc_y, n_thr]
// Per-core RTA (14 uint32s):
//   [is_worker, is_planner, rt, lc, n_rects, r0_x0, r0_y0, r0_x1, r0_y1, r0_nd, r1_x0, r1_y0, r1_x1, r1_y1, r1_nd] (15 u32s)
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

// Order-preserving involution: bf16_hi_key(bf16_hi_key(x)) == x!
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

// Fast unsorted min-tracker replace (zero array shifts!)
static inline void topk_replace_min(int32_t kv, uint32_t eid, int32_t* keys, uint32_t* ids, int32_t& thr, uint32_t& min_idx) {
    keys[min_idx] = kv;
    ids[min_idx]  = eid;
    int32_t mn = keys[0];
    uint32_t mi = 0;
    // On tie, prefer displacing larger eid so smaller eid survives identically to stable top-K!
#pragma GCC unroll 9
    for (uint32_t k = 1; k < K; k++) {
        const int32_t vk = keys[k];
        if (vk < mn || (vk == mn && ids[k] > ids[mi])) {
            mn = vk;
            mi = k;
        }
    }
    thr = mn;
    min_idx = mi;
}

static inline void top10_row_local(uint32_t base_row, uint16_t* id_dst, uint16_t* wt_dst) {
    int32_t keys[K];
    uint32_t ids[K];

    // Seed first 10 elements from et=0 face0 (pairs 0..4) with zero branches!
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(base_row);
#pragma GCC unroll 5
    for (uint32_t c2 = 0; c2 < 5u; c2++) {
        const uint32_t pair = s0[c2];
        keys[c2 << 1]      = bf16_hi_key(static_cast<int32_t>(pair << 16));
        ids[c2 << 1]       = c2 << 1;
        keys[(c2 << 1) + 1] = bf16_hi_key(static_cast<int32_t>(pair & 0xFFFF0000u));
        ids[(c2 << 1) + 1]  = (c2 << 1) + 1u;
    }
    int32_t thr = keys[0];
    uint32_t min_idx = 0;
#pragma GCC unroll 9
    for (uint32_t k = 1; k < K; k++) {
        const int32_t vk = keys[k];
        if (vk < thr || (vk == thr && ids[k] > ids[min_idx])) {
            thr = vk;
            min_idx = k;
        }
    }

    // Finish et=0 face0 (pairs 5..7) + face1 (pairs 0..7)
    for (uint32_t c2 = 5u; c2 < 8u; c2++) {
        const uint32_t pair = s0[c2];
        const int32_t kv0 = bf16_hi_key(static_cast<int32_t>(pair << 16));
        if (__builtin_expect(kv0 > thr, 0)) topk_replace_min(kv0, c2 << 1, keys, ids, thr, min_idx);
        const int32_t kv1 = bf16_hi_key(static_cast<int32_t>(pair & 0xFFFF0000u));
        if (__builtin_expect(kv1 > thr, 0)) topk_replace_min(kv1, (c2 << 1) + 1u, keys, ids, thr, min_idx);
    }
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(base_row + 512u);
#pragma GCC unroll 8
    for (uint32_t c2 = 0; c2 < 8u; c2++) {
        const uint32_t pair = s1[c2];
        const int32_t kv0 = bf16_hi_key(static_cast<int32_t>(pair << 16));
        if (__builtin_expect(kv0 > thr, 0)) topk_replace_min(kv0, 16u + (c2 << 1), keys, ids, thr, min_idx);
        const int32_t kv1 = bf16_hi_key(static_cast<int32_t>(pair & 0xFFFF0000u));
        if (__builtin_expect(kv1 > thr, 0)) topk_replace_min(kv1, 17u + (c2 << 1), keys, ids, thr, min_idx);
    }

    // Remaining tiles et = 1..15 (480 elements)
    for (uint32_t et = 1u; et < ET; et++) {
        const uint32_t tbase = base_row + (et << 11);
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(tbase);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(tbase + 512u);
        const uint32_t e0 = et << 5;
#pragma GCC unroll 8
        for (uint32_t c2 = 0; c2 < 8u; c2++) {
            const uint32_t pair = p0[c2];
            const int32_t kv0 = bf16_hi_key(static_cast<int32_t>(pair << 16));
            if (__builtin_expect(kv0 > thr, 0)) topk_replace_min(kv0, e0 + (c2 << 1), keys, ids, thr, min_idx);
            const int32_t kv1 = bf16_hi_key(static_cast<int32_t>(pair & 0xFFFF0000u));
            if (__builtin_expect(kv1 > thr, 0)) topk_replace_min(kv1, e0 + (c2 << 1) + 1u, keys, ids, thr, min_idx);
        }
        const uint32_t e1 = e0 + 16u;
#pragma GCC unroll 8
        for (uint32_t c2 = 0; c2 < 8u; c2++) {
            const uint32_t pair = p1[c2];
            const int32_t kv0 = bf16_hi_key(static_cast<int32_t>(pair << 16));
            if (__builtin_expect(kv0 > thr, 0)) topk_replace_min(kv0, e1 + (c2 << 1), keys, ids, thr, min_idx);
            const int32_t kv1 = bf16_hi_key(static_cast<int32_t>(pair & 0xFFFF0000u));
            if (__builtin_expect(kv1 > thr, 0)) topk_replace_min(kv1, e1 + (c2 << 1) + 1u, keys, ids, thr, min_idx);
        }
    }

    // Recover raw bf16 bits via involution + find qmax (no sort needed since moecomb sum is commutative!)
    int32_t qv[K];
    int32_t qmax = -0x400000;
#pragma GCC unroll 10
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t raw = static_cast<uint32_t>(bf16_hi_key(keys[k])) >> 16;
        const int32_t q = bf16_to_q8(raw);
        qv[k] = q;
        if (q > qmax) qmax = q;
    }

    uint32_t ex[K];
    uint32_t sum = 0;
#pragma GCC unroll 10
    for (uint32_t k = 0; k < K; k++) {
        const int32_t diff = qmax - qv[k];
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
#pragma GCC unroll 10
    for (uint32_t k = 0; k < K; k++) {
        id_dst[k] = static_cast<uint16_t>(ids[k]);
        const uint32_t q15 = (ex[k] * inv_s + 0x4000u) >> 15;
        wt_dst[k] = q15_to_bf16(q15);
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t CPTR = get_compile_time_arg_val(1);
    constexpr uint32_t RPT  = get_compile_time_arg_val(2);
    constexpr uint32_t SMAX = get_compile_time_arg_val(3);

    constexpr auto lg_a = TensorAccessorArgs<4>();
    constexpr auto gi_a = TensorAccessorArgs<lg_a.next_compile_time_args_offset()>();
    constexpr auto bk_a = TensorAccessorArgs<gi_a.next_compile_time_args_offset()>();
    constexpr auto wt_a = TensorAccessorArgs<bk_a.next_compile_time_args_offset()>();
    constexpr auto cn_a = TensorAccessorArgs<wt_a.next_compile_time_args_offset()>();

    const uint32_t is_worker  = get_arg_val<uint32_t>(0);
    const uint32_t is_planner = get_arg_val<uint32_t>(1);
    if (!is_worker && !is_planner) return;

    const uint32_t lg_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t gi_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t bk_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t wt_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t cn_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t MT      = get_common_arg_val<uint32_t>(5);
    const uint32_t valid   = get_common_arg_val<uint32_t>(6);
    const uint32_t c0_x    = get_common_arg_val<uint32_t>(7);
    const uint32_t c0_y    = get_common_arg_val<uint32_t>(8);
    const uint32_t n_thr   = get_common_arg_val<uint32_t>(9);

    CircularBuffer c_stg(0), c_pkt(1), c_recv(2), c_s1(6), c_go(7), c_ns(8);

    // =========================================================================
    // DEDICATED PLANNER CORE (4, 0) — ZERO staging/top-10 contention!
    // =========================================================================
    if (is_planner) {
        CircularBuffer c_cnt(3), c_bw(4), c_gi(5);
        const uint32_t recv_base = c_recv.get_write_ptr();
        const uint32_t cnt_l1    = c_cnt.get_write_ptr();
        const uint32_t bw_l1     = c_bw.get_write_ptr();
        const uint32_t gi_l1     = c_gi.get_write_ptr();
        const uint32_t ones_l1   = c_pkt.get_write_ptr();
        const uint32_t gi_bytes  = SMAX << 7;
        const uint32_t half_gi   = ((gi_bytes >> 1) + 511u) & ~511u;

        if constexpr (ROLE == 0u) {
            // 1. Pre-fill 512B ones_l1 + zero cnt_out, wake ROLE 1 for Dual-NOC 0xFF prefill of gi_l1!
            uint32_t* op = reinterpret_cast<uint32_t*>(ones_l1);
            for (uint32_t u = 0; u < 128u; u++) op[u] = 0xFFFFFFFFu;
            uint32_t* cnt_out = reinterpret_cast<uint32_t*>(cnt_l1);
            for (uint32_t e = 0; e < E + 32u; e++) cnt_out[e] = 0u;
            asm volatile("fence" ::: "memory");

            c_go.reserve_back(1);
            c_go.push_back(1);

            const uint64_t ones_noc = get_noc_addr(ones_l1);
            for (uint32_t z = 0; z < half_gi; z += 512u) {
                noc_async_read(ones_noc, gi_l1 + z, 512u);
            }
            noc_async_read_barrier();

            // 2. Wait for all n_thr workers to deliver their top-10 rows into recv_base
            volatile tt_l1_ptr uint32_t* sg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GATHER));
            noc_semaphore_wait(sg, n_thr);
            noc_semaphore_set(sg, 0);
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");

            // 3. Immediately wake ROLE 1 to pack & write ALL MT wt pages on NOC_1 in parallel!
            c_go.reserve_back(1);
            c_go.push_back(1);

            // 4. Fast 5x-u32 histogram + prefix sum + async cnt DRAM write
            uint32_t* cur_pos = reinterpret_cast<uint32_t*>(cnt_l1 + (E + 32u) * 4u);
            for (uint32_t m = 0; m < valid; m++) {
                const uint32_t* id32 = reinterpret_cast<const uint32_t*>(recv_base + (m << 6));
                const uint32_t w0 = id32[0], w1 = id32[1], w2 = id32[2], w3 = id32[3], w4 = id32[4];
                cnt_out[w0 & 0xFFFFu]++; cnt_out[w0 >> 16]++;
                cnt_out[w1 & 0xFFFFu]++; cnt_out[w1 >> 16]++;
                cnt_out[w2 & 0xFFFFu]++; cnt_out[w2 >> 16]++;
                cnt_out[w3 & 0xFFFFu]++; cnt_out[w3 >> 16]++;
                cnt_out[w4 & 0xFFFFu]++; cnt_out[w4 >> 16]++;
            }
            uint32_t nslot = 0u;
            for (uint32_t e = 0; e < E; e++) {
                cur_pos[e] = nslot << 5;
                nslot += (cnt_out[e] + 31u) >> 5;
            }
            cnt_out[E] = nslot;
            asm volatile("fence" ::: "memory");

            const auto cnT = TensorAccessor(cn_a, cn_addr, (E + 32u) * 4u);
            noc_async_write(cnt_l1, cnT.get_noc_addr(0), (E + 32u) * 4u);

            // Ensure ROLE 1 finished second-half gi_l1 0xFF prefill before Pass 2 writes gi_out
            c_s1.wait_front(1);
            c_s1.pop_front(1);

            // 5. Fast Pass 2: build ONLY back + gidx (ROLE 1 handles wt in parallel!), stream back pages!
            const uint32_t wt_bytes_tot = MT * 640u;
            uint32_t* bk_out = reinterpret_cast<uint32_t*>(bw_l1 + wt_bytes_tot);
            uint32_t* gi_out = reinterpret_cast<uint32_t*>(gi_l1);
            const auto bkT = TensorAccessor(bk_a, bk_addr, 1280u);

            for (uint32_t tr = 0; tr < MT; tr++) {
                const uint32_t m_end = (tr + 1u) << 5;
                for (uint32_t m = tr << 5; m < m_end; m++) {
                    uint32_t* bdst = bk_out + m * K;
                    if (m < valid) {
                        const uint32_t* id32 = reinterpret_cast<const uint32_t*>(recv_base + (m << 6));
                        const uint32_t w0 = id32[0], w1 = id32[1], w2 = id32[2], w3 = id32[3], w4 = id32[4];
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
                    } else {
                        for (uint32_t k = 0; k < K; k++) bdst[k] = 0xFFFFFFFFu;
                    }
                }
                asm volatile("fence" ::: "memory");
                noc_async_write(bw_l1 + wt_bytes_tot + tr * 1280u, bkT.get_noc_addr(tr), 1280u);
            }

            // 6. Handoff nslot -> ROLE 1 writes gidx[mid..nslot-1] on NOC_1 while ROLE 0 writes gidx[0..mid-1] on NOC_0!
            c_ns.reserve_back(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ns.get_write_ptr()) = nslot;
            asm volatile("fence" ::: "memory");
            c_ns.push_back(1);

            const uint32_t mid = nslot >> 1;
            const auto giT = TensorAccessor(gi_a, gi_addr, 128u);
            for (uint32_t s = 0; s < mid; s++) {
                noc_async_write(gi_l1 + (s << 7), giT.get_noc_addr(s), 128u);
            }
            noc_async_write_barrier();
        } else {
            // Planner ROLE 1 (BRISC, NOC_1):
            // 1. Prefill second half of gi_l1 with 0xFFFFFFFF on NOC_1
            c_go.wait_front(1);
            c_go.pop_front(1);
            const uint64_t ones_noc = get_noc_addr(ones_l1);
            for (uint32_t z = half_gi; z < gi_bytes; z += 512u) {
                const uint32_t sz = (gi_bytes - z >= 512u) ? 512u : (gi_bytes - z);
                noc_async_read(ones_noc, gi_l1 + z, sz);
            }
            noc_async_read_barrier();
            c_s1.reserve_back(1);
            c_s1.push_back(1);

            // 2. Pack & write ALL MT wt pages on NOC_1 IN PARALLEL with ROLE 0 Pass 1+2!
            c_go.wait_front(1);
            c_go.pop_front(1);
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");

            uint32_t* wt_out32 = reinterpret_cast<uint32_t*>(bw_l1);
            const auto wtT = TensorAccessor(wt_a, wt_addr, 640u);
            for (uint32_t tr = 0; tr < MT; tr++) {
                const uint32_t m_end = (tr + 1u) << 5;
                for (uint32_t m = tr << 5; m < m_end; m++) {
                    uint32_t* wdst = wt_out32 + m * 5u;
                    if (m < valid) {
                        const uint32_t* wt32 = reinterpret_cast<const uint32_t*>(recv_base + (m << 6) + 32u);
                        wdst[0] = wt32[0]; wdst[1] = wt32[1]; wdst[2] = wt32[2]; wdst[3] = wt32[3]; wdst[4] = wt32[4];
                    } else {
                        wdst[0] = 0u; wdst[1] = 0u; wdst[2] = 0u; wdst[3] = 0u; wdst[4] = 0u;
                    }
                }
                asm volatile("fence" ::: "memory");
                noc_async_write(bw_l1 + tr * 640u, wtT.get_noc_addr(tr), 640u);
            }

            // 3. Write second half of active gidx pages on NOC_1!
            c_ns.wait_front(1);
            const uint32_t nslot = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ns.get_read_ptr());
            c_ns.pop_front(1);
            const uint32_t mid = nslot >> 1;
            if (mid < nslot) {
                const auto giT = TensorAccessor(gi_a, gi_addr, 128u);
                for (uint32_t s = mid; s < nslot; s++) {
                    noc_async_write(gi_l1 + (s << 7), giT.get_noc_addr(s), 128u);
                }
            }
            noc_async_write_barrier();
        }
        return;
    }

    // =========================================================================
    // WORKER CORES (up to 64 cores = 128 RISCs): Hardware-Multicast LGD -> Local-L1 Top-10!
    // =========================================================================
    const uint32_t rt      = get_arg_val<uint32_t>(2);
    const uint32_t lc      = get_arg_val<uint32_t>(3);
    const uint32_t i_start = ((lc << 1) + ROLE) * RPT;
    const uint32_t r0      = (rt << 5) + i_start;

    const uint32_t stage_l1  = c_stg.get_write_ptr();
    const uint32_t pkt_base  = c_pkt.get_write_ptr() + ROLE * RPT * 64u;
    const uint32_t recv_base = c_recv.get_write_ptr();

    if (lc == 0u) {
        // Tile-row leader: Dual-NOC DRAM read (8 full 2KB tiles/RISC) -> NOC_0 hardware multicast to all followers!
        const auto lgT = TensorAccessor(lg_a, lg_addr, 2048u);
        const uint32_t tb = rt * LG_STRIDE + LG_COL0;
        if constexpr (ROLE == 0u) {
            for (uint32_t et = 0; et < 8u; et++) {
                noc_async_read(lgT.get_noc_addr(tb + et), stage_l1 + (et << 11), 2048u);
            }
            noc_async_read_barrier();
            c_s1.wait_front(1);
            c_s1.pop_front(1);

            // Wake local ROLE 1 immediately while multicasting to follower cores!
            c_go.reserve_back(1);
            c_go.push_back(1);

            const uint32_t n_rects = get_arg_val<uint32_t>(4);
            for (uint32_t r = 0; r < n_rects; r++) {
                const uint32_t b  = 5u + r * 5u;
                const uint32_t x0 = get_arg_val<uint32_t>(b + 0u);
                const uint32_t y0 = get_arg_val<uint32_t>(b + 1u);
                const uint32_t x1 = get_arg_val<uint32_t>(b + 2u);
                const uint32_t y1 = get_arg_val<uint32_t>(b + 3u);
                const uint32_t nd = get_arg_val<uint32_t>(b + 4u);
                noc_async_write_multicast(stage_l1, get_noc_multicast_addr(x0, y0, x1, y1, stage_l1), 32768u, nd, false);
            }
            noc_async_write_barrier();

            const uint32_t val_l1 = c_pkt.get_write_ptr() + 2u * RPT * 64u;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_l1) = 1u;
            asm volatile("fence" ::: "memory");
            const uint32_t sem_rdy = get_semaphore(SEM_LGD_RDY);
            for (uint32_t r = 0; r < n_rects; r++) {
                const uint32_t b  = 5u + r * 5u;
                const uint32_t x0 = get_arg_val<uint32_t>(b + 0u);
                const uint32_t y0 = get_arg_val<uint32_t>(b + 1u);
                const uint32_t x1 = get_arg_val<uint32_t>(b + 2u);
                const uint32_t y1 = get_arg_val<uint32_t>(b + 3u);
                const uint32_t nd = get_arg_val<uint32_t>(b + 4u);
                noc_semaphore_set_multicast(val_l1, get_noc_multicast_addr(x0, y0, x1, y1, sem_rdy), nd, false);
            }
            noc_async_write_barrier();
        } else {
            for (uint32_t et = 8u; et < 16u; et++) {
                noc_async_read(lgT.get_noc_addr(tb + et), stage_l1 + (et << 11), 2048u);
            }
            noc_async_read_barrier();
            c_s1.reserve_back(1);
            c_s1.push_back(1);
            c_go.wait_front(1);
            c_go.pop_front(1);
        }
    } else {
        // Follower worker: wait single multicast semaphore -> stage_l1 is ALREADY in local L1!
        if constexpr (ROLE == 0u) {
            volatile tt_l1_ptr uint32_t* sr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LGD_RDY));
            noc_semaphore_wait(sr, 1);
            noc_semaphore_set(sr, 0);
            c_go.reserve_back(1);
            c_go.push_back(1);
        } else {
            c_go.wait_front(1);
            c_go.pop_front(1);
        }
    }

    invalidate_l1_cache();
    asm volatile("fence" ::: "memory");

    // Local-L1 unsorted min-tracker top-10 + integer LUT softmax on RPT rows!
    for (uint32_t ri = 0; ri < RPT; ri++) {
        const uint32_t m = r0 + ri;
        uint16_t* id_dst = reinterpret_cast<uint16_t*>(pkt_base + (ri << 6));
        uint16_t* wt_dst = reinterpret_cast<uint16_t*>(pkt_base + (ri << 6) + 32u);
        if (m >= valid) {
            for (uint32_t k = 0; k < K; k++) { id_dst[k] = 0; wt_dst[k] = 0; }
        } else {
            const uint32_t i  = i_start + ri;
            const uint32_t fo = ((i >> 4) << 10) + ((i & 15u) << 5);
            top10_row_local(stage_l1 + fo, id_dst, wt_dst);
        }
    }
    asm volatile("fence" ::: "memory");

    // 1-hop gather to dedicated planner core (4, 0)
    noc_async_write(pkt_base, get_noc_addr(c0_x, c0_y, recv_base + (r0 << 6)), RPT << 6);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(c0_x, c0_y, get_semaphore(SEM_GATHER)), 1);
    noc_async_atomic_barrier();
}
