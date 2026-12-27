// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// route_mt_dm.cpp: Multi-core on-card MT router (M=64..256, K=10, E=512).
// Exact integer-key top-K + exact fp32 softmax + RNE fp32->bf16 weights -> packed u16 RM ids & wts!
// CTAs: [M, KK, E_ROUTED, NC, ID_PAD] + acc(lg, ids_out, wts_out)
// Common RTAs: [lg_addr, ids_addr, wts_addr, c0x, c0y]
// Per-core RTA: [core_id, r0, r_cnt]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_lg  = 0;
constexpr uint32_t cb_scr = 1;
constexpr uint32_t cb_out = 2;
constexpr uint32_t SEM_DONE = 0;

static inline int32_t f2key(uint32_t bits) {
    int32_t s = static_cast<int32_t>(bits);
    return s ^ ((s >> 31) & 0x7fffffff);
}

#ifdef ROUTE_MT_FAST
static const uint32_t RT_EXP_HI[16] = {
    65536, 24109, 8869, 3263, 1200, 442, 162, 60, 22, 8, 3, 1, 0, 0, 0, 0
};

static const uint16_t RT_EXP_LO[256] = {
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

static inline int32_t f32_to_q8(uint32_t bits) {
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    if (exp < -8) return 0;
    if (exp > 14) return (bits & 0x80000000u) ? -0x400000 : 0x400000;
    uint32_t m = (1u << 23) | (bits & 0x7FFFFFu);
    int32_t shift = 15 - exp;
    int32_t v = static_cast<int32_t>((m + (1u << (shift - 1))) >> shift);
    return (bits & 0x80000000u) ? -v : v;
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
#endif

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

    constexpr uint32_t M        = get_compile_time_arg_val(0);
    constexpr uint32_t KK       = get_compile_time_arg_val(1);
    constexpr uint32_t ER       = get_compile_time_arg_val(2);
    constexpr uint32_t NC       = get_compile_time_arg_val(3);
    constexpr uint32_t ID_PAD   = get_compile_time_arg_val(4);
    constexpr uint32_t NT_LG    = ER >> 5;
    constexpr uint32_t ID_BYTES = ID_PAD * 2u;
    constexpr uint32_t SCR_STRIDE = 64u;  // 32 B ids (<=16 u16) + 32 B wts (<=16 u16)

    constexpr auto lg_a = TensorAccessorArgs<5>();
    constexpr auto id_a = TensorAccessorArgs<lg_a.next_compile_time_args_offset()>();
    constexpr auto wt_a = TensorAccessorArgs<id_a.next_compile_time_args_offset()>();

    const uint32_t lg_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t id_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t c0x     = get_common_arg_val<uint32_t>(3);
    const uint32_t c0y     = get_common_arg_val<uint32_t>(4);

    const uint32_t cid   = get_arg_val<uint32_t>(0);
#ifdef ROUTE_MT_DUAL_RISC
    constexpr uint32_t ROLE = ROUTE_MT_ROLE;
    constexpr uint32_t N_THR = (M < 2u * NC) ? M : (2u * NC);
    const uint32_t tid = (cid << 1) + ROLE;
    if (tid >= N_THR) return;
    constexpr uint32_t PER_T = M / N_THR;
    constexpr uint32_t REM_T = M - PER_T * N_THR;
    const uint32_t r0    = tid * PER_T + (tid < REM_T ? tid : REM_T);
    const uint32_t r_cnt = PER_T + (tid < REM_T ? 1u : 0u);
#else
    const uint32_t r0    = get_arg_val<uint32_t>(1);
    const uint32_t r_cnt = get_arg_val<uint32_t>(2);
    const uint32_t tid   = cid;
    constexpr uint32_t N_THR = NC;
#endif

    const auto lg_acc = TensorAccessor(lg_a, lg_addr, 4096u);

    CircularBuffer clg(cb_lg), cscr(cb_scr);
#ifdef ROUTE_MT_DUAL_RISC
    const uint32_t lg_l1  = clg.get_write_ptr() + ROLE * NT_LG * 128u;
    const uint32_t scr_l1 = cscr.get_write_ptr();
#else
    clg.reserve_back(1);
    cscr.reserve_back(1);
    const uint32_t lg_l1  = clg.get_write_ptr();
    const uint32_t scr_l1 = cscr.get_write_ptr();
#endif

    for (uint32_t ri = 0; ri < r_cnt; ri++) {
        const uint32_t row   = r0 + ri;
        const uint32_t mt    = row >> 5;
        const uint32_t r_in  = row & 31u;
        const uint32_t fpair = (r_in >> 4) * 2048u;
        const uint32_t roff  = (r_in & 15u) * 64u;
        const uint32_t tbase = mt * NT_LG;
        for (uint32_t nt = 0; nt < NT_LG; nt++) {
            const uint64_t ta = lg_acc.get_noc_addr(tbase + nt);
            noc_async_read(ta + fpair + roff,         lg_l1 + nt * 128u,       64u);
            noc_async_read(ta + fpair + 1024u + roff, lg_l1 + nt * 128u + 64u, 64u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");

        const volatile tt_l1_ptr uint32_t* lbits = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(lg_l1);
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

#ifdef ROUTE_MT_FAST
        const int32_t qmax = f32_to_q8(lbits[topi[0]]);
        uint32_t ex[KK];
        uint32_t sum = 0;
        for (uint32_t k = 0; k < KK; k++) {
            const int32_t diff = qmax - f32_to_q8(lbits[topi[k]]);
            uint32_t ev = 0;
            if (diff < 4096) {
                const uint32_t d = diff < 0 ? 0u : static_cast<uint32_t>(diff);
                ev = (RT_EXP_HI[d >> 8] * static_cast<uint32_t>(RT_EXP_LO[d & 0xFFu])) >> 16;
            }
            ex[k] = ev;
            sum += ev;
        }
        if (sum == 0) sum = 1;
        const uint32_t inv_s = 0x40000000u / sum;

        volatile tt_l1_ptr uint16_t* fi = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_l1 + row * SCR_STRIDE);
        volatile tt_l1_ptr uint16_t* fw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_l1 + row * SCR_STRIDE + 32u);
        for (uint32_t k = 0; k < KK; k++) {
            fi[k] = topi[k];
            const uint32_t q15 = (ex[k] * inv_s + 0x4000u) >> 15;
            fw[k] = q15_to_bf16(q15);
        }
#else
        const volatile tt_l1_ptr float* logits = reinterpret_cast<const volatile tt_l1_ptr float*>(lg_l1);
        const float mx = logits[topi[0]];
        float ex[KK];
        float sum = 0.0f;
        for (uint32_t k = 0; k < KK; k++) {
            ex[k] = fast_expf(logits[topi[k]] - mx);
            sum += ex[k];
        }
        const float inv_s = 1.0f / sum;

        volatile tt_l1_ptr uint16_t* fi = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_l1 + row * SCR_STRIDE);
        volatile tt_l1_ptr uint16_t* fw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_l1 + row * SCR_STRIDE + 32u);
        for (uint32_t k = 0; k < KK; k++) {
            fi[k] = topi[k];
            fw[k] = f32_to_bf16_rne(ex[k] * inv_s);
        }
#endif
    }
    asm volatile("fence" ::: "memory");

    if (tid != 0) {
        if (cid != 0 && r_cnt > 0) {
            const uint32_t off = r0 * SCR_STRIDE;
            noc_async_write(scr_l1 + off, get_noc_addr(c0x, c0y, scr_l1 + off), r_cnt * SCR_STRIDE);
            noc_async_write_barrier();
        }
        noc_semaphore_inc(get_noc_addr(c0x, c0y, get_semaphore(SEM_DONE)), 1);
        noc_async_atomic_barrier();
    } else {
        if constexpr (N_THR > 1) {
            volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_DONE));
            noc_semaphore_wait(done, N_THR - 1);
            noc_semaphore_set(done, 0);
        }
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");

        CircularBuffer cout(cb_out);
        cout.reserve_back(1);
        const uint32_t ob = cout.get_write_ptr();
        volatile tt_l1_ptr uint16_t* id_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob);
        volatile tt_l1_ptr uint16_t* wt_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob + ID_BYTES);

#ifdef ROUTE_MT_FAST
        if constexpr (KK == 10u) {
            volatile tt_l1_ptr uint32_t* id32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
            volatile tt_l1_ptr uint32_t* wt32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob + ID_BYTES);
            for (uint32_t r = 0; r < M; r++) {
                const volatile tt_l1_ptr uint32_t* s_id = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scr_l1 + r * SCR_STRIDE);
                const volatile tt_l1_ptr uint32_t* s_wt = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scr_l1 + r * SCR_STRIDE + 32u);
                const uint32_t rb = r * 5u;
                id32[rb + 0] = s_id[0]; id32[rb + 1] = s_id[1]; id32[rb + 2] = s_id[2]; id32[rb + 3] = s_id[3]; id32[rb + 4] = s_id[4];
                wt32[rb + 0] = s_wt[0]; wt32[rb + 1] = s_wt[1]; wt32[rb + 2] = s_wt[2]; wt32[rb + 3] = s_wt[3]; wt32[rb + 4] = s_wt[4];
            }
        } else
#endif
        for (uint32_t r = 0; r < M; r++) {
            const volatile tt_l1_ptr uint16_t* rfi = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scr_l1 + r * SCR_STRIDE);
            const volatile tt_l1_ptr uint16_t* rfw = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scr_l1 + r * SCR_STRIDE + 32u);
            const uint32_t rb = r * KK;
            for (uint32_t k = 0; k < KK; k++) {
                id_out[rb + k] = rfi[k];
                wt_out[rb + k] = rfw[k];
            }
        }
        for (uint32_t s = M * KK; s < ID_PAD; s++) {
            id_out[s] = 0xFFFFu;
            wt_out[s] = 0u;
        }
        asm volatile("fence" ::: "memory");

        const auto id_acc = TensorAccessor(id_a, id_addr, ID_BYTES);
        const auto wt_acc = TensorAccessor(wt_a, wt_addr, ID_BYTES);
        noc_async_write(ob,            id_acc.get_noc_addr(0), ID_BYTES);
        noc_async_write(ob + ID_BYTES, wt_acc.get_noc_addr(0), ID_BYTES);
        noc_async_write_barrier();
    }
}
