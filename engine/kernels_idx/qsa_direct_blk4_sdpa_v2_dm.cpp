// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_direct_blk4_sdpa_v2_dm.cpp: Wave 9D Fused Direct-blk4 Sparse SDPA + Sigmoid-Gate + Direct o_mt!
//   Upgrades over v1:
//     1) Reads compact q_tiled [1, NH, M_PAD, 256] (5.3x less DRAM traffic, 1 single barrier!)
//     2) Overlaps compact dynamic pt_all read behind DM0 hash-table dedup (zero cold pt_all stall!)
//     3) On root (p_id == 0), reads G directly from qkv into freed cb_q -> fuses * sigmoid(G) in FP32 DEST!
//     4) Writes final gated output directly into o_mt [1, 1, M, NH * 256] in 64-B-aligned strips (128/256 B),
//        completely eliminating gpk, attn, and attnpo!
//
// CTAs: [ROLE, R_PER_STR, NH, P_CORES, K_CHUNK_T, NB_MAX_4, PT_BYTES, POS_BYTES, MT_TILES, SRC_XT, BASE_G,
//        acc(q_tiled), acc(ks), acc(vs), acc(bi), acc(pos), acc(pt), acc(qkv), acc(o_mt)]
// Common RTAs: [q_addr, ks_addr, vs_addr, bi_addr, pos_addr, pt_addr, qkv_addr, o_addr]
// Per-core RTAs: [b_id, p_id, par_x, par_y, cx0, cy0, ..., cx5, cy5]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_q     = 0u;
constexpr uint32_t cb_q_sc  = 1u;
constexpr uint32_t cb_k     = 2u;
constexpr uint32_t cb_v     = 3u;
constexpr uint32_t cb_mask  = 4u;
constexpr uint32_t cb_zero  = 5u;
constexpr uint32_t cb_ctl   = 6u;
constexpr uint32_t cb_ublk  = 7u;
constexpr uint32_t cb_tmp_k = 8u;
constexpr uint32_t cb_tmp_v = 9u;
constexpr uint32_t cb_rx    = 26u;
constexpr uint32_t cb_tx    = 27u;

constexpr uint32_t SEM_RDY  = 0u;
constexpr uint32_t SEM_DONE = 1u;

constexpr uint32_t DHT      = 8u;
constexpr uint32_t TB8      = 1088u;
constexpr uint32_t TB16     = 2048u;
constexpr uint32_t BI_PAGE  = 2048u;
constexpr uint32_t TOPB     = 512u;

// -131072.0f (-2^17 exact) in bfloat16 = 0xC800: finite, exp(-131072) == 0.0f exact, zero NaN risk!
constexpr uint16_t NEG_BF16 = 0xC800u;

constexpr uint32_t align64(uint32_t n) {
    return (n + 63u) & ~63u;
}

FORCE_INLINE uint32_t rowoff_bf16(uint32_t r, uint32_t c) {
    return ((r >> 4) * 1024u) + (c * 512u) + ((r & 15u) * 32u);
}

FORCE_INLINE void copy32_l1(uint32_t dst_addr, uint32_t src_addr) {
    const uint32_t* __restrict s = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* __restrict d       = reinterpret_cast<uint32_t*>(dst_addr);
    uint32_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3];
    uint32_t a4 = s[4], a5 = s[5], a6 = s[6], a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3;
    d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
}

FORCE_INLINE void copy64_l1(uint32_t dst_addr, uint32_t src_addr) {
    const uint32_t* __restrict s = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* __restrict d       = reinterpret_cast<uint32_t*>(dst_addr);
    uint32_t a0 = s[0],  a1 = s[1],  a2 = s[2],  a3 = s[3];
    uint32_t a4 = s[4],  a5 = s[5],  a6 = s[6],  a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3;
    d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
    uint32_t b0 = s[8],  b1 = s[9],  b2 = s[10], b3 = s[11];
    uint32_t b4 = s[12], b5 = s[13], b6 = s[14], b7 = s[15];
    d[8] = b0; d[9] = b1; d[10] = b2; d[11] = b3;
    d[12] = b4; d[13] = b5; d[14] = b6; d[15] = b7;
}

FORCE_INLINE void zero64_l1(uint32_t dst_addr) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
#pragma GCC unroll 16
    for (uint32_t i = 0; i < 16u; ++i) d[i] = 0u;
}

FORCE_INLINE void unpack_blk4_slot(uint32_t p_out, uint32_t blk_addr, uint32_t s) {
    const uint32_t fr  = s >> 2;
    const uint32_t sub = s & 3u;
    const uint32_t r4  = sub << 2;
    const uint32_t f0  = fr << 1;
    const uint32_t f1  = f0 + 1u;
    const uint32_t e0i = f0 * 4u + sub;
    const uint32_t e1i = f1 * 4u + sub;
    const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
    const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

    const uint32_t* b_exp = reinterpret_cast<const uint32_t*>(blk_addr);
    const uint32_t  b_man = blk_addr + 64u;

    for (uint32_t d = 0; d < DHT; ++d) {
        const uint32_t tb = p_out + d * TB8;
        uint32_t* t_exp = reinterpret_cast<uint32_t*>(tb);
        t_exp[e0i] = b_exp[d * 2u + 0u];
        t_exp[e1i] = b_exp[d * 2u + 1u];
        copy64_l1(tb + m0o, b_man + (d * 2u + 0u) * 64u);
        copy64_l1(tb + m1o, b_man + (d * 2u + 1u) * 64u);
    }
}

FORCE_INLINE void zero_blk4_slot(uint32_t p_out, uint32_t s) {
    const uint32_t fr  = s >> 2;
    const uint32_t sub = s & 3u;
    const uint32_t r4  = sub << 2;
    const uint32_t f0  = fr << 1;
    const uint32_t f1  = f0 + 1u;
    const uint32_t e0i = f0 * 4u + sub;
    const uint32_t e1i = f1 * 4u + sub;
    const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
    const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

    for (uint32_t d = 0; d < DHT; ++d) {
        const uint32_t tb = p_out + d * TB8;
        uint32_t* t_exp = reinterpret_cast<uint32_t*>(tb);
        t_exp[e0i] = 0u;
        t_exp[e1i] = 0u;
        zero64_l1(tb + m0o);
        zero64_l1(tb + m1o);
    }
}

#ifdef SDPA_V2_DM_OPT
FORCE_INLINE void zero64_l1_fast(uint32_t dst_addr) {
    uint32_t* __restrict d = reinterpret_cast<uint32_t*>(dst_addr);
#pragma GCC unroll 16
    for (uint32_t i = 0; i < 16u; ++i) d[i] = 0u;
}

FORCE_INLINE void unpack_blk4_slot_opt(uint32_t p_out, uint32_t blk_addr, uint32_t s) {
    const uint32_t fr  = s >> 2;
    const uint32_t sub = s & 3u;
    const uint32_t r4  = sub << 2;
    const uint32_t f0  = fr << 1;
    const uint32_t f1  = f0 + 1u;
    const uint32_t e0i = f0 * 4u + sub;
    const uint32_t e1i = f1 * 4u + sub;
    const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
    const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

    const uint32_t* __restrict b_exp = reinterpret_cast<const uint32_t*>(blk_addr);
    uint32_t b_man = blk_addr + 64u;
    uint32_t tb = p_out;

    for (uint32_t d = 0; d < DHT; ++d) {
        uint32_t* __restrict t_exp = reinterpret_cast<uint32_t*>(tb);
        t_exp[e0i] = b_exp[d * 2u + 0u];
        t_exp[e1i] = b_exp[d * 2u + 1u];
        copy64_l1(tb + m0o, b_man);
        copy64_l1(tb + m1o, b_man + 64u);
        b_man += 128u;
        tb += TB8;
    }
}

FORCE_INLINE void zero_blk4_slot_opt(uint32_t p_out, uint32_t s) {
    const uint32_t fr  = s >> 2;
    const uint32_t sub = s & 3u;
    const uint32_t r4  = sub << 2;
    const uint32_t f0  = fr << 1;
    const uint32_t f1  = f0 + 1u;
    const uint32_t e0i = f0 * 4u + sub;
    const uint32_t e1i = f1 * 4u + sub;
    const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
    const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

    uint32_t tb = p_out;
    for (uint32_t d = 0; d < DHT; ++d) {
        uint32_t* __restrict t_exp = reinterpret_cast<uint32_t*>(tb);
        t_exp[e0i] = 0u;
        t_exp[e1i] = 0u;
        zero64_l1_fast(tb + m0o);
        zero64_l1_fast(tb + m1o);
        tb += TB8;
    }
}
#endif

#ifdef SDPA_V2_FAST
template <bool POSTED = false>
FORCE_INLINE void unpack_blk4_slot_dma_t(uint32_t p_out, uint32_t blk_addr, uint32_t s) {
    const uint32_t fr  = s >> 2;
    const uint32_t sub = s & 3u;
    const uint32_t r4  = sub << 2;
    const uint32_t f0  = fr << 1;
    const uint32_t f1  = f0 + 1u;
    const uint32_t e0i = f0 * 4u + sub;
    const uint32_t e1i = f1 * 4u + sub;
    const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
    const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

    const volatile tt_l1_ptr uint32_t* b_exp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(blk_addr);
    const uint32_t  b_man = blk_addr + 64u;

    for (uint32_t d = 0; d < DHT; ++d) {
        const uint32_t tb = p_out + d * TB8;
        volatile tt_l1_ptr uint32_t* t_exp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tb);
        t_exp[e0i] = b_exp[d * 2u + 0u];
        t_exp[e1i] = b_exp[d * 2u + 1u];
        noc_async_write_one_packet_with_state<POSTED>(b_man + (d * 2u + 0u) * 64u, tb + m0o);
        noc_async_write_one_packet_with_state<POSTED>(b_man + (d * 2u + 1u) * 64u, tb + m1o);
    }
}

template <bool POSTED = false>
FORCE_INLINE void zero_blk4_slot_dma_t(uint32_t p_out, uint32_t zero64_l1, uint32_t s) {
    const uint32_t fr  = s >> 2;
    const uint32_t sub = s & 3u;
    const uint32_t r4  = sub << 2;
    const uint32_t f0  = fr << 1;
    const uint32_t f1  = f0 + 1u;
    const uint32_t e0i = f0 * 4u + sub;
    const uint32_t e1i = f1 * 4u + sub;
    const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
    const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

    for (uint32_t d = 0; d < DHT; ++d) {
        const uint32_t tb = p_out + d * TB8;
        volatile tt_l1_ptr uint32_t* t_exp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tb);
        t_exp[e0i] = 0u;
        t_exp[e1i] = 0u;
        noc_async_write_one_packet_with_state<POSTED>(zero64_l1, tb + m0o);
        noc_async_write_one_packet_with_state<POSTED>(zero64_l1, tb + m1o);
    }
}

FORCE_INLINE void unpack_blk4_slot_dma(uint32_t p_out, uint32_t blk_addr, uint32_t s) {
#ifdef SDPA_V2_POSTED_SORT
    unpack_blk4_slot_dma_t<true>(p_out, blk_addr, s);
#else
    unpack_blk4_slot_dma_t<false>(p_out, blk_addr, s);
#endif
}

FORCE_INLINE void zero_blk4_slot_dma(uint32_t p_out, uint32_t zero64_l1, uint32_t s) {
#ifdef SDPA_V2_POSTED_SORT
    zero_blk4_slot_dma_t<true>(p_out, zero64_l1, s);
#else
    zero_blk4_slot_dma_t<false>(p_out, zero64_l1, s);
#endif
}
#endif

static constexpr uint32_t NIB_LO[16] = {
    (uint32_t(NEG_BF16) << 16) | NEG_BF16,
    (uint32_t(NEG_BF16) << 16) | 0x0000u,
    (0x0000u << 16)            | NEG_BF16,
    0x00000000u,
    (uint32_t(NEG_BF16) << 16) | NEG_BF16,
    (uint32_t(NEG_BF16) << 16) | 0x0000u,
    (0x0000u << 16)            | NEG_BF16,
    0x00000000u,
    (uint32_t(NEG_BF16) << 16) | NEG_BF16,
    (uint32_t(NEG_BF16) << 16) | 0x0000u,
    (0x0000u << 16)            | NEG_BF16,
    0x00000000u,
    (uint32_t(NEG_BF16) << 16) | NEG_BF16,
    (uint32_t(NEG_BF16) << 16) | 0x0000u,
    (0x0000u << 16)            | NEG_BF16,
    0x00000000u,
};

static constexpr uint32_t NIB_HI[16] = {
    (uint32_t(NEG_BF16) << 16) | NEG_BF16,
    (uint32_t(NEG_BF16) << 16) | NEG_BF16,
    (uint32_t(NEG_BF16) << 16) | NEG_BF16,
    (uint32_t(NEG_BF16) << 16) | NEG_BF16,
    (uint32_t(NEG_BF16) << 16) | 0x0000u,
    (uint32_t(NEG_BF16) << 16) | 0x0000u,
    (uint32_t(NEG_BF16) << 16) | 0x0000u,
    (uint32_t(NEG_BF16) << 16) | 0x0000u,
    (0x0000u << 16)            | NEG_BF16,
    (0x0000u << 16)            | NEG_BF16,
    (0x0000u << 16)            | NEG_BF16,
    (0x0000u << 16)            | NEG_BF16,
    0x00000000u,
    0x00000000u,
    0x00000000u,
    0x00000000u,
};

template <uint32_t R_PER_QT, uint32_t NH>
static __attribute__((noinline)) void build_mask_tile_r2fast(
    uint32_t tile_addr,
    uint32_t mask_base,
    uint8_t* row_state,
    const uint32_t* tmasks,
    uint32_t qt,
    uint32_t n_valid_blks
) {
    const uint32_t slot = (tile_addr - mask_base) >> 11;
    uint8_t* rstate = row_state + slot * 4u;
    uint32_t all_m = 0u;
    uint32_t any_m = 0u;
    if (__builtin_expect(n_valid_blks == 8u, 1)) {
        const uint32_t m0 = tmasks[0], m1 = tmasks[1], m2 = tmasks[2], m3 = tmasks[3];
        const uint32_t m4 = tmasks[4], m5 = tmasks[5], m6 = tmasks[6], m7 = tmasks[7];
        all_m = m0 & m1 & m2 & m3 & m4 & m5 & m6 & m7;
        any_m = m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7;
    } else {
        for (uint32_t s = 0; s < n_valid_blks; ++s) any_m |= tmasks[s];
    }
    constexpr uint32_t NEG_W = (uint32_t(NEG_BF16) << 16) | NEG_BF16;
    uint32_t f0_w[8], f1_w[8];
    const uint32_t r_base = qt * 4u;
    for (uint32_t lr = 0; lr < R_PER_QT; ++lr) {
        const uint32_t sh = (r_base + lr) * 4u;
        if (((all_m >> sh) & 0xFu) == 0xFu) {
            if (__builtin_expect(rstate[lr] == 0u, 1)) continue;
            for (uint32_t h = 0; h < NH; ++h) {
                const uint32_t qrow = lr * NH + h;
                uint32_t* __restrict d0 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 0u));
                uint32_t* __restrict d1 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 1u));
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8u; ++w) { d0[w] = 0u; d1[w] = 0u; }
            }
            rstate[lr] = 0u;
        } else if (((any_m >> sh) & 0xFu) == 0u) {
            if (__builtin_expect(rstate[lr] == 1u, 1)) continue;
            for (uint32_t h = 0; h < NH; ++h) {
                const uint32_t qrow = lr * NH + h;
                uint32_t* __restrict d0 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 0u));
                uint32_t* __restrict d1 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 1u));
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8u; ++w) { d0[w] = NEG_W; d1[w] = NEG_W; }
            }
            rstate[lr] = 1u;
        } else {
            for (uint32_t s = 0; s < 4u; ++s) {
                const uint32_t nib = (s < n_valid_blks) ? ((tmasks[s] >> sh) & 0xFu) : 0u;
                f0_w[2u * s]      = NIB_LO[nib];
                f0_w[2u * s + 1u] = NIB_HI[nib];
            }
            for (uint32_t s = 0; s < 4u; ++s) {
                const uint32_t s4 = s + 4u;
                const uint32_t nib = (s4 < n_valid_blks) ? ((tmasks[s4] >> sh) & 0xFu) : 0u;
                f1_w[2u * s]      = NIB_LO[nib];
                f1_w[2u * s + 1u] = NIB_HI[nib];
            }
            for (uint32_t h = 0; h < NH; ++h) {
                const uint32_t qrow = lr * NH + h;
                uint32_t* __restrict d0 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 0u));
                uint32_t* __restrict d1 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 1u));
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8u; ++w) { d0[w] = f0_w[w]; d1[w] = f1_w[w]; }
            }
            rstate[lr] = 2u;
        }
    }
}

template <uint32_t R_PER_STR, uint32_t NH>
static __attribute__((noinline)) void unpack_tiled_strips_to_q(
    uint32_t dst_l1,
    uint32_t src_tmp,
    uint32_t strip_b
) {
    for (uint32_t h = 0; h < NH; ++h) {
        for (uint32_t d = 0; d < 8u; ++d) {
            const uint32_t s0 = src_tmp + ((h * 8u + d) * 2u + 0u) * strip_b;
            const uint32_t s1 = src_tmp + ((h * 8u + d) * 2u + 1u) * strip_b;
            for (uint32_t r = 0; r < R_PER_STR; ++r) {
                const uint32_t qt    = r >> 2;
                const uint32_t lr    = r & 3u;
                const uint32_t qrow  = lr * NH + h;
                const uint32_t dst_t = dst_l1 + (qt * 8u + d) * TB16;
                copy32_l1(dst_t + rowoff_bf16(qrow, 0u), s0 + r * 32u);
                copy32_l1(dst_t + rowoff_bf16(qrow, 1u), s1 + r * 32u);
            }
        }
    }
}
} // namespace

void kernel_main() {
    constexpr uint32_t ROLE      = get_compile_time_arg_val(0);
    constexpr uint32_t R_PER_STR = get_compile_time_arg_val(1);
    constexpr uint32_t NH        = get_compile_time_arg_val(2);
    constexpr uint32_t P_CORES   = get_compile_time_arg_val(3);
    constexpr uint32_t K_CHUNK_T = get_compile_time_arg_val(4);
    constexpr uint32_t NB_MAX_4  = get_compile_time_arg_val(5);
    constexpr uint32_t PT_BYTES  = get_compile_time_arg_val(6);
    constexpr uint32_t POS_BYTES = get_compile_time_arg_val(7);
    constexpr uint32_t MT_TILES  = get_compile_time_arg_val(8);
    constexpr uint32_t SRC_XT    = get_compile_time_arg_val(9);
    constexpr uint32_t BASE_G    = get_compile_time_arg_val(10);

    constexpr uint32_t SQ_T      = (R_PER_STR <= 4u) ? 1u : 2u;
    constexpr uint32_t R_PER_QT  = (R_PER_STR <= 4u) ? R_PER_STR : 4u;
    constexpr uint32_t BLKS_CH   = K_CHUNK_T * 8u;
    constexpr uint32_t MAX_U     = R_PER_STR * TOPB + 16u;
#ifdef SDPA_V2_FAST
    constexpr bool     SPLIT_DEDUP = (P_CORES > 1u);
    constexpr uint32_t HT_SIZE   = SPLIT_DEDUP
        ? ((R_PER_STR <= 1u) ? 512u : ((R_PER_STR <= 2u) ? 1024u : ((R_PER_STR <= 4u) ? 2048u : 4096u)))
        : ((R_PER_STR <= 1u) ? 1024u : ((R_PER_STR <= 2u) ? 2048u : ((R_PER_STR <= 4u) ? 4096u : 8192u)));
    constexpr uint32_t HT_MASK   = HT_SIZE - 1u;
    constexpr uint32_t HT_SHIFT  = (HT_SIZE == 512u) ? 23u : ((HT_SIZE == 1024u) ? 22u : ((HT_SIZE == 2048u) ? 21u : ((HT_SIZE == 4096u) ? 20u : 19u)));
#else
    constexpr uint32_t HT_SIZE   = (R_PER_STR <= 1u) ? 1024u : ((R_PER_STR <= 2u) ? 2048u : ((R_PER_STR <= 4u) ? 4096u : 8192u));
    constexpr uint32_t HT_MASK   = HT_SIZE - 1u;
    constexpr uint32_t HT_SHIFT  = (HT_SIZE == 1024u) ? 22u : ((HT_SIZE == 2048u) ? 21u : ((HT_SIZE == 4096u) ? 20u : 19u));
#endif

    constexpr auto q_a    = TensorAccessorArgs<11>();
    constexpr auto ks_a   = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto vs_a   = TensorAccessorArgs<ks_a.next_compile_time_args_offset()>();
    constexpr auto bi_a   = TensorAccessorArgs<vs_a.next_compile_time_args_offset()>();
    constexpr auto pos_a  = TensorAccessorArgs<bi_a.next_compile_time_args_offset()>();
    constexpr auto pt_a   = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();
    constexpr auto qkv_a  = TensorAccessorArgs<pt_a.next_compile_time_args_offset()>();
    constexpr auto o_a    = TensorAccessorArgs<qkv_a.next_compile_time_args_offset()>();

    const uint32_t q_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t ks_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t vs_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t bi_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t pos_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t pt_addr  = get_common_arg_val<uint32_t>(5);
    const uint32_t qkv_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t o_addr   = get_common_arg_val<uint32_t>(7);

    const uint32_t b_id     = get_arg_val<uint32_t>(0);
    const uint32_t p_id     = get_arg_val<uint32_t>(1);
    const uint32_t parent_x = get_arg_val<uint32_t>(2);
    const uint32_t parent_y = get_arg_val<uint32_t>(3);

    constexpr uint32_t OFF_HDR   = 0u;
#ifdef SDPA_V2_FAST
    constexpr uint32_t OFF_ZERO64 = 64u;
    constexpr uint32_t OFF_PHYS   = 128u;
#else
    constexpr uint32_t OFF_PHYS   = 64u;
#endif
    constexpr uint32_t OFF_TMASK = OFF_PHYS + align64(MAX_U * 4u);
    constexpr uint32_t OFF_POS   = OFF_TMASK + align64(MAX_U * 4u);
    constexpr uint32_t OFF_PT    = OFF_POS + align64(POS_BYTES);
    constexpr uint32_t OFF_BI    = OFF_PT + align64(PT_BYTES);
    constexpr uint32_t OFF_UB4   = OFF_BI + align64(R_PER_STR * BI_PAGE);
    constexpr uint32_t OFF_HT    = OFF_UB4 + align64(MAX_U * 4u);

    if constexpr (ROLE == 0u) {
        CircularBuffer cublk(cb_ublk), cctl(cb_ctl), ck(cb_k);
        const auto ksT  = TensorAccessor(ks_a,  ks_addr,  TB8);
        const auto biT  = TensorAccessor(bi_a,  bi_addr,  BI_PAGE);
        const auto posT = TensorAccessor(pos_a, pos_addr, POS_BYTES);
        const auto ptT  = TensorAccessor(pt_a,  pt_addr,  PT_BYTES);

        cublk.reserve_back(1);
        const uint32_t u_base = cublk.get_write_ptr();
        const uint32_t p_pos  = u_base + OFF_POS;
        const uint32_t p_pt   = u_base + OFF_PT;
        const uint32_t p_bi   = u_base + OFF_BI;

        // Read pos + blk_ids first; issue compact dynamic pt_all read OVERLAPPED with dedup!
        noc_async_read(posT.get_noc_addr(0), p_pos, POS_BYTES);
        for (uint32_t r = 0; r < R_PER_STR; ++r) {
            noc_async_read(biT.get_noc_addr(b_id * R_PER_STR + r), p_bi + r * BI_PAGE, BI_PAGE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t* pos_b   = reinterpret_cast<const uint32_t*>(p_pos) + b_id * R_PER_STR;
        const uint32_t* blk_buf = reinterpret_cast<const uint32_t*>(p_bi);
        uint32_t* phys_b4       = reinterpret_cast<uint32_t*>(u_base + OFF_PHYS);
        uint32_t* u_tmask       = reinterpret_cast<uint32_t*>(u_base + OFF_TMASK);
        uint32_t* u_b4          = reinterpret_cast<uint32_t*>(u_base + OFF_UB4);
        uint16_t* ht_idx        = reinterpret_cast<uint16_t*>(u_base + OFF_HT);

        bool all_short = true;
        uint32_t p_max = 0u;
        for (uint32_t r = 0; r < R_PER_STR; ++r) {
            const uint32_t pr = pos_b[r];
            if (pr >= 2048u) all_short = false;
            if (pr > p_max) p_max = pr;
        }

        // Launch compact pt_all read asynchronously BEFORE dedup!
        const uint32_t n_act_pg = (p_max >> 10) + 1u;
        uint32_t pt_rd = ((n_act_pg << 2) + 63u) & ~63u;
        if (pt_rd > PT_BYTES) pt_rd = PT_BYTES;
        noc_async_read(ptT.get_noc_addr(b_id), p_pt, pt_rd);

        uint32_t nu = 0u;
#ifdef SDPA_V2_FAST
        uint32_t ch_cnt = 0u, n_act_p = 0u, ch_start = 0u;
        auto is_my_blk = [&](uint32_t b4) -> bool {
            if constexpr (!SPLIT_DEDUP) {
                return true;
            } else if constexpr ((P_CORES & (P_CORES - 1u)) == 0u) {
                return (b4 & (P_CORES - 1u)) == p_id;
            } else {
                return (b4 % P_CORES) == p_id;
            }
        };
        if (all_short) {
            const uint32_t nb_short = (p_max >> 2) + 1u;
            const uint32_t n_ch     = (nb_short + BLKS_CH - 1u) / BLKS_CH;
            n_act_p                 = (n_ch < P_CORES) ? n_ch : P_CORES;
            const uint32_t ch_per   = n_ch / P_CORES;
            const uint32_t ch_rem   = n_ch % P_CORES;
            const uint32_t g_ch0    = p_id * ch_per + ((p_id < ch_rem) ? p_id : ch_rem);
            ch_cnt                  = ch_per + ((p_id < ch_rem) ? 1u : 0u);
            const uint32_t b_lo     = g_ch0 * BLKS_CH;
            const uint32_t b_hi_raw = (g_ch0 + ch_cnt) * BLKS_CH;
            const uint32_t b_hi     = (b_hi_raw < nb_short) ? b_hi_raw : nb_short;
            for (uint32_t b4 = b_lo; b4 < b_hi; ++b4) {
                uint32_t tm = 0u;
                for (uint32_t r = 0; r < R_PER_STR; ++r) {
                    const uint32_t pr  = pos_b[r];
                    const uint32_t lim = pr >> 2;
                    if (b4 < lim) {
                        tm |= (0xFu << (r * 4u));
                    } else if (b4 == lim) {
                        const uint32_t sub_m = (1u << ((pr & 3u) + 1u)) - 1u;
                        tm |= (sub_m << (r * 4u));
                    }
                }
                u_b4[nu] = b4;
                u_tmask[nu] = tm;
                nu++;
            }
            ch_start = 0u;
        } else {
            if constexpr (R_PER_STR == 1u) {
                const uint32_t pr = pos_b[0];
                for (uint32_t i = 0; i < TOPB; ++i) {
                    const uint32_t b4 = blk_buf[i];
                    if (b4 < NB_MAX_4 && is_my_blk(b4)) {
                        u_b4[nu] = b4;
                        u_tmask[nu] = 0xFu;
                        nu++;
                    }
                }
                const uint32_t tail_len = (pr + 1u) & 3u;
                const uint32_t b4_tail  = (pr + 1u) >> 2;
                if (tail_len > 0u && b4_tail < NB_MAX_4 && is_my_blk(b4_tail)) {
                    u_b4[nu] = b4_tail;
                    u_tmask[nu] = (1u << tail_len) - 1u;
                    nu++;
                }
            } else {
                uint32_t* ht32 = reinterpret_cast<uint32_t*>(ht_idx);
#pragma GCC unroll 8
                for (uint32_t i = 0; i < (HT_SIZE >> 1); ++i) ht32[i] = 0xFFFFFFFFu;

                auto insert_blk = [&](uint32_t b4, uint32_t mask) {
                    uint32_t h = ((b4 * 2654435761u) >> HT_SHIFT) & HT_MASK;
                    while (true) {
                        const uint16_t idx = ht_idx[h];
                        if (idx == 0xFFFFu) {
                            ht_idx[h] = static_cast<uint16_t>(nu);
                            u_b4[nu] = b4;
                            u_tmask[nu] = mask;
                            nu++;
                            return;
                        }
                        if (u_b4[idx] == b4) {
                            u_tmask[idx] |= mask;
                            return;
                        }
                        h = (h + 1u) & HT_MASK;
                    }
                };

                for (uint32_t r = 0; r < R_PER_STR; ++r) {
                    const uint32_t pr = pos_b[r];
                    const uint32_t rsh = r * 4u;
                    if (pr < 2048u) {
                        const uint32_t lim = pr >> 2;
                        for (uint32_t b4 = 0; b4 < lim; ++b4) {
                            if (is_my_blk(b4)) insert_blk(b4, 0xFu << rsh);
                        }
                        if (is_my_blk(lim)) {
                            const uint32_t sub_m = (1u << ((pr & 3u) + 1u)) - 1u;
                            insert_blk(lim, sub_m << rsh);
                        }
                    } else {
                        const uint32_t* row_bi = blk_buf + r * TOPB;
                        const uint32_t full_m  = 0xFu << rsh;
                        if (r == 0u) {
                            for (uint32_t i = 0; i < TOPB; ++i) {
                                const uint32_t b4 = row_bi[i];
                                if (b4 < NB_MAX_4 && is_my_blk(b4)) {
                                    uint32_t h = ((b4 * 2654435761u) >> HT_SHIFT) & HT_MASK;
                                    while (ht_idx[h] != 0xFFFFu) h = (h + 1u) & HT_MASK;
                                    ht_idx[h] = static_cast<uint16_t>(nu);
                                    u_b4[nu] = b4;
                                    u_tmask[nu] = 0xFu;
                                    nu++;
                                }
                            }
                        } else {
                            for (uint32_t i = 0; i < TOPB; ++i) {
                                const uint32_t b4 = row_bi[i];
                                if (b4 < NB_MAX_4 && is_my_blk(b4)) insert_blk(b4, full_m);
                            }
                        }
                        const uint32_t tail_len = (pr + 1u) & 3u;
                        const uint32_t b4_tail  = (pr + 1u) >> 2;
                        if (tail_len > 0u && b4_tail < NB_MAX_4 && is_my_blk(b4_tail)) {
                            const uint32_t sub_m = (1u << tail_len) - 1u;
                            insert_blk(b4_tail, sub_m << rsh);
                        }
                    }
                }
            }
            if constexpr (SPLIT_DEDUP) {
                n_act_p = P_CORES;
                ch_start = 0u;
                ch_cnt = (nu == 0u) ? 1u : ((nu + BLKS_CH - 1u) / BLKS_CH);
            } else {
                const uint32_t n_ch = (nu + BLKS_CH - 1u) / BLKS_CH;
                n_act_p = (n_ch < P_CORES) ? n_ch : P_CORES;
                ch_start = 0u;
                ch_cnt = n_ch;
            }
        }

        // Complete overlapped pt_all read right before translating this core's slice
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t* pt_b = reinterpret_cast<const uint32_t*>(p_pt);
        for (uint32_t i = 0u; i < nu; ++i) {
            const uint32_t b4 = u_b4[i];
            phys_b4[i] = (pt_b[b4 >> 8] << 8) | (b4 & 255u);
        }
#ifdef SDPA_V2_POSTED_SORT
        // 1-pass L1 page-bucket counting sort of (phys_b4, u_tmask) by phys_page = phys_b4 >> 8:
        // turns random 250k GDDR6 row-misses into sequential open-page bursts using dead L1 buffers (0 extra L1)!
        if (!all_short && nu > 32u && (nu * 4u <= R_PER_STR * BI_PAGE)) {
            constexpr uint32_t NBKT = 288u;
            uint16_t* bcnt = ht_idx;
            for (uint32_t p = 0u; p < NBKT; ++p) bcnt[p] = 0u;
            for (uint32_t i = 0u; i < nu; ++i) {
                uint32_t pg = phys_b4[i] >> 8;
                if (pg >= NBKT) pg = NBKT - 1u;
                bcnt[pg]++;
            }
            uint32_t acc = 0u;
            for (uint32_t p = 0u; p < NBKT; ++p) {
                const uint32_t c = bcnt[p];
                bcnt[p] = static_cast<uint16_t>(acc);
                acc += c;
            }
            uint32_t* phys_tmp  = u_b4;
            uint32_t* tmask_tmp = reinterpret_cast<uint32_t*>(p_bi);
            for (uint32_t i = 0u; i < nu; ++i) {
                const uint32_t pb = phys_b4[i];
                uint32_t pg = pb >> 8;
                if (pg >= NBKT) pg = NBKT - 1u;
                const uint32_t dst = bcnt[pg]++;
                phys_tmp[dst]  = pb;
                tmask_tmp[dst] = u_tmask[i];
            }
            for (uint32_t i = 0u; i < nu; ++i) {
                phys_b4[i] = phys_tmp[i];
                u_tmask[i] = tmask_tmp[i];
            }
        }
#endif
#ifndef SDPA_V2_DM_OPT
        zero64_l1(u_base + OFF_ZERO64);
#endif
#else
        if (all_short) {
            const uint32_t nb_short = (p_max >> 2) + 1u;
            for (uint32_t b4 = 0; b4 < nb_short; ++b4) {
                uint32_t tm = 0u;
                for (uint32_t r = 0; r < R_PER_STR; ++r) {
                    const uint32_t pr  = pos_b[r];
                    const uint32_t lim = pr >> 2;
                    if (b4 < lim) {
                        tm |= (0xFu << (r * 4u));
                    } else if (b4 == lim) {
                        const uint32_t sub_m = (1u << ((pr & 3u) + 1u)) - 1u;
                        tm |= (sub_m << (r * 4u));
                    }
                }
                u_b4[b4] = b4;
                u_tmask[b4] = tm;
            }
            nu = nb_short;
        } else if constexpr (R_PER_STR == 1u) {
            const uint32_t pr = pos_b[0];
            for (uint32_t i = 0; i < TOPB; ++i) {
                const uint32_t b4 = blk_buf[i];
                if (b4 < NB_MAX_4) {
                    u_b4[nu] = b4;
                    u_tmask[nu] = 0xFu;
                    nu++;
                }
            }
            const uint32_t tail_len = (pr + 1u) & 3u;
            const uint32_t b4_tail  = (pr + 1u) >> 2;
            if (tail_len > 0u && b4_tail < NB_MAX_4) {
                u_b4[nu] = b4_tail;
                u_tmask[nu] = (1u << tail_len) - 1u;
                nu++;
            }
        } else {
            uint32_t* ht32 = reinterpret_cast<uint32_t*>(ht_idx);
#pragma GCC unroll 8
            for (uint32_t i = 0; i < (HT_SIZE >> 1); ++i) ht32[i] = 0xFFFFFFFFu;

            auto insert_blk = [&](uint32_t b4, uint32_t mask) {
                uint32_t h = ((b4 * 2654435761u) >> HT_SHIFT) & HT_MASK;
                while (true) {
                    const uint16_t idx = ht_idx[h];
                    if (idx == 0xFFFFu) {
                        ht_idx[h] = static_cast<uint16_t>(nu);
                        u_b4[nu] = b4;
                        u_tmask[nu] = mask;
                        nu++;
                        return;
                    }
                    if (u_b4[idx] == b4) {
                        u_tmask[idx] |= mask;
                        return;
                    }
                    h = (h + 1u) & HT_MASK;
                }
            };

            for (uint32_t r = 0; r < R_PER_STR; ++r) {
                const uint32_t pr = pos_b[r];
                const uint32_t rsh = r * 4u;
                if (pr < 2048u) {
                    const uint32_t lim = pr >> 2;
                    for (uint32_t b4 = 0; b4 < lim; ++b4) insert_blk(b4, 0xFu << rsh);
                    const uint32_t sub_m = (1u << ((pr & 3u) + 1u)) - 1u;
                    insert_blk(lim, sub_m << rsh);
                } else {
                    const uint32_t* row_bi = blk_buf + r * TOPB;
                    const uint32_t full_m  = 0xFu << rsh;
                    if (r == 0u) {
                        for (uint32_t i = 0; i < TOPB; ++i) {
                            const uint32_t b4 = row_bi[i];
                            if (b4 < NB_MAX_4) {
                                uint32_t h = ((b4 * 2654435761u) >> HT_SHIFT) & HT_MASK;
                                while (ht_idx[h] != 0xFFFFu) h = (h + 1u) & HT_MASK;
                                ht_idx[h] = static_cast<uint16_t>(nu);
                                u_b4[nu] = b4;
                                u_tmask[nu] = 0xFu;
                                nu++;
                            }
                        }
                    } else {
                        for (uint32_t i = 0; i < TOPB; ++i) {
                            const uint32_t b4 = row_bi[i];
                            if (b4 < NB_MAX_4) insert_blk(b4, full_m);
                        }
                    }
                    const uint32_t tail_len = (pr + 1u) & 3u;
                    const uint32_t b4_tail  = (pr + 1u) >> 2;
                    if (tail_len > 0u && b4_tail < NB_MAX_4) {
                        const uint32_t sub_m = (1u << tail_len) - 1u;
                        insert_blk(b4_tail, sub_m << rsh);
                    }
                }
            }
        }

        // Complete overlapped pt_all read right before translating this core's slice
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t* pt_b = reinterpret_cast<const uint32_t*>(p_pt);

        const uint32_t n_ch     = (nu + BLKS_CH - 1u) / BLKS_CH;
        const uint32_t n_act_p  = (n_ch < P_CORES) ? n_ch : P_CORES;
        const uint32_t ch_per   = n_ch / P_CORES;
        const uint32_t ch_rem   = n_ch % P_CORES;
        const uint32_t ch_start = p_id * ch_per + ((p_id < ch_rem) ? p_id : ch_rem);
        const uint32_t ch_cnt   = ch_per + ((p_id < ch_rem) ? 1u : 0u);

        const uint32_t b_lo = ch_start * BLKS_CH;
        const uint32_t b_hi_raw = (ch_start + ch_cnt) * BLKS_CH;
        const uint32_t b_hi = (b_hi_raw < nu) ? b_hi_raw : nu;
        for (uint32_t i = b_lo; i < b_hi; ++i) {
            const uint32_t b4 = u_b4[i];
            phys_b4[i] = (pt_b[b4 >> 8] << 8) | (b4 & 255u);
        }
#endif

#ifdef SDPA_V2_OPT2
        uint32_t unm_bits[12];
        for (uint32_t i = 0u; i < 12u; ++i) unm_bits[i] = 0u;
        constexpr uint32_t QT_MASK = (R_PER_QT == 4u) ? 0xFFFFu : ((1u << (R_PER_QT * 4u)) - 1u);
        for (uint32_t ch = 0u; ch < ch_cnt; ++ch) {
            const uint32_t ch_b0 = (ch_start + ch) * BLKS_CH;
            if (ch_b0 + BLKS_CH <= nu) {
                uint32_t all_m = 0xFFFFFFFFu;
                for (uint32_t b = 0u; b < BLKS_CH; ++b) all_m &= u_tmask[ch_b0 + b];
                for (uint32_t qt = 0u; qt < SQ_T; ++qt) {
                    if (((all_m >> (qt * 16u)) & QT_MASK) == QT_MASK) {
                        const uint32_t bidx = ch * SQ_T + qt;
                        if (bidx < 384u) unm_bits[bidx >> 5] |= (1u << (bidx & 31u));
                    }
                }
            }
        }
#endif

        volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(u_base + OFF_HDR);
        hdr[0] = ch_cnt;
        hdr[1] = n_act_p;
        hdr[2] = nu;
        hdr[3] = ch_start;
#ifdef SDPA_V2_OPT2
        for (uint32_t i = 0u; i < 12u; ++i) hdr[4u + i] = unm_bits[i];
#endif
        asm volatile("fence" ::: "memory");
        cublk.push_back(1);

        cctl.reserve_back(1);
        volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr());
        ctl[0] = ch_cnt;
        ctl[1] = n_act_p;
#ifdef SDPA_V2_OPT2
        for (uint32_t i = 0u; i < 12u; ++i) ctl[2u + i] = unm_bits[i];
#endif
        asm volatile("fence" ::: "memory");
        cctl.push_back(1);

        if (ch_cnt == 0u) return;

        // 16-block (2-tile) cross-chunk double-buffered K DRAM prefetch
        const uint32_t p_tmp0 = get_write_ptr(cb_tmp_k);
#if defined(SDPA_V2_FAST) && !defined(SDPA_V2_DM_OPT)
        const uint32_t zero64_k = u_base + OFF_ZERO64;
        const uint64_t loc_base_k = get_noc_addr(my_x[noc_index], my_y[noc_index], 0u);
#ifdef SDPA_V2_POSTED_SORT
        const uint64_t loc_fence_k = get_noc_addr(my_x[noc_index], my_y[noc_index], zero64_k);
        noc_async_write_one_packet_set_state<true>(loc_base_k, 64u);
#else
        noc_async_write_one_packet_set_state<false>(loc_base_k, 64u);
#endif
#endif
        if constexpr (K_CHUNK_T >= 2u && (K_CHUNK_T & 1u) == 0u) {
            const uint32_t p_tmp1      = p_tmp0 + 16u * TB8;
            const uint32_t total_pairs = (ch_cnt * K_CHUNK_T) >> 1;
            const uint32_t b_base0     = ch_start * BLKS_CH;
            uint32_t cur_nv = (b_base0 < nu) ? ((nu - b_base0 < 16u) ? (nu - b_base0) : 16u) : 0u;
            for (uint32_t s = 0; s < cur_nv; ++s) {
                noc_async_read(ksT.get_noc_addr(phys_b4[b_base0 + s]), p_tmp0 + s * TB8, TB8);
            }
            for (uint32_t ch = 0; ch < ch_cnt; ++ch) {
                ck.reserve_back(K_CHUNK_T * 8u);
                const uint32_t k_dst = ck.get_write_ptr();
                for (uint32_t kp = 0; kp < (K_CHUNK_T >> 1); ++kp) {
                    const uint32_t pair_abs = ch * (K_CHUNK_T >> 1) + kp;
                    const uint32_t cur_tmp  = (pair_abs & 1u) ? p_tmp1 : p_tmp0;
                    const uint32_t nxt_tmp  = (pair_abs & 1u) ? p_tmp0 : p_tmp1;
                    noc_async_read_barrier();
#if defined(SDPA_V2_FAST) || defined(SDPA_V2_DM_OPT)
                    invalidate_l1_cache();
#else
                    if ((pair_abs & 1u) == 0u) invalidate_l1_cache();
#endif

                    uint32_t nxt_nv = 0u;
                    const uint32_t p_nxt = pair_abs + 1u;
                    if (p_nxt < total_pairs) {
                        const uint32_t nxt_idx0 = b_base0 + (p_nxt << 4);
                        nxt_nv = (nxt_idx0 < nu) ? ((nu - nxt_idx0 < 16u) ? (nu - nxt_idx0) : 16u) : 0u;
                        for (uint32_t s = 0; s < nxt_nv; ++s) {
                            noc_async_read(ksT.get_noc_addr(phys_b4[nxt_idx0 + s]), nxt_tmp + s * TB8, TB8);
                        }
                    }

                    const uint32_t kt0_out = k_dst + (kp * 2u) * 8u * TB8;
                    const uint32_t nv0 = (cur_nv < 8u) ? cur_nv : 8u;
#if defined(SDPA_V2_DM_OPT)
                    for (uint32_t s = 0; s < nv0; ++s) unpack_blk4_slot_opt(kt0_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot_opt(kt0_out, s);

                    const uint32_t kt1_out = kt0_out + 8u * TB8;
                    const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                    for (uint32_t s = 0; s < nv1; ++s) unpack_blk4_slot_opt(kt1_out, cur_tmp + (8u + s) * TB8, s);
                    for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot_opt(kt1_out, s);
#elif defined(SDPA_V2_FAST)
                    for (uint32_t s = 0; s < nv0; ++s) unpack_blk4_slot_dma(kt0_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot_dma(kt0_out, zero64_k, s);

                    const uint32_t kt1_out = kt0_out + 8u * TB8;
                    const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                    for (uint32_t s = 0; s < nv1; ++s) unpack_blk4_slot_dma(kt1_out, cur_tmp + (8u + s) * TB8, s);
                    for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot_dma(kt1_out, zero64_k, s);
#ifdef SDPA_V2_POSTED_SORT
                    noc_async_posted_writes_flushed();
#else
                    noc_async_write_barrier();
#endif
#else
                    for (uint32_t s = 0; s < nv0; ++s) unpack_blk4_slot(kt0_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot(kt0_out, s);

                    const uint32_t kt1_out = kt0_out + 8u * TB8;
                    const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                    for (uint32_t s = 0; s < nv1; ++s) unpack_blk4_slot(kt1_out, cur_tmp + (8u + s) * TB8, s);
                    for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot(kt1_out, s);
#endif

                    cur_nv = nxt_nv;
                }
#if defined(SDPA_V2_FAST) && defined(SDPA_V2_POSTED_SORT) && !defined(SDPA_V2_DM_OPT)
                // 1 single non-posted local fence write per 512 posted writes -> guarantees L1 landing!
                noc_async_write(zero64_k, loc_fence_k, 64u);
                noc_async_write_barrier();
                if (ch + 1u < ch_cnt) noc_async_write_one_packet_set_state<true>(loc_base_k, 64u);
#endif
                asm volatile("fence" ::: "memory");
                ck.push_back(K_CHUNK_T * 8u);
            }
        } else {
            const uint32_t p_tmp1   = p_tmp0 + 8u * TB8;
            const uint32_t total_kt = ch_cnt * K_CHUNK_T;
            const uint32_t b_base0  = ch_start * BLKS_CH;
            uint32_t cur_nv = (b_base0 < nu) ? ((nu - b_base0 < 8u) ? (nu - b_base0) : 8u) : 0u;
            for (uint32_t s = 0; s < cur_nv; ++s) {
                noc_async_read(ksT.get_noc_addr(phys_b4[b_base0 + s]), p_tmp0 + s * TB8, TB8);
            }
            for (uint32_t ch = 0; ch < ch_cnt; ++ch) {
                ck.reserve_back(K_CHUNK_T * 8u);
                const uint32_t k_dst = ck.get_write_ptr();
                for (uint32_t kt = 0; kt < K_CHUNK_T; ++kt) {
                    const uint32_t t_abs   = ch * K_CHUNK_T + kt;
                    const uint32_t cur_tmp = (t_abs & 1u) ? p_tmp1 : p_tmp0;
                    const uint32_t nxt_tmp = (t_abs & 1u) ? p_tmp0 : p_tmp1;
                    noc_async_read_barrier();
#if defined(SDPA_V2_FAST) || defined(SDPA_V2_DM_OPT)
                    invalidate_l1_cache();
#else
                    if ((t_abs & 1u) == 0u) invalidate_l1_cache();
#endif

                    uint32_t nxt_nv = 0u;
                    const uint32_t t_nxt = t_abs + 1u;
                    if (t_nxt < total_kt) {
                        const uint32_t nxt_idx0 = b_base0 + t_nxt * 8u;
                        nxt_nv = (nxt_idx0 < nu) ? ((nu - nxt_idx0 < 8u) ? (nu - nxt_idx0) : 8u) : 0u;
                        for (uint32_t s = 0; s < nxt_nv; ++s) {
                            noc_async_read(ksT.get_noc_addr(phys_b4[nxt_idx0 + s]), nxt_tmp + s * TB8, TB8);
                        }
                    }

                    const uint32_t kt_out = k_dst + kt * 8u * TB8;
#if defined(SDPA_V2_DM_OPT)
                    for (uint32_t s = 0; s < cur_nv; ++s) unpack_blk4_slot_opt(kt_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = cur_nv; s < 8u; ++s) zero_blk4_slot_opt(kt_out, s);
#elif defined(SDPA_V2_FAST)
                    for (uint32_t s = 0; s < cur_nv; ++s) unpack_blk4_slot_dma(kt_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = cur_nv; s < 8u; ++s) zero_blk4_slot_dma(kt_out, zero64_k, s);
#ifdef SDPA_V2_POSTED_SORT
                    noc_async_posted_writes_flushed();
#else
                    noc_async_write_barrier();
#endif
#else
                    for (uint32_t s = 0; s < cur_nv; ++s) unpack_blk4_slot(kt_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = cur_nv; s < 8u; ++s) zero_blk4_slot(kt_out, s);
#endif
                    cur_nv = nxt_nv;
                }
#if defined(SDPA_V2_FAST) && defined(SDPA_V2_POSTED_SORT) && !defined(SDPA_V2_DM_OPT)
                noc_async_write(zero64_k, loc_fence_k, 64u);
                noc_async_write_barrier();
                if (ch + 1u < ch_cnt) noc_async_write_one_packet_set_state<true>(loc_base_k, 64u);
#endif
                asm volatile("fence" ::: "memory");
                ck.push_back(K_CHUNK_T * 8u);
            }
        }
    } else {
        // DM1 (BRISC, NOC_1): read compact q_tiled -> stream V & mask -> read G from qkv (p_id==0) -> tree-reduce -> write o_mt!
        CircularBuffer cq(cb_q), czero(cb_zero), cublk(cb_ublk), cv(cb_v), cmask(cb_mask), crx(cb_rx), ctx(cb_tx);
        const auto qT   = TensorAccessor(q_a,   q_addr,   TB16);
        const auto vsT  = TensorAccessor(vs_a,  vs_addr,  TB8);
        const auto qkvT = TensorAccessor(qkv_a, qkv_addr, TB16);
        const auto oT   = TensorAccessor(o_a,   o_addr,   TB16);
        const uint32_t p_tmp = get_write_ptr(cb_tmp_v);

        const uint32_t r0_glob   = b_id * R_PER_STR;
        const uint32_t mt        = r0_glob >> 5;
        const uint32_t lr_mt     = r0_glob & 31u;
        const uint32_t face_off0 = rowoff_bf16(lr_mt, 0u);
        const uint32_t face_off1 = face_off0 + 512u;
        constexpr uint32_t strip_b = R_PER_STR * 32u;

        // Prepare cb_zero and cb_q WHILE DM0 is deduping U_blk!
        czero.reserve_back(1);
        uint32_t* z32 = reinterpret_cast<uint32_t*>(czero.get_write_ptr());
        for (uint32_t i = 0; i < TB16 / 4u; ++i) z32[i] = 0u;

        cq.reserve_back(SQ_T * 8u);
        const uint32_t q_l1 = cq.get_write_ptr();
        uint32_t* q32 = reinterpret_cast<uint32_t*>(q_l1);
        for (uint32_t i = 0; i < (SQ_T * 8u * TB16) / 4u; ++i) q32[i] = 0u;

        // Read stream b's R rows from compact q_tiled [1, NH, M_PAD, 256] in ONE barrier!
        for (uint32_t h = 0; h < NH; ++h) {
            const uint32_t pg_base = (h * MT_TILES + mt) * 8u;
            for (uint32_t d = 0; d < 8u; ++d) {
                const uint32_t d0 = p_tmp + ((h * 8u + d) * 2u + 0u) * strip_b;
                const uint32_t d1 = p_tmp + ((h * 8u + d) * 2u + 1u) * strip_b;
                noc_async_read(qT.get_noc_addr(pg_base + d, face_off0), d0, strip_b);
                noc_async_read(qT.get_noc_addr(pg_base + d, face_off1), d1, strip_b);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        unpack_tiled_strips_to_q<R_PER_STR, NH>(q_l1, p_tmp, strip_b);

        // Pre-zero all 2 * SQ_T * K_CHUNK_T mask tiles ONCE
        const uint32_t mask_base = get_write_ptr(cb_mask);
        constexpr uint32_t N_MASK_SLOTS = 2u * SQ_T * K_CHUNK_T;
        uint8_t row_state[64];
        for (uint32_t i = 0; i < N_MASK_SLOTS * 4u; ++i) row_state[i] = 0u;
        {
            uint32_t* m32 = reinterpret_cast<uint32_t*>(mask_base);
            constexpr uint32_t MASK_WORDS = (N_MASK_SLOTS * TB16) / 4u;
#pragma GCC unroll 8
            for (uint32_t i = 0; i < MASK_WORDS; ++i) m32[i] = 0u;
        }

        // Wait for DM0's dedup table
        cublk.wait_front(1);
        invalidate_l1_cache();
        const uint32_t u_base   = cublk.get_read_ptr();
        const uint32_t* hdr     = reinterpret_cast<const uint32_t*>(u_base + OFF_HDR);
        const uint32_t ch_cnt   = hdr[0];
        const uint32_t n_act_p  = hdr[1];
        const uint32_t nu       = hdr[2];
        const uint32_t ch_start = hdr[3];

        if (ch_cnt == 0u) {
            cublk.pop_front(1);
            return;
        }

        asm volatile("fence" ::: "memory");
        czero.push_back(1);
        cq.push_back(SQ_T * 8u);

        const uint32_t* phys_b4 = reinterpret_cast<const uint32_t*>(u_base + OFF_PHYS);
        const uint32_t* u_tmask = reinterpret_cast<const uint32_t*>(u_base + OFF_TMASK);
#ifdef SDPA_V2_OPT2
        uint32_t unm_bits[12];
        for (uint32_t i = 0u; i < 12u; ++i) unm_bits[i] = hdr[4u + i];
        auto emit_chunk_masks = [&](uint32_t ch, uint32_t ch_b0) {
            for (uint32_t qt = 0; qt < SQ_T; ++qt) {
                const uint32_t bidx = ch * SQ_T + qt;
                const bool unm = (bidx < 384u) && (((unm_bits[bidx >> 5] >> (bidx & 31u)) & 1u) != 0u);
                if (!unm) {
                    cmask.reserve_back(K_CHUNK_T);
                    const uint32_t m_dst = cmask.get_write_ptr();
                    for (uint32_t kt = 0; kt < K_CHUNK_T; ++kt) {
                        const uint32_t idx0 = ch_b0 + kt * 8u;
                        const uint32_t nv   = (idx0 < nu) ? ((nu - idx0 < 8u) ? (nu - idx0) : 8u) : 0u;
                        build_mask_tile_r2fast<R_PER_QT, NH>(
                            m_dst + kt * TB16, mask_base, row_state, u_tmask + idx0, qt, nv
                        );
                    }
                    asm volatile("fence" ::: "memory");
                    cmask.push_back(K_CHUNK_T);
                }
            }
        };
#else
        auto emit_chunk_masks = [&](uint32_t /*ch*/, uint32_t ch_b0) {
            cmask.reserve_back(SQ_T * K_CHUNK_T);
            const uint32_t m_dst = cmask.get_write_ptr();
            for (uint32_t kt = 0; kt < K_CHUNK_T; ++kt) {
                const uint32_t idx0 = ch_b0 + kt * 8u;
                const uint32_t nv   = (idx0 < nu) ? ((nu - idx0 < 8u) ? (nu - idx0) : 8u) : 0u;
                for (uint32_t qt = 0; qt < SQ_T; ++qt) {
                    build_mask_tile_r2fast<R_PER_QT, NH>(
                        m_dst + (qt * K_CHUNK_T + kt) * TB16, mask_base, row_state, u_tmask + idx0, qt, nv
                    );
                }
            }
            asm volatile("fence" ::: "memory");
            cmask.push_back(SQ_T * K_CHUNK_T);
        };
#endif

        // Stream V chunks + early mask push (overlapped with Compute Q@K^T + softmax!)
#if defined(SDPA_V2_FAST) && !defined(SDPA_V2_DM_OPT)
        const uint32_t zero64_v = u_base + OFF_ZERO64;
        const uint64_t loc_base_v = get_noc_addr(my_x[noc_index], my_y[noc_index], 0u);
#ifdef SDPA_V2_POSTED_SORT
        const uint64_t loc_fence_v = get_noc_addr(my_x[noc_index], my_y[noc_index], zero64_v);
        noc_async_write_one_packet_set_state<true>(loc_base_v, 64u);
#else
        noc_async_write_one_packet_set_state<false>(loc_base_v, 64u);
#endif
#endif
        if constexpr (K_CHUNK_T >= 2u && (K_CHUNK_T & 1u) == 0u) {
            const uint32_t p_tmp0      = p_tmp;
            const uint32_t p_tmp1      = p_tmp + 16u * TB8;
            const uint32_t total_pairs = (ch_cnt * K_CHUNK_T) >> 1;
            const uint32_t b_base0     = ch_start * BLKS_CH;
            uint32_t cur_nv = (b_base0 < nu) ? ((nu - b_base0 < 16u) ? (nu - b_base0) : 16u) : 0u;
            for (uint32_t s = 0; s < cur_nv; ++s) {
                noc_async_read(vsT.get_noc_addr(phys_b4[b_base0 + s]), p_tmp0 + s * TB8, TB8);
            }

            for (uint32_t ch = 0; ch < ch_cnt; ++ch) {
                const uint32_t ch_b0 = (ch_start + ch) * BLKS_CH;
#if defined(SDPA_V2_DM_OPT) || defined(SDPA_V2_POSTED_SORT)
                if (ch == 0u) {
                    emit_chunk_masks(ch, ch_b0); // overlaps with pair_abs=0 V DRAM reads!
                }
                uint32_t v_dst = 0u;
#else
                emit_chunk_masks(ch, ch_b0);
                cv.reserve_back(K_CHUNK_T * 8u);
                const uint32_t v_dst = cv.get_write_ptr();
#endif
                for (uint32_t kp = 0; kp < (K_CHUNK_T >> 1); ++kp) {
                    const uint32_t pair_abs = ch * (K_CHUNK_T >> 1) + kp;
                    const uint32_t cur_tmp  = (pair_abs & 1u) ? p_tmp1 : p_tmp0;
                    const uint32_t nxt_tmp  = (pair_abs & 1u) ? p_tmp0 : p_tmp1;
                    noc_async_read_barrier();
#if defined(SDPA_V2_FAST) || defined(SDPA_V2_DM_OPT)
                    invalidate_l1_cache();
#else
                    if ((pair_abs & 1u) == 0u) invalidate_l1_cache();
#endif

                    uint32_t nxt_nv = 0u;
                    const uint32_t p_nxt = pair_abs + 1u;
                    if (p_nxt < total_pairs) {
                        const uint32_t nxt_idx0 = b_base0 + (p_nxt << 4);
                        nxt_nv = (nxt_idx0 < nu) ? ((nu - nxt_idx0 < 16u) ? (nu - nxt_idx0) : 16u) : 0u;
                        for (uint32_t s = 0; s < nxt_nv; ++s) {
                            noc_async_read(vsT.get_noc_addr(phys_b4[nxt_idx0 + s]), nxt_tmp + s * TB8, TB8);
                        }
                    }

#if defined(SDPA_V2_DM_OPT) || defined(SDPA_V2_POSTED_SORT)
                    if (ch > 0u && kp == 0u) {
                        // Issue mask build AFTER launching next 16 V DRAM reads -> full DRAM overlap!
                        emit_chunk_masks(ch, ch_b0);
                    }
                    if (kp == 0u) {
                        cv.reserve_back(K_CHUNK_T * 8u);
                        v_dst = cv.get_write_ptr();
                    }
#endif

                    const uint32_t kt0_out = v_dst + (kp * 2u) * 8u * TB8;
                    const uint32_t nv0 = (cur_nv < 8u) ? cur_nv : 8u;
#if defined(SDPA_V2_DM_OPT)
                    for (uint32_t s = 0; s < nv0; ++s) unpack_blk4_slot_opt(kt0_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot_opt(kt0_out, s);

                    const uint32_t kt1_out = kt0_out + 8u * TB8;
                    const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                    for (uint32_t s = 0; s < nv1; ++s) unpack_blk4_slot_opt(kt1_out, cur_tmp + (8u + s) * TB8, s);
                    for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot_opt(kt1_out, s);
#elif defined(SDPA_V2_FAST)
                    for (uint32_t s = 0; s < nv0; ++s) unpack_blk4_slot_dma(kt0_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot_dma(kt0_out, zero64_v, s);

                    const uint32_t kt1_out = kt0_out + 8u * TB8;
                    const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                    for (uint32_t s = 0; s < nv1; ++s) unpack_blk4_slot_dma(kt1_out, cur_tmp + (8u + s) * TB8, s);
                    for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot_dma(kt1_out, zero64_v, s);
#ifdef SDPA_V2_POSTED_SORT
                    noc_async_posted_writes_flushed();
#else
                    noc_async_write_barrier();
#endif
#else
                    for (uint32_t s = 0; s < nv0; ++s) unpack_blk4_slot(kt0_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot(kt0_out, s);

                    const uint32_t kt1_out = kt0_out + 8u * TB8;
                    const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                    for (uint32_t s = 0; s < nv1; ++s) unpack_blk4_slot(kt1_out, cur_tmp + (8u + s) * TB8, s);
                    for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot(kt1_out, s);
#endif

                    cur_nv = nxt_nv;
                }
#if defined(SDPA_V2_FAST) && defined(SDPA_V2_POSTED_SORT) && !defined(SDPA_V2_DM_OPT)
                noc_async_write(zero64_v, loc_fence_v, 64u);
                noc_async_write_barrier();
                if (ch + 1u < ch_cnt) noc_async_write_one_packet_set_state<true>(loc_base_v, 64u);
#endif
                asm volatile("fence" ::: "memory");
                cv.push_back(K_CHUNK_T * 8u);
            }
        } else {
            const uint32_t p_tmp0   = p_tmp;
            const uint32_t p_tmp1   = p_tmp + 8u * TB8;
            const uint32_t total_kt = ch_cnt * K_CHUNK_T;
            const uint32_t b_base0  = ch_start * BLKS_CH;
            uint32_t cur_nv = (b_base0 < nu) ? ((nu - b_base0 < 8u) ? (nu - b_base0) : 8u) : 0u;
            for (uint32_t s = 0; s < cur_nv; ++s) {
                noc_async_read(vsT.get_noc_addr(phys_b4[b_base0 + s]), p_tmp0 + s * TB8, TB8);
            }

            for (uint32_t ch = 0; ch < ch_cnt; ++ch) {
                const uint32_t ch_b0 = (ch_start + ch) * BLKS_CH;
#if defined(SDPA_V2_DM_OPT) || defined(SDPA_V2_POSTED_SORT)
                if (ch == 0u) {
                    emit_chunk_masks(ch, ch_b0);
                }
                uint32_t v_dst = 0u;
#else
                emit_chunk_masks(ch, ch_b0);
                cv.reserve_back(K_CHUNK_T * 8u);
                const uint32_t v_dst = cv.get_write_ptr();
#endif
                for (uint32_t kt = 0; kt < K_CHUNK_T; ++kt) {
                    const uint32_t t_abs   = ch * K_CHUNK_T + kt;
                    const uint32_t cur_tmp = (t_abs & 1u) ? p_tmp1 : p_tmp0;
                    const uint32_t nxt_tmp = (t_abs & 1u) ? p_tmp0 : p_tmp1;
                    noc_async_read_barrier();
#if defined(SDPA_V2_FAST) || defined(SDPA_V2_DM_OPT)
                    invalidate_l1_cache();
#else
                    if ((t_abs & 1u) == 0u) invalidate_l1_cache();
#endif

                    uint32_t nxt_nv = 0u;
                    const uint32_t t_nxt = t_abs + 1u;
                    if (t_nxt < total_kt) {
                        const uint32_t nxt_idx0 = b_base0 + t_nxt * 8u;
                        nxt_nv = (nxt_idx0 < nu) ? ((nu - nxt_idx0 < 8u) ? (nu - nxt_idx0) : 8u) : 0u;
                        for (uint32_t s = 0; s < nxt_nv; ++s) {
                            noc_async_read(vsT.get_noc_addr(phys_b4[nxt_idx0 + s]), nxt_tmp + s * TB8, TB8);
                        }
                    }

#if defined(SDPA_V2_DM_OPT) || defined(SDPA_V2_POSTED_SORT)
                    if (ch > 0u && kt == 0u) {
                        emit_chunk_masks(ch, ch_b0);
                    }
                    if (kt == 0u) {
                        cv.reserve_back(K_CHUNK_T * 8u);
                        v_dst = cv.get_write_ptr();
                    }
#endif

                    const uint32_t kt_out = v_dst + kt * 8u * TB8;
#if defined(SDPA_V2_DM_OPT)
                    for (uint32_t s = 0; s < cur_nv; ++s) unpack_blk4_slot_opt(kt_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = cur_nv; s < 8u; ++s) zero_blk4_slot_opt(kt_out, s);
#elif defined(SDPA_V2_FAST)
                    for (uint32_t s = 0; s < cur_nv; ++s) unpack_blk4_slot_dma(kt_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = cur_nv; s < 8u; ++s) zero_blk4_slot_dma(kt_out, zero64_v, s);
#ifdef SDPA_V2_POSTED_SORT
                    noc_async_posted_writes_flushed();
#else
                    noc_async_write_barrier();
#endif
#else
                    for (uint32_t s = 0; s < cur_nv; ++s) unpack_blk4_slot(kt_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = cur_nv; s < 8u; ++s) zero_blk4_slot(kt_out, s);
#endif
                    cur_nv = nxt_nv;
                }
#if defined(SDPA_V2_FAST) && defined(SDPA_V2_POSTED_SORT) && !defined(SDPA_V2_DM_OPT)
                noc_async_write(zero64_v, loc_fence_v, 64u);
                noc_async_write_barrier();
                if (ch + 1u < ch_cnt) noc_async_write_one_packet_set_state<true>(loc_base_v, 64u);
#endif
                asm volatile("fence" ::: "memory");
                cv.push_back(K_CHUNK_T * 8u);
            }
        }
        cublk.pop_front(1);

        // Root (p_id == 0): prefetch gate G straight from qkv into freed cb_q BEFORE tree reduction!
        // Compute already popped cb_q before K/V loop -> 0 extra CBs and overlapped with children!
        if (p_id == 0u) {
            cq.reserve_back(SQ_T * 8u);
            const uint32_t g_l1 = cq.get_write_ptr();
            const uint32_t qkv_g0 = mt * SRC_XT + BASE_G;
            for (uint32_t h = 0; h < NH; ++h) {
                for (uint32_t d = 0; d < 8u; ++d) {
                    const uint32_t pg = qkv_g0 + h * 8u + d;
                    const uint32_t d0 = p_tmp + ((h * 8u + d) * 2u + 0u) * strip_b;
                    const uint32_t d1 = p_tmp + ((h * 8u + d) * 2u + 1u) * strip_b;
                    noc_async_read(qkvT.get_noc_addr(pg, face_off0), d0, strip_b);
                    noc_async_read(qkvT.get_noc_addr(pg, face_off1), d1, strip_b);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            unpack_tiled_strips_to_q<R_PER_STR, NH>(g_l1, p_tmp, strip_b);
            asm volatile("fence" ::: "memory");
            cq.push_back(SQ_T * 8u);
        }

        // Race-free 2-semaphore binary tree reduction across active cores 0 .. n_act_p-1
        const uint32_t rx_base = get_write_ptr(cb_rx);
        volatile tt_l1_ptr uint32_t* sem_rdy  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_RDY));
        volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_DONE));

        for (uint32_t rnd = 0u; (1u << rnd) < n_act_p; ++rnd) {
            const uint32_t stride = 1u << rnd;
            if ((p_id & (2u * stride - 1u)) == 0u) {
                const uint32_t child = p_id + stride;
                if (child < n_act_p) {
                    const uint32_t cx = get_arg_val<uint32_t>(4u + 2u * rnd);
                    const uint32_t cy = get_arg_val<uint32_t>(5u + 2u * rnd);
                    crx.reserve_back(SQ_T * 10u);
                    noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(SEM_RDY)), 1);
                    noc_semaphore_wait(sem_done, 1);
                    noc_semaphore_set(sem_done, 0);
                    crx.push_back(SQ_T * 10u);
                }
            } else if ((p_id & (stride - 1u)) == 0u) {
                ctx.wait_front(SQ_T * 10u);
                noc_semaphore_wait(sem_rdy, 1);
                noc_semaphore_set(sem_rdy, 0);
                noc_async_write(ctx.get_read_ptr(), get_noc_addr(parent_x, parent_y, rx_base), SQ_T * 10u * TB16);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(parent_x, parent_y, get_semaphore(SEM_DONE)), 1);
                noc_async_atomic_barrier();
                ctx.pop_front(SQ_T * 10u);
                return;
            }
        }

        // Root core (p_id == 0): write fused O_final = (O * inv_l) * sigmoid(G) directly to o_mt [1, 1, M, NH * 256]!
        ctx.wait_front(SQ_T * 8u);
        invalidate_l1_cache();
        const uint32_t o_l1 = ctx.get_read_ptr();

        for (uint32_t h = 0; h < NH; ++h) {
            for (uint32_t d = 0; d < 8u; ++d) {
                const uint32_t d0 = p_tmp + ((h * 8u + d) * 2u + 0u) * strip_b;
                const uint32_t d1 = p_tmp + ((h * 8u + d) * 2u + 1u) * strip_b;
                for (uint32_t r = 0; r < R_PER_STR; ++r) {
                    const uint32_t qt    = r >> 2;
                    const uint32_t lr    = r & 3u;
                    const uint32_t qrow  = lr * NH + h;
                    const uint32_t src_t = o_l1 + (qt * 8u + d) * TB16;
                    copy32_l1(d0 + r * 32u, src_t + rowoff_bf16(qrow, 0u));
                    copy32_l1(d1 + r * 32u, src_t + rowoff_bf16(qrow, 1u));
                }
            }
        }
        asm volatile("fence" ::: "memory");
        const uint32_t o_row_base = mt * (NH * 8u);
        for (uint32_t h = 0; h < NH; ++h) {
            for (uint32_t d = 0; d < 8u; ++d) {
                const uint32_t pg = o_row_base + h * 8u + d;
                const uint32_t d0 = p_tmp + ((h * 8u + d) * 2u + 0u) * strip_b;
                const uint32_t d1 = p_tmp + ((h * 8u + d) * 2u + 1u) * strip_b;
                noc_async_write(d0, oT.get_noc_addr(pg, face_off0), strip_b);
                noc_async_write(d1, oT.get_noc_addr(pg, face_off1), strip_b);
            }
        }
        noc_async_write_barrier();
        ctx.pop_front(SQ_T * 8u);
    }
}
