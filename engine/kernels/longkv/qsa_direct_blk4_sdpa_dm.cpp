// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_direct_blk4_sdpa_dm.cpp: 100% Exact Fused Direct-blk4 Stream-Deduped Sparse SDPA (DM0=NCRISC, DM1=BRISC)!
// Replaces gather_mt + paged_sdpa + slice/concat in ONE single 96-core (or 64-core) fused kernel:
//   - Deduplicates stream b's R rows' Top-512 blk4 block lists + exact causal tail into U_blk[0..Nu-1]
//     with an exact 32-bit (row, sub-token) bitmask u_tmask[i] (4 bits/row x up to 8 rows = 32 bits!).
//   - Partitions U_blk chunks across P cores/stream (P=3 for B=32, P=24 for B=4, P=64 for B=1).
//   - DM0 (NCRISC, NOC_0): dedups U_blk, streams blk4 K pages -> unpack_blk4_slot directly into cb_k (bf8).
//   - DM1 (BRISC, NOC_1): packs Q_b [SQ_T, 8] bf16 into cb_q, streams blk4 V pages -> unpack_blk4_slot into cb_v (bf8)
//     WHILE building exact [SQ_T, K_CHUNK_T] bf16 additive mask tiles (0.0 / -131072.0) in cb_mask,
//     executes race-free 2-semaphore binary tree reduction across P cores, and root writes final attn [1, M, NH, 256]!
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
    uint32_t* __restrict d = reinterpret_cast<uint32_t*>(dst_addr);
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

// 4-bit nibble -> 2 uint32 words of 4 bfloat16 mask values (bit=1 -> 0.0f, bit=0 -> NEG_BF16)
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

#ifdef DIRECT_SDPA_R2_FAST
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
#endif

#ifdef DIRECT_SDPA_OPT
template <uint32_t R_PER_QT, uint32_t NH>
static __attribute__((noinline)) void build_mask_tile_opt(
    uint32_t tile_addr,
    uint32_t mask_base,
    uint8_t* mask_dirty,
    const uint32_t* tmasks,
    uint32_t qt,
    uint32_t n_valid_blks
) {
    constexpr uint32_t QT_FULL = (R_PER_QT == 4u) ? 0xFFFFu : ((1u << (R_PER_QT * 4u)) - 1u);
    const uint32_t slot = (tile_addr - mask_base) >> 11;
    uint32_t all_m = 0u;
    if (__builtin_expect(n_valid_blks == 8u, 1)) {
        all_m = tmasks[0] & tmasks[1] & tmasks[2] & tmasks[3]
              & tmasks[4] & tmasks[5] & tmasks[6] & tmasks[7];
    }
    if (__builtin_expect(((all_m >> (qt * 16u)) & QT_FULL) == QT_FULL, 1)) {
        if (__builtin_expect(mask_dirty[slot] == 0u, 1)) {
            return; // Already clean 0.0f from startup or previous clean write!
        }
        // Zero ONLY active rows [0 .. R_PER_QT*NH - 1] (padding rows are permanently 0.0f!)
        for (uint32_t qrow = 0; qrow < R_PER_QT * NH; ++qrow) {
            uint32_t* __restrict d0 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 0u));
            uint32_t* __restrict d1 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 1u));
#pragma GCC unroll 8
            for (uint32_t w = 0; w < 8u; ++w) {
                d0[w] = 0u;
                d1[w] = 0u;
            }
        }
        mask_dirty[slot] = 0u;
        return;
    }

    mask_dirty[slot] = 1u;
    uint32_t f0_w[8], f1_w[8];
    const uint32_t r_base = qt * 4u;
    for (uint32_t lr = 0; lr < R_PER_QT; ++lr) {
        const uint32_t sh = (r_base + lr) * 4u;
        if (((all_m >> sh) & 0xFu) == 0xFu) {
            for (uint32_t h = 0; h < NH; ++h) {
                const uint32_t qrow = lr * NH + h;
                uint32_t* __restrict d0 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 0u));
                uint32_t* __restrict d1 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 1u));
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8u; ++w) {
                    d0[w] = 0u;
                    d1[w] = 0u;
                }
            }
            continue;
        }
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
            for (uint32_t w = 0; w < 8u; ++w) {
                d0[w] = f0_w[w];
                d1[w] = f1_w[w];
            }
        }
    }
}
#endif

template <uint32_t R_PER_QT, uint32_t NH>
FORCE_INLINE void build_mask_tile(uint32_t tile_addr, const uint32_t* tmasks, uint32_t qt, uint32_t n_valid_blks) {
    uint32_t f0_w[8], f1_w[8];
    const uint32_t r_base = qt * 4u;
    for (uint32_t lr = 0; lr < R_PER_QT; ++lr) {
        const uint32_t sh = (r_base + lr) * 4u;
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
            for (uint32_t w = 0; w < 8u; ++w) {
                d0[w] = f0_w[w];
                d1[w] = f1_w[w];
            }
        }
    }
    // Unused padding rows [R_PER_QT * NH .. 31]: set mask = 0.0f so softmax stays finite & NaN-free.
    for (uint32_t qrow = R_PER_QT * NH; qrow < 32u; ++qrow) {
        uint32_t* __restrict d0 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 0u));
        uint32_t* __restrict d1 = reinterpret_cast<uint32_t*>(tile_addr + rowoff_bf16(qrow, 1u));
#pragma GCC unroll 8
        for (uint32_t w = 0; w < 8u; ++w) {
            d0[w] = 0u;
            d1[w] = 0u;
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

    constexpr uint32_t SQ_T      = (R_PER_STR <= 4u) ? 1u : 2u;
    constexpr uint32_t R_PER_QT  = (R_PER_STR <= 4u) ? R_PER_STR : 4u;
    constexpr uint32_t BLKS_CH   = K_CHUNK_T * 8u;
    constexpr uint32_t MAX_U     = R_PER_STR * TOPB + 16u;
#ifdef DIRECT_SDPA_OPT
    constexpr uint32_t HT_SIZE   = (R_PER_STR <= 1u) ? 1024u : ((R_PER_STR <= 2u) ? 2048u : ((R_PER_STR <= 4u) ? 4096u : 8192u));
    constexpr uint32_t HT_MASK   = HT_SIZE - 1u;
    constexpr uint32_t HT_SHIFT  = (HT_SIZE == 1024u) ? 22u : ((HT_SIZE == 2048u) ? 21u : ((HT_SIZE == 4096u) ? 20u : 19u));
#else
    constexpr uint32_t HT_SIZE   = (R_PER_STR <= 1u) ? 1024u : ((R_PER_STR <= 2u) ? 4096u : ((R_PER_STR <= 4u) ? 8192u : 16384u));
    constexpr uint32_t HT_MASK   = HT_SIZE - 1u;
    constexpr uint32_t HT_SHIFT  = (HT_SIZE == 1024u) ? 22u : ((HT_SIZE == 4096u) ? 20u : ((HT_SIZE == 8192u) ? 19u : 18u));
#endif

    constexpr auto q_a    = TensorAccessorArgs<8>();
    constexpr auto ks_a   = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto vs_a   = TensorAccessorArgs<ks_a.next_compile_time_args_offset()>();
    constexpr auto bi_a   = TensorAccessorArgs<vs_a.next_compile_time_args_offset()>();
    constexpr auto pos_a  = TensorAccessorArgs<bi_a.next_compile_time_args_offset()>();
    constexpr auto pt_a   = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();
    constexpr auto attn_a = TensorAccessorArgs<pt_a.next_compile_time_args_offset()>();

    const uint32_t q_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t ks_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t vs_addr   = get_common_arg_val<uint32_t>(2);
    const uint32_t bi_addr   = get_common_arg_val<uint32_t>(3);
    const uint32_t pos_addr  = get_common_arg_val<uint32_t>(4);
    const uint32_t pt_addr   = get_common_arg_val<uint32_t>(5);
    const uint32_t attn_addr = get_common_arg_val<uint32_t>(6);

    // Per-core runtime args: [b_id, p_id, parent_x, parent_y, child_x_0, child_y_0, ..., child_x_5, child_y_5]
    const uint32_t b_id     = get_arg_val<uint32_t>(0);
    const uint32_t p_id     = get_arg_val<uint32_t>(1);
    const uint32_t parent_x = get_arg_val<uint32_t>(2);
    const uint32_t parent_y = get_arg_val<uint32_t>(3);

    // Offsets inside cb_ublk (64-B aligned)
    constexpr uint32_t OFF_HDR   = 0u;
    constexpr uint32_t OFF_PHYS  = 64u;
    constexpr uint32_t OFF_TMASK = OFF_PHYS + align64(MAX_U * 4u);
    constexpr uint32_t OFF_POS   = OFF_TMASK + align64(MAX_U * 4u);
    constexpr uint32_t OFF_PT    = OFF_POS + align64(POS_BYTES);
    constexpr uint32_t OFF_BI    = OFF_PT + align64(PT_BYTES);
    constexpr uint32_t OFF_UB4   = OFF_BI + align64(R_PER_STR * BI_PAGE);
    constexpr uint32_t OFF_HT    = OFF_UB4 + align64(MAX_U * 4u);

    if constexpr (ROLE == 0u) {
        // DM0 (NCRISC, NOC_0): dedup stream b's blk4 blocks -> push cb_ublk & cb_ctl -> stream K chunks into cb_k!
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

        noc_async_read(posT.get_noc_addr(0), p_pos, POS_BYTES);
        noc_async_read(ptT.get_noc_addr(b_id), p_pt, PT_BYTES);
        for (uint32_t r = 0; r < R_PER_STR; ++r) {
            noc_async_read(biT.get_noc_addr(b_id * R_PER_STR + r), p_bi + r * BI_PAGE, BI_PAGE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t* pos_b   = reinterpret_cast<const uint32_t*>(p_pos) + b_id * R_PER_STR;
        const uint32_t* pt_b    = reinterpret_cast<const uint32_t*>(p_pt);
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

        uint32_t nu = 0u;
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
#ifdef DIRECT_SDPA_OPT
#pragma GCC unroll 8
#endif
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
#ifdef DIRECT_SDPA_R2_FAST
                    if (r == 0u) {
                        // Row 0 blocks from idx_topk are guaranteed unique -> direct insert without u_b4 compare!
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
                    } else
#endif
                    for (uint32_t i = 0; i < TOPB; ++i) {
                        const uint32_t b4 = row_bi[i];
                        if (b4 < NB_MAX_4) {
#ifdef DIRECT_SDPA_OPT
                            if (r > 0u && i < nu && u_b4[i] == b4) {
                                u_tmask[i] |= full_m;
                                continue;
                            }
#endif
                            insert_blk(b4, full_m);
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

        const uint32_t n_ch     = (nu + BLKS_CH - 1u) / BLKS_CH;
        const uint32_t n_act_p  = (n_ch < P_CORES) ? n_ch : P_CORES;
        const uint32_t ch_per   = n_ch / P_CORES;
        const uint32_t ch_rem   = n_ch % P_CORES;
        const uint32_t ch_start = p_id * ch_per + ((p_id < ch_rem) ? p_id : ch_rem);
        const uint32_t ch_cnt   = ch_per + ((p_id < ch_rem) ? 1u : 0u);

        // Pre-translate physical blk4 page IDs ONLY for this core's slice!
        const uint32_t b_lo = ch_start * BLKS_CH;
        const uint32_t b_hi_raw = (ch_start + ch_cnt) * BLKS_CH;
        const uint32_t b_hi = (b_hi_raw < nu) ? b_hi_raw : nu;
        for (uint32_t i = b_lo; i < b_hi; ++i) {
            const uint32_t b4 = u_b4[i];
            phys_b4[i] = (pt_b[b4 >> 8] << 8) | (b4 & 255u);
        }

        volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(u_base + OFF_HDR);
        hdr[0] = ch_cnt;
        hdr[1] = n_act_p;
        hdr[2] = nu;
        hdr[3] = ch_start;
        asm volatile("fence" ::: "memory");
        cublk.push_back(1);

        cctl.reserve_back(1);
        volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr());
        ctl[0] = ch_cnt;
        ctl[1] = n_act_p;
        asm volatile("fence" ::: "memory");
        cctl.push_back(1);

        if (ch_cnt == 0u) return;

        // Stream K chunks with 2-bank read/unpack overlap inside cb_tmp_k
        const uint32_t p_tmp0 = get_write_ptr(cb_tmp_k);
#ifdef DIRECT_SDPA_R2_FAST
        if constexpr (K_CHUNK_T >= 2u && (K_CHUNK_T & 1u) == 0u) {
            // 16-block (2-tile) cross-chunk double-buffered DRAM prefetch (32*TB8):
            // 2x deeper DRAM queue, 2x fewer read barriers, 4x fewer invalidate_l1_cache()!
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
                    if ((pair_abs & 1u) == 0u) invalidate_l1_cache();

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
                    for (uint32_t s = 0; s < nv0; ++s) unpack_blk4_slot(kt0_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot(kt0_out, s);

                    const uint32_t kt1_out = kt0_out + 8u * TB8;
                    const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                    for (uint32_t s = 0; s < nv1; ++s) unpack_blk4_slot(kt1_out, cur_tmp + (8u + s) * TB8, s);
                    for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot(kt1_out, s);

                    cur_nv = nxt_nv;
                }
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
                    if ((t_abs & 1u) == 0u) invalidate_l1_cache();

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
                    for (uint32_t s = 0; s < cur_nv; ++s) unpack_blk4_slot(kt_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = cur_nv; s < 8u; ++s) zero_blk4_slot(kt_out, s);
                    cur_nv = nxt_nv;
                }
                asm volatile("fence" ::: "memory");
                ck.push_back(K_CHUNK_T * 8u);
            }
        }
#elif defined(DIRECT_SDPA_OPT)
        const uint32_t p_tmp1 = p_tmp0 + 8u * TB8;
        // Cross-chunk 2-bank prefetch: only ONE cold DRAM stall at (ch=0, kt=0) across all chunks!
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
                invalidate_l1_cache();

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
                for (uint32_t s = 0; s < cur_nv; ++s) {
                    unpack_blk4_slot(kt_out, cur_tmp + s * TB8, s);
                }
                for (uint32_t s = cur_nv; s < 8u; ++s) {
                    zero_blk4_slot(kt_out, s);
                }
                cur_nv = nxt_nv;
            }
            asm volatile("fence" ::: "memory");
            ck.push_back(K_CHUNK_T * 8u);
        }
#else
        const uint32_t p_tmp1 = p_tmp0 + 8u * TB8;
        for (uint32_t ch = 0; ch < ch_cnt; ++ch) {
            ck.reserve_back(K_CHUNK_T * 8u);
            const uint32_t k_dst = ck.get_write_ptr();
            const uint32_t ch_b0 = (ch_start + ch) * BLKS_CH;

            // Issue first K-tile reads
            uint32_t cur_idx0 = ch_b0;
            uint32_t cur_nv   = (cur_idx0 < nu) ? ((nu - cur_idx0 < 8u) ? (nu - cur_idx0) : 8u) : 0u;
            for (uint32_t s = 0; s < cur_nv; ++s) {
                noc_async_read(ksT.get_noc_addr(phys_b4[cur_idx0 + s]), p_tmp0 + s * TB8, TB8);
            }

            for (uint32_t kt = 0; kt < K_CHUNK_T; ++kt) {
                const uint32_t cur_tmp = (kt & 1u) ? p_tmp1 : p_tmp0;
                const uint32_t nxt_tmp = (kt & 1u) ? p_tmp0 : p_tmp1;
                noc_async_read_barrier();
                invalidate_l1_cache();

                // Prefetch next kt while unpacking current kt!
                uint32_t nxt_nv = 0u;
                if (kt + 1u < K_CHUNK_T) {
                    const uint32_t nxt_idx0 = ch_b0 + (kt + 1u) * 8u;
                    nxt_nv = (nxt_idx0 < nu) ? ((nu - nxt_idx0 < 8u) ? (nu - nxt_idx0) : 8u) : 0u;
                    for (uint32_t s = 0; s < nxt_nv; ++s) {
                        noc_async_read(ksT.get_noc_addr(phys_b4[nxt_idx0 + s]), nxt_tmp + s * TB8, TB8);
                    }
                }

                const uint32_t kt_out = k_dst + kt * 8u * TB8;
                for (uint32_t s = 0; s < cur_nv; ++s) {
                    unpack_blk4_slot(kt_out, cur_tmp + s * TB8, s);
                }
                for (uint32_t s = cur_nv; s < 8u; ++s) {
                    zero_blk4_slot(kt_out, s);
                }
                cur_nv = nxt_nv;
            }
            asm volatile("fence" ::: "memory");
            ck.push_back(K_CHUNK_T * 8u);
        }
#endif
    } else {
        // DM1 (BRISC, NOC_1): pack Q_b -> stream V & build mask -> tree-reduce -> root writes attn!
        CircularBuffer cq(cb_q), czero(cb_zero), cublk(cb_ublk), cv(cb_v), cmask(cb_mask), crx(cb_rx), ctx(cb_tx);
        const auto qT    = TensorAccessor(q_a,    q_addr,    TB16);
        const auto vsT   = TensorAccessor(vs_a,   vs_addr,   TB8);
        const auto attnT = TensorAccessor(attn_a, attn_addr, TB16);
        const uint32_t p_tmp = get_write_ptr(cb_tmp_v);

        // Prepare cb_zero and cb_q WHILE DM0 is deduping U_blk!
        czero.reserve_back(1);
        uint32_t* z32 = reinterpret_cast<uint32_t*>(czero.get_write_ptr());
        for (uint32_t i = 0; i < TB16 / 4u; ++i) z32[i] = 0u;

        cq.reserve_back(SQ_T * 8u);
        const uint32_t q_l1 = cq.get_write_ptr();
        uint32_t* q32 = reinterpret_cast<uint32_t*>(q_l1);
        for (uint32_t i = 0; i < (SQ_T * 8u * TB16) / 4u; ++i) q32[i] = 0u;

        // Read first 1024 B (faces 0+1, rows 0..15 >= NH) of each q_dec tile for rows b_id*R .. b_id*R+R-1
#ifdef DIRECT_SDPA_R2_FAST
        // cb_tmp_v is 32*TB8 = 34,816 B >= 4*8*1024 = 32,768 B -> batch up to 4 rows per read barrier!
        for (uint32_t r0 = 0; r0 < R_PER_STR; r0 += 4u) {
            const uint32_t nr = (R_PER_STR - r0 < 4u) ? (R_PER_STR - r0) : 4u;
            for (uint32_t dr = 0; dr < nr; ++dr) {
                const uint32_t pg0 = (b_id * R_PER_STR + r0 + dr) * 8u;
                for (uint32_t d = 0; d < 8u; ++d) {
                    noc_async_read(qT.get_noc_addr(pg0 + d), p_tmp + (dr * 8u + d) * 1024u, 1024u);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            for (uint32_t dr = 0; dr < nr; ++dr) {
                const uint32_t r  = r0 + dr;
                const uint32_t qt = r >> 2;
                const uint32_t lr = r & 3u;
                for (uint32_t d = 0; d < 8u; ++d) {
                    const uint32_t src_t = p_tmp + (dr * 8u + d) * 1024u;
                    const uint32_t dst_t = q_l1 + (qt * 8u + d) * TB16;
                    for (uint32_t h = 0; h < NH; ++h) {
                        const uint32_t qrow = lr * NH + h;
                        copy32_l1(dst_t + rowoff_bf16(qrow, 0u), src_t + h * 32u);
                        copy32_l1(dst_t + rowoff_bf16(qrow, 1u), src_t + 512u + h * 32u);
                    }
                }
            }
        }
#else
        for (uint32_t r = 0; r < R_PER_STR; ++r) {
            const uint32_t pg0 = (b_id * R_PER_STR + r) * 8u;
            for (uint32_t d = 0; d < 8u; ++d) {
                noc_async_read(qT.get_noc_addr(pg0 + d), p_tmp + d * 1024u, 1024u);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            const uint32_t qt = r >> 2;
            const uint32_t lr = r & 3u;
            for (uint32_t d = 0; d < 8u; ++d) {
                const uint32_t src_t = p_tmp + d * 1024u;
                const uint32_t dst_t = q_l1 + (qt * 8u + d) * TB16;
                for (uint32_t h = 0; h < NH; ++h) {
                    const uint32_t qrow = lr * NH + h;
                    copy32_l1(dst_t + rowoff_bf16(qrow, 0u), src_t + h * 32u);
                    copy32_l1(dst_t + rowoff_bf16(qrow, 1u), src_t + 512u + h * 32u);
                }
            }
        }
#endif

        // Pre-zero all 2 * SQ_T * K_CHUNK_T mask tiles ONCE while DM0 is deduping!
        // Padding rows [R_PER_QT*NH..31] stay 0.0f forever, and all-valid/all-NEG rows skip redundant writes!
#ifdef DIRECT_SDPA_R2_FAST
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
#elif defined(DIRECT_SDPA_OPT)
        const uint32_t mask_base = get_write_ptr(cb_mask);
        constexpr uint32_t N_MASK_SLOTS = 2u * SQ_T * K_CHUNK_T;
        uint8_t mask_dirty[16];
        for (uint32_t i = 0; i < N_MASK_SLOTS; ++i) mask_dirty[i] = 0u;
        {
            uint32_t* m32 = reinterpret_cast<uint32_t*>(mask_base);
            constexpr uint32_t MASK_WORDS = (N_MASK_SLOTS * TB16) / 4u;
#pragma GCC unroll 8
            for (uint32_t i = 0; i < MASK_WORDS; ++i) m32[i] = 0u;
        }
#endif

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

        // Stream V chunks + build exact additive mask tiles OVERLAPPED with V DRAM reads!
#ifdef DIRECT_SDPA_R2_FAST
        if constexpr (K_CHUNK_T >= 2u && (K_CHUNK_T & 1u) == 0u) {
            // Early cmask push BEFORE V barrier (overlaps Compute Q@K^T+softmax with V fetch/unpack!)
            // + 16-block (2-tile) cross-chunk double-buffered V prefetch (4x fewer invalidate_l1_cache!)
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
                // 1) Build & push all masks for chunk ch WHILE V DRAM reads are in flight!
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

                // 2) Unpack V chunk (16-block bursts) while Compute runs Q@K^T + softmax!
                cv.reserve_back(K_CHUNK_T * 8u);
                const uint32_t v_dst = cv.get_write_ptr();
                for (uint32_t kp = 0; kp < (K_CHUNK_T >> 1); ++kp) {
                    const uint32_t pair_abs = ch * (K_CHUNK_T >> 1) + kp;
                    const uint32_t cur_tmp  = (pair_abs & 1u) ? p_tmp1 : p_tmp0;
                    const uint32_t nxt_tmp  = (pair_abs & 1u) ? p_tmp0 : p_tmp1;
                    noc_async_read_barrier();
                    if ((pair_abs & 1u) == 0u) invalidate_l1_cache();

                    uint32_t nxt_nv = 0u;
                    const uint32_t p_nxt = pair_abs + 1u;
                    if (p_nxt < total_pairs) {
                        const uint32_t nxt_idx0 = b_base0 + (p_nxt << 4);
                        nxt_nv = (nxt_idx0 < nu) ? ((nu - nxt_idx0 < 16u) ? (nu - nxt_idx0) : 16u) : 0u;
                        for (uint32_t s = 0; s < nxt_nv; ++s) {
                            noc_async_read(vsT.get_noc_addr(phys_b4[nxt_idx0 + s]), nxt_tmp + s * TB8, TB8);
                        }
                    }

                    const uint32_t kt0_out = v_dst + (kp * 2u) * 8u * TB8;
                    const uint32_t nv0 = (cur_nv < 8u) ? cur_nv : 8u;
                    for (uint32_t s = 0; s < nv0; ++s) unpack_blk4_slot(kt0_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot(kt0_out, s);

                    const uint32_t kt1_out = kt0_out + 8u * TB8;
                    const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                    for (uint32_t s = 0; s < nv1; ++s) unpack_blk4_slot(kt1_out, cur_tmp + (8u + s) * TB8, s);
                    for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot(kt1_out, s);

                    cur_nv = nxt_nv;
                }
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

                cv.reserve_back(K_CHUNK_T * 8u);
                const uint32_t v_dst = cv.get_write_ptr();
                for (uint32_t kt = 0; kt < K_CHUNK_T; ++kt) {
                    const uint32_t t_abs   = ch * K_CHUNK_T + kt;
                    const uint32_t cur_tmp = (t_abs & 1u) ? p_tmp1 : p_tmp0;
                    const uint32_t nxt_tmp = (t_abs & 1u) ? p_tmp0 : p_tmp1;
                    noc_async_read_barrier();
                    if ((t_abs & 1u) == 0u) invalidate_l1_cache();

                    uint32_t nxt_nv = 0u;
                    const uint32_t t_nxt = t_abs + 1u;
                    if (t_nxt < total_kt) {
                        const uint32_t nxt_idx0 = b_base0 + t_nxt * 8u;
                        nxt_nv = (nxt_idx0 < nu) ? ((nu - nxt_idx0 < 8u) ? (nu - nxt_idx0) : 8u) : 0u;
                        for (uint32_t s = 0; s < nxt_nv; ++s) {
                            noc_async_read(vsT.get_noc_addr(phys_b4[nxt_idx0 + s]), nxt_tmp + s * TB8, TB8);
                        }
                    }

                    const uint32_t kt_out = v_dst + kt * 8u * TB8;
                    for (uint32_t s = 0; s < cur_nv; ++s) unpack_blk4_slot(kt_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = cur_nv; s < 8u; ++s) zero_blk4_slot(kt_out, s);
                    cur_nv = nxt_nv;
                }
                asm volatile("fence" ::: "memory");
                cv.push_back(K_CHUNK_T * 8u);
            }
        }
#elif defined(DIRECT_SDPA_OPT)
        const uint32_t p_tmp0 = p_tmp;
        const uint32_t p_tmp1 = p_tmp + 8u * TB8;
        const uint32_t total_kt = ch_cnt * K_CHUNK_T;
        const uint32_t b_base0  = ch_start * BLKS_CH;
        uint32_t cur_nv = (b_base0 < nu) ? ((nu - b_base0 < 8u) ? (nu - b_base0) : 8u) : 0u;
        for (uint32_t s = 0; s < cur_nv; ++s) {
            noc_async_read(vsT.get_noc_addr(phys_b4[b_base0 + s]), p_tmp0 + s * TB8, TB8);
        }

        for (uint32_t ch = 0; ch < ch_cnt; ++ch) {
            cv.reserve_back(K_CHUNK_T * 8u);
            cmask.reserve_back(SQ_T * K_CHUNK_T);
            const uint32_t v_dst = cv.get_write_ptr();
            const uint32_t m_dst = cmask.get_write_ptr();
            const uint32_t ch_b0 = (ch_start + ch) * BLKS_CH;

            // Build kt=0 mask while (ch, 0) V DRAM read is in flight!
            for (uint32_t qt = 0; qt < SQ_T; ++qt) {
                build_mask_tile_opt<R_PER_QT, NH>(m_dst + (qt * K_CHUNK_T) * TB16, mask_base, mask_dirty, u_tmask + ch_b0, qt, cur_nv);
            }

            for (uint32_t kt = 0; kt < K_CHUNK_T; ++kt) {
                const uint32_t t_abs   = ch * K_CHUNK_T + kt;
                const uint32_t cur_tmp = (t_abs & 1u) ? p_tmp1 : p_tmp0;
                const uint32_t nxt_tmp = (t_abs & 1u) ? p_tmp0 : p_tmp1;
                noc_async_read_barrier();
                invalidate_l1_cache();

                // Prefetch next V tile (including cross-chunk!) WHILE unpacking current V tile + building next mask!
                uint32_t nxt_nv = 0u;
                const uint32_t t_nxt = t_abs + 1u;
                uint32_t nxt_idx0 = 0u;
                if (t_nxt < total_kt) {
                    nxt_idx0 = b_base0 + t_nxt * 8u;
                    nxt_nv = (nxt_idx0 < nu) ? ((nu - nxt_idx0 < 8u) ? (nu - nxt_idx0) : 8u) : 0u;
                    for (uint32_t s = 0; s < nxt_nv; ++s) {
                        noc_async_read(vsT.get_noc_addr(phys_b4[nxt_idx0 + s]), nxt_tmp + s * TB8, TB8);
                    }
                }

                const uint32_t kt_out = v_dst + kt * 8u * TB8;
                for (uint32_t s = 0; s < cur_nv; ++s) {
                    unpack_blk4_slot(kt_out, cur_tmp + s * TB8, s);
                }
                for (uint32_t s = cur_nv; s < 8u; ++s) {
                    zero_blk4_slot(kt_out, s);
                }

                if (kt + 1u < K_CHUNK_T) {
                    for (uint32_t qt = 0; qt < SQ_T; ++qt) {
                        build_mask_tile_opt<R_PER_QT, NH>(m_dst + (qt * K_CHUNK_T + kt + 1u) * TB16, mask_base, mask_dirty, u_tmask + nxt_idx0, qt, nxt_nv);
                    }
                }
                cur_nv = nxt_nv;
            }
            asm volatile("fence" ::: "memory");
            cmask.push_back(SQ_T * K_CHUNK_T);
            cv.push_back(K_CHUNK_T * 8u);
        }
#else
        for (uint32_t ch = 0; ch < ch_cnt; ++ch) {
            cv.reserve_back(K_CHUNK_T * 8u);
            cmask.reserve_back(SQ_T * K_CHUNK_T);
            const uint32_t v_dst = cv.get_write_ptr();
            const uint32_t m_dst = cmask.get_write_ptr();
            const uint32_t ch_b0 = (ch_start + ch) * BLKS_CH;

            for (uint32_t kt = 0; kt < K_CHUNK_T; ++kt) {
                const uint32_t idx0 = ch_b0 + kt * 8u;
                const uint32_t nv   = (idx0 < nu) ? ((nu - idx0 < 8u) ? (nu - idx0) : 8u) : 0u;
                for (uint32_t s = 0; s < nv; ++s) {
                    noc_async_read(vsT.get_noc_addr(phys_b4[idx0 + s]), p_tmp + s * TB8, TB8);
                }

                // Build exact mask tiles for this kt WHILE V DRAM reads are in flight!
                const uint32_t* tm_ptr = u_tmask + idx0;
                for (uint32_t qt = 0; qt < SQ_T; ++qt) {
                    build_mask_tile<R_PER_QT, NH>(m_dst + (qt * K_CHUNK_T + kt) * TB16, tm_ptr, qt, nv);
                }

                noc_async_read_barrier();
                invalidate_l1_cache();

                const uint32_t kt_out = v_dst + kt * 8u * TB8;
                for (uint32_t s = 0; s < nv; ++s) {
                    unpack_blk4_slot(kt_out, p_tmp + s * TB8, s);
                }
                for (uint32_t s = nv; s < 8u; ++s) {
                    zero_blk4_slot(kt_out, s);
                }
            }
            asm volatile("fence" ::: "memory");
            cmask.push_back(SQ_T * K_CHUNK_T);
            cv.push_back(K_CHUNK_T * 8u);
        }
#endif
        cublk.pop_front(1);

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

        // Root core (p_id == 0): unpack final O [SQ_T, 8] -> attn [1, M, NH, 256] TILE!
        ctx.wait_front(SQ_T * 8u);
        invalidate_l1_cache();
        const uint32_t o_l1 = ctx.get_read_ptr();

        // Zero p_tmp once; rows 0..NH-1 overwritten per r, rows NH..31 stay clean 0!
#ifdef DIRECT_SDPA_R2_FAST
        if constexpr (R_PER_STR <= 2u) {
            // cb_tmp_v is 32*TB8 = 34,816 B >= 2*8*2048 = 32,768 B -> write all rows in ONE barrier!
            uint32_t* t32 = reinterpret_cast<uint32_t*>(p_tmp);
            for (uint32_t i = 0; i < (R_PER_STR * 8u * TB16) / 4u; ++i) t32[i] = 0u;
            for (uint32_t r = 0; r < R_PER_STR; ++r) {
                const uint32_t qt = r >> 2;
                const uint32_t lr = r & 3u;
                for (uint32_t d = 0; d < 8u; ++d) {
                    const uint32_t src_t = o_l1 + (qt * 8u + d) * TB16;
                    const uint32_t dst_t = p_tmp + (r * 8u + d) * TB16;
                    for (uint32_t h = 0; h < NH; ++h) {
                        const uint32_t qrow = lr * NH + h;
                        copy32_l1(dst_t + h * 32u,        src_t + rowoff_bf16(qrow, 0u));
                        copy32_l1(dst_t + 512u + h * 32u, src_t + rowoff_bf16(qrow, 1u));
                    }
                }
            }
            asm volatile("fence" ::: "memory");
            for (uint32_t r = 0; r < R_PER_STR; ++r) {
                const uint32_t pg0 = (b_id * R_PER_STR + r) * 8u;
                for (uint32_t d = 0; d < 8u; ++d) {
                    noc_async_write(p_tmp + (r * 8u + d) * TB16, attnT.get_noc_addr(pg0 + d), TB16);
                }
            }
            noc_async_write_barrier();
        } else {
            uint32_t* t32 = reinterpret_cast<uint32_t*>(p_tmp);
            for (uint32_t i = 0; i < (8u * TB16) / 4u; ++i) t32[i] = 0u;

            for (uint32_t r = 0; r < R_PER_STR; ++r) {
                const uint32_t qt = r >> 2;
                const uint32_t lr = r & 3u;
                for (uint32_t d = 0; d < 8u; ++d) {
                    const uint32_t src_t = o_l1 + (qt * 8u + d) * TB16;
                    const uint32_t dst_t = p_tmp + d * TB16;
                    for (uint32_t h = 0; h < NH; ++h) {
                        const uint32_t qrow = lr * NH + h;
                        copy32_l1(dst_t + h * 32u,        src_t + rowoff_bf16(qrow, 0u));
                        copy32_l1(dst_t + 512u + h * 32u, src_t + rowoff_bf16(qrow, 1u));
                    }
                }
                asm volatile("fence" ::: "memory");
                const uint32_t pg0 = (b_id * R_PER_STR + r) * 8u;
                for (uint32_t d = 0; d < 8u; ++d) {
                    noc_async_write(p_tmp + d * TB16, attnT.get_noc_addr(pg0 + d), TB16);
                }
                noc_async_write_barrier();
            }
        }
#else
        // Zero p_tmp (8 * 2048 B) once; rows 0..NH-1 overwritten per r, rows NH..31 stay clean 0!
        uint32_t* t32 = reinterpret_cast<uint32_t*>(p_tmp);
        for (uint32_t i = 0; i < (8u * TB16) / 4u; ++i) t32[i] = 0u;

        for (uint32_t r = 0; r < R_PER_STR; ++r) {
            const uint32_t qt = r >> 2;
            const uint32_t lr = r & 3u;
            for (uint32_t d = 0; d < 8u; ++d) {
                const uint32_t src_t = o_l1 + (qt * 8u + d) * TB16;
                const uint32_t dst_t = p_tmp + d * TB16;
                for (uint32_t h = 0; h < NH; ++h) {
                    const uint32_t qrow = lr * NH + h;
                    copy32_l1(dst_t + h * 32u,        src_t + rowoff_bf16(qrow, 0u));
                    copy32_l1(dst_t + 512u + h * 32u, src_t + rowoff_bf16(qrow, 1u));
                }
            }
            asm volatile("fence" ::: "memory");
            const uint32_t pg0 = (b_id * R_PER_STR + r) * 8u;
            for (uint32_t d = 0; d < 8u; ++d) {
                noc_async_write(p_tmp + d * TB16, attnT.get_noc_addr(pg0 + d), TB16);
            }
            noc_async_write_barrier();
        }
#endif
        ctx.pop_front(SQ_T * 8u);
    }
}
