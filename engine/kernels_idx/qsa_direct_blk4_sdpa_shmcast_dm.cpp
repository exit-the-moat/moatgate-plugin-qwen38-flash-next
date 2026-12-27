// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_direct_blk4_sdpa_shmcast_dm.cpp: R3-2b Shared-Prefix Cross-Stream KV Multicast SDPA V2 DM!
//   - Groups G_M streams (4 or 8) on a contiguous 1D physical NOC rect per P-plane.
//   - Detects exact shared physical prefix sh_pg from pt_all across all G_M group streams.
//   - When sh_pg == 0: zero multicast overhead, runs pure stream-local posted-DMA+sorted path!
//   - When sh_pg > 0:
//       * Blocks in [0, sh_pg*256) wanted by >= 2 streams in the group (refcnt >= 2) are placed
//         in a deterministic shared list (sorted by phys_page), round-robin read+unpacked by 1
//         leader core per 32-block chunk, and hardware-multicast (K on NOC_0, V on NOC_1) into
//         all G_M-1 sibling cores' cb_k/cb_v slots!
//       * Every core prefetches its own next owned shared chunk from DRAM in parallel while acting
//         as a multicast sibling -> hides GDDR6 latency across all G_M cores!
//       * Each core independently computes its OWN stream-specific cb_mask (100% bit-exact!).
//       * Blocks with refcnt == 1 or b4 >= sh_end run stream-locally in the divergent phase
//         (zero wasted compute on 250k divergent queries!).
//   - Feeds exact same cb_q/cb_k/cb_v/cb_mask/cb_ctl protocol into unchanged sdpa_v2_compute.cpp!
//
// CTAs: [ROLE, R_PER_STR, NH, P_CORES, K_CHUNK_T, NB_MAX_4, PT_BYTES, POS_BYTES, MT_TILES, SRC_XT, BASE_G, G_M,
//        acc(q_tiled), acc(ks), acc(vs), acc(bi), acc(pos), acc(pt), acc(qkv), acc(o_mt)]
// Common RTAs: [q_addr, ks_addr, vs_addr, bi_addr, pos_addr, pt_addr, qkv_addr, o_addr]
// Per-core RTAs: [b_id, p_id, par_x, par_y, cx0, cy0, ..., cx5, cy5,
//                 grp_b0, g_id, mc_x0, mc_y0, mc_x1, mc_y1, gx0, gy0, ..., gx_{G_M-1}, gy_{G_M-1}]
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

// Semaphores: 0..1 P-plane tree, 2..5 DM0 K mcast, 6..9 DM1 V mcast (total 10 < 16)
constexpr uint32_t SEM_RDY        = 0u;
constexpr uint32_t SEM_DONE       = 1u;
constexpr uint32_t SEM_SH_K_RDY0  = 2u;
constexpr uint32_t SEM_SH_K_RDY1  = 3u;
constexpr uint32_t SEM_SH_K_ACK0  = 4u;
constexpr uint32_t SEM_SH_K_ACK1  = 5u;
constexpr uint32_t SEM_SH_V_RDY0  = 6u;
constexpr uint32_t SEM_SH_V_RDY1  = 7u;
constexpr uint32_t SEM_SH_V_ACK0  = 8u;
constexpr uint32_t SEM_SH_V_ACK1  = 9u;

constexpr uint32_t DHT     = 8u;
constexpr uint32_t TB8     = 1088u;
constexpr uint32_t TB16    = 2048u;
constexpr uint32_t BI_PAGE = 2048u;
constexpr uint32_t TOPB    = 512u;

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

FORCE_INLINE void zero64_l1(uint32_t dst_addr) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
#pragma GCC unroll 16
    for (uint32_t i = 0; i < 16u; ++i) d[i] = 0u;
}

template <bool POSTED = true>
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
    const uint32_t b_man = blk_addr + 64u;

    for (uint32_t d = 0; d < DHT; ++d) {
        const uint32_t tb = p_out + d * TB8;
        volatile tt_l1_ptr uint32_t* t_exp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tb);
        t_exp[e0i] = b_exp[d * 2u + 0u];
        t_exp[e1i] = b_exp[d * 2u + 1u];
        noc_async_write_one_packet_with_state<POSTED>(b_man + (d * 2u + 0u) * 64u, tb + m0o);
        noc_async_write_one_packet_with_state<POSTED>(b_man + (d * 2u + 1u) * 64u, tb + m1o);
    }
}

template <bool POSTED = true>
FORCE_INLINE void zero_blk4_slot_dma_t(uint32_t p_out, uint32_t zero64_l1_addr, uint32_t s) {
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
        noc_async_write_one_packet_with_state<POSTED>(zero64_l1_addr, tb + m0o);
        noc_async_write_one_packet_with_state<POSTED>(zero64_l1_addr, tb + m1o);
    }
}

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

FORCE_INLINE void sort_by_page_pair(
    uint32_t* key_phys,
    uint32_t* val_aux,
    uint32_t n,
    uint16_t* bcnt,
    uint32_t* tmp_phys,
    uint32_t* tmp_aux
) {
    constexpr uint32_t NBKT = 288u;
    for (uint32_t p = 0u; p < NBKT; ++p) bcnt[p] = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t pg = key_phys[i] >> 8;
        if (pg >= NBKT) pg = NBKT - 1u;
        bcnt[pg]++;
    }
    uint32_t acc = 0u;
    for (uint32_t p = 0u; p < NBKT; ++p) {
        const uint32_t c = bcnt[p];
        bcnt[p] = static_cast<uint16_t>(acc);
        acc += c;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t pb = key_phys[i];
        uint32_t pg = pb >> 8;
        if (pg >= NBKT) pg = NBKT - 1u;
        const uint32_t dst = bcnt[pg]++;
        tmp_phys[dst] = pb;
        tmp_aux[dst]  = val_aux[i];
    }
    for (uint32_t i = 0u; i < n; ++i) {
        key_phys[i] = tmp_phys[i];
        val_aux[i]  = tmp_aux[i];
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
    constexpr uint32_t G_M       = get_compile_time_arg_val(11);

    constexpr uint32_t SQ_T      = (R_PER_STR <= 4u) ? 1u : 2u;
    constexpr uint32_t R_PER_QT  = (R_PER_STR <= 4u) ? R_PER_STR : 4u;
    constexpr uint32_t BLKS_CH   = K_CHUNK_T * 8u;
    constexpr uint32_t CH_TILES  = K_CHUNK_T * 8u;
    constexpr uint32_t CH_BYTES  = CH_TILES * TB8;
    constexpr uint32_t PAIRS_CH  = K_CHUNK_T >> 1;

    constexpr uint32_t MAX_MY_U   = R_PER_STR * TOPB + 16u;
    constexpr uint32_t MAX_SH_U   = (G_M <= 4u)
        ? ((R_PER_STR <= 4u) ? 2048u : 3072u)
        : ((R_PER_STR <= 4u) ? 3072u : 4096u);
    constexpr uint32_t MAX_TOT    = MAX_SH_U + MAX_MY_U + 64u;
    constexpr uint32_t MY_HT_SIZE = (R_PER_STR <= 1u) ? 1024u : ((R_PER_STR <= 2u) ? 2048u : ((R_PER_STR <= 4u) ? 4096u : 8192u));
    constexpr uint32_t MY_HT_MASK = MY_HT_SIZE - 1u;
    constexpr uint32_t MY_HT_SH   = (MY_HT_SIZE == 1024u) ? 22u : ((MY_HT_SIZE == 2048u) ? 21u : ((MY_HT_SIZE == 4096u) ? 20u : 19u));
    constexpr uint32_t U_HT_SIZE  = (G_M * R_PER_STR <= 16u) ? 8192u : ((G_M * R_PER_STR <= 32u) ? 16384u : 32768u);
    constexpr uint32_t U_HT_MASK  = U_HT_SIZE - 1u;
    constexpr uint32_t U_HT_SH    = (U_HT_SIZE == 8192u) ? 19u : ((U_HT_SIZE == 16384u) ? 18u : 17u);
    constexpr uint32_t MAX_U_ALL  = U_HT_SIZE >> 1;

    constexpr auto q_a    = TensorAccessorArgs<12>();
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
    const uint32_t grp_b0   = get_arg_val<uint32_t>(16);
    const uint32_t g_id     = get_arg_val<uint32_t>(17);
    const uint32_t mc_x0_n0 = get_arg_val<uint32_t>(18);
    const uint32_t mc_y0_n0 = get_arg_val<uint32_t>(19);
    const uint32_t mc_x1_n0 = get_arg_val<uint32_t>(20);
    const uint32_t mc_y1_n0 = get_arg_val<uint32_t>(21);

    uint32_t gx[G_M], gy[G_M];
    for (uint32_t g = 0u; g < G_M; ++g) {
        gx[g] = get_arg_val<uint32_t>(22u + 2u * g);
        gy[g] = get_arg_val<uint32_t>(23u + 2u * g);
    }

    // NOC-direction-aware multicast rect coords (NOC_0: min..max, NOC_1: max..min)
    const uint32_t mc_x0 = (noc_index == 0) ? mc_x0_n0 : mc_x1_n0;
    const uint32_t mc_y0 = (noc_index == 0) ? mc_y0_n0 : mc_y1_n0;
    const uint32_t mc_x1 = (noc_index == 0) ? mc_x1_n0 : mc_x0_n0;
    const uint32_t mc_y1 = (noc_index == 0) ? mc_y1_n0 : mc_y0_n0;

    constexpr uint32_t OFF_HDR      = 0u;
    constexpr uint32_t OFF_ZERO64   = 128u;
    constexpr uint32_t OFF_ONE      = 192u;
    constexpr uint32_t OFF_PHYS     = 256u;
    constexpr uint32_t OFF_TMASK    = OFF_PHYS + align64(MAX_TOT * 4u);
    constexpr uint32_t OFF_POS      = OFF_TMASK + align64(MAX_TOT * 4u);
    constexpr uint32_t OFF_PT       = OFF_POS + align64(POS_BYTES);
    constexpr uint32_t OFF_BI       = OFF_PT + align64(G_M * PT_BYTES);
    constexpr uint32_t OFF_MY_UB4   = OFF_BI + align64(G_M * R_PER_STR * BI_PAGE);
    constexpr uint32_t OFF_MY_TMASK = OFF_MY_UB4 + align64(MAX_MY_U * 4u);
    constexpr uint32_t OFF_MY_HT    = OFF_MY_TMASK + align64(MAX_MY_U * 4u);
    constexpr uint32_t OFF_U_B4     = OFF_MY_HT + align64(MY_HT_SIZE * 2u);
    constexpr uint32_t OFF_U_GMASK  = OFF_U_B4 + align64(MAX_U_ALL * 4u);
    constexpr uint32_t OFF_U_HT     = OFF_U_GMASK + align64(MAX_U_ALL * 2u);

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

        // Step 1: Read pos_all first (<= 1.2 KB) to get exact p_max_g and pt_rd_g
        noc_async_read(posT.get_noc_addr(0), p_pos, POS_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t* pos_all = reinterpret_cast<const uint32_t*>(p_pos);
        bool all_short_g = true;
        uint32_t p_max_g = 0u;
        uint32_t min_pages = 0xFFFFFFFFu;
        uint32_t p_max_s[G_M];
        for (uint32_t g = 0u; g < G_M; ++g) {
            const uint32_t* pb = pos_all + (grp_b0 + g) * R_PER_STR;
            uint32_t pm = 0u;
            for (uint32_t r = 0u; r < R_PER_STR; ++r) {
                const uint32_t pr = pb[r];
                if (pr >= 2048u) all_short_g = false;
                if (pr > pm) pm = pr;
            }
            p_max_s[g] = pm;
            if (pm > p_max_g) p_max_g = pm;
            const uint32_t npg = (pm >> 10) + 1u;
            if (npg < min_pages) min_pages = npg;
        }

        // Step 2: Issue compact pt_all reads for all G_M streams + blk_ids (only for long rows!)
        const uint32_t n_act_pg_g = (p_max_g >> 10) + 1u;
        uint32_t pt_rd_g = ((n_act_pg_g << 2) + 63u) & ~63u;
        if (pt_rd_g > PT_BYTES) pt_rd_g = PT_BYTES;
        for (uint32_t g = 0u; g < G_M; ++g) {
            noc_async_read(ptT.get_noc_addr(grp_b0 + g), p_pt + g * PT_BYTES, pt_rd_g);
        }
        // Wait for pt_all FIRST so if sh_pg == 0 we ONLY read MY stream's blk_ids!
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t* pt0 = reinterpret_cast<const uint32_t*>(p_pt);
        uint32_t sh_pg = 0u;
        for (uint32_t pg = 0u; pg < min_pages; ++pg) {
            const uint32_t p0 = pt0[pg];
            bool match = true;
            for (uint32_t g = 1u; g < G_M; ++g) {
                const uint32_t* ptg = reinterpret_cast<const uint32_t*>(p_pt + g * PT_BYTES);
                if (ptg[pg] != p0) {
                    match = false;
                    break;
                }
            }
            if (!match) break;
            sh_pg++;
        }
        const uint32_t sh_end = sh_pg * 256u;

        // Read blk_ids: if sh_pg > 0 read all G_M streams' long rows; if sh_pg == 0 read ONLY my stream!
        if (!all_short_g) {
            if (sh_pg > 0u) {
                for (uint32_t g = 0u; g < G_M; ++g) {
                    const uint32_t* pb = pos_all + (grp_b0 + g) * R_PER_STR;
                    for (uint32_t r = 0u; r < R_PER_STR; ++r) {
                        if (pb[r] >= 2048u) {
                            noc_async_read(
                                biT.get_noc_addr((grp_b0 + g) * R_PER_STR + r),
                                p_bi + (g * R_PER_STR + r) * BI_PAGE,
                                BI_PAGE
                            );
                        }
                    }
                }
            } else {
                const uint32_t* pb = pos_all + b_id * R_PER_STR;
                for (uint32_t r = 0u; r < R_PER_STR; ++r) {
                    if (pb[r] >= 2048u) {
                        noc_async_read(
                            biT.get_noc_addr(b_id * R_PER_STR + r),
                            p_bi + (g_id * R_PER_STR + r) * BI_PAGE,
                            BI_PAGE
                        );
                    }
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }

        uint32_t* phys_b4  = reinterpret_cast<uint32_t*>(u_base + OFF_PHYS);
        uint32_t* u_tmask  = reinterpret_cast<uint32_t*>(u_base + OFF_TMASK);
        uint32_t* my_ub4   = reinterpret_cast<uint32_t*>(u_base + OFF_MY_UB4);
        uint32_t* my_tmask = reinterpret_cast<uint32_t*>(u_base + OFF_MY_TMASK);
        uint16_t* my_ht    = reinterpret_cast<uint16_t*>(u_base + OFF_MY_HT);
        uint32_t* u_b4_all = reinterpret_cast<uint32_t*>(u_base + OFF_U_B4);
        uint16_t* u_gmask  = reinterpret_cast<uint16_t*>(u_base + OFF_U_GMASK);
        uint16_t* u_ht     = reinterpret_cast<uint16_t*>(u_base + OFF_U_HT);

        const uint32_t* my_pos = pos_all + b_id * R_PER_STR;
        const uint32_t* my_pt  = reinterpret_cast<const uint32_t*>(p_pt + g_id * PT_BYTES);

        auto is_my_blk = [&](uint32_t b4) -> bool {
            if constexpr (P_CORES == 1u) {
                return true;
            } else if constexpr ((P_CORES & (P_CORES - 1u)) == 0u) {
                return (b4 & (P_CORES - 1u)) == p_id;
            } else {
                return (b4 % P_CORES) == p_id;
            }
        };

        uint32_t sh_nu = 0u, sh_ch_cnt = 0u, sh_pad_end = 0u;
        uint32_t div_nu = 0u, div_ch_cnt = 0u;

        if (all_short_g) {
            const uint32_t nb_short_g  = (p_max_g >> 2) + 1u;
            const uint32_t nb_short_my = (p_max_s[g_id] >> 2) + 1u;
            const uint32_t sh_lim = (sh_end < nb_short_g) ? sh_end : nb_short_g;
            auto calc_my_short_tm = [&](uint32_t b4) -> uint32_t {
                uint32_t tm = 0u;
                for (uint32_t r = 0u; r < R_PER_STR; ++r) {
                    const uint32_t pr  = my_pos[r];
                    const uint32_t lim = pr >> 2;
                    if (b4 < lim) {
                        tm |= (0xFu << (r * 4u));
                    } else if (b4 == lim) {
                        const uint32_t sub_m = (1u << ((pr & 3u) + 1u)) - 1u;
                        tm |= (sub_m << (r * 4u));
                    }
                }
                return tm;
            };
            if (sh_pg > 0u) {
                for (uint32_t b4 = 0u; b4 < sh_lim; ++b4) {
                    if (is_my_blk(b4)) {
                        phys_b4[sh_nu] = (pt0[b4 >> 8] << 8) | (b4 & 255u);
                        u_tmask[sh_nu] = calc_my_short_tm(b4);
                        sh_nu++;
                    }
                }
                sh_ch_cnt  = (sh_nu + BLKS_CH - 1u) / BLKS_CH;
                sh_pad_end = sh_ch_cnt * BLKS_CH;
                for (uint32_t i = sh_nu; i < sh_pad_end; ++i) u_tmask[i] = 0u;
            }
            const uint32_t div_b0 = (sh_pg > 0u) ? sh_lim : 0u;
            for (uint32_t b4 = div_b0; b4 < nb_short_my; ++b4) {
                if (is_my_blk(b4)) {
                    phys_b4[sh_pad_end + div_nu] = (my_pt[b4 >> 8] << 8) | (b4 & 255u);
                    u_tmask[sh_pad_end + div_nu] = calc_my_short_tm(b4);
                    div_nu++;
                }
            }
            div_ch_cnt = (div_nu + BLKS_CH - 1u) / BLKS_CH;
        } else {
            // Step 3A: Build MY stream's exact hash table (my_ht, my_ub4, my_tmask)
            uint32_t* my_ht32 = reinterpret_cast<uint32_t*>(my_ht);
#pragma GCC unroll 8
            for (uint32_t i = 0u; i < (MY_HT_SIZE >> 1); ++i) my_ht32[i] = 0xFFFFFFFFu;

            uint32_t my_nu = 0u;
            auto insert_my = [&](uint32_t b4, uint32_t mask) {
                uint32_t h = ((b4 * 2654435761u) >> MY_HT_SH) & MY_HT_MASK;
                while (true) {
                    const uint16_t idx = my_ht[h];
                    if (idx == 0xFFFFu) {
                        my_ht[h]       = static_cast<uint16_t>(my_nu);
                        my_ub4[my_nu]   = b4;
                        my_tmask[my_nu] = mask;
                        my_nu++;
                        return;
                    }
                    if (my_ub4[idx] == b4) {
                        my_tmask[idx] |= mask;
                        return;
                    }
                    h = (h + 1u) & MY_HT_MASK;
                }
            };

            const uint32_t* my_bi = reinterpret_cast<const uint32_t*>(p_bi + g_id * R_PER_STR * BI_PAGE);
            for (uint32_t r = 0u; r < R_PER_STR; ++r) {
                const uint32_t pr  = my_pos[r];
                const uint32_t rsh = r * 4u;
                if (pr < 2048u) {
                    const uint32_t lim = pr >> 2;
                    for (uint32_t b4 = 0u; b4 < lim; ++b4) {
                        if (is_my_blk(b4)) insert_my(b4, 0xFu << rsh);
                    }
                    if (is_my_blk(lim)) {
                        const uint32_t sub_m = (1u << ((pr & 3u) + 1u)) - 1u;
                        insert_my(lim, sub_m << rsh);
                    }
                } else {
                    const uint32_t* row_bi = my_bi + r * TOPB;
                    const uint32_t full_m  = 0xFu << rsh;
                    for (uint32_t i = 0u; i < TOPB; ++i) {
                        const uint32_t b4 = row_bi[i];
                        if (b4 < NB_MAX_4 && is_my_blk(b4)) insert_my(b4, full_m);
                    }
                    const uint32_t tail_len = (pr + 1u) & 3u;
                    const uint32_t b4_tail  = (pr + 1u) >> 2;
                    if (tail_len > 0u && b4_tail < NB_MAX_4 && is_my_blk(b4_tail)) {
                        const uint32_t sub_m = (1u << tail_len) - 1u;
                        insert_my(b4_tail, sub_m << rsh);
                    }
                }
            }

            // Step 3B: If sh_pg > 0, deterministically build shared set (blocks < sh_end with refcnt >= 2)
            if (sh_pg > 0u) {
                uint32_t* u_ht32 = reinterpret_cast<uint32_t*>(u_ht);
#pragma GCC unroll 8
                for (uint32_t i = 0u; i < (U_HT_SIZE >> 1); ++i) u_ht32[i] = 0xFFFFFFFFu;

                uint32_t u_cnt = 0u;
                auto insert_union = [&](uint32_t b4, uint16_t gbit) {
                    uint32_t h = ((b4 * 2654435761u) >> U_HT_SH) & U_HT_MASK;
                    while (true) {
                        const uint16_t idx = u_ht[h];
                        if (idx == 0xFFFFu) {
                            if (__builtin_expect(u_cnt >= MAX_U_ALL, 0)) return;
                            u_ht[h]         = static_cast<uint16_t>(u_cnt);
                            u_b4_all[u_cnt] = b4;
                            u_gmask[u_cnt]  = gbit;
                            u_cnt++;
                            return;
                        }
                        if (u_b4_all[idx] == b4) {
                            u_gmask[idx] |= gbit;
                            return;
                        }
                        h = (h + 1u) & U_HT_MASK;
                    }
                };

                for (uint32_t g = 0u; g < G_M; ++g) {
                    const uint16_t gbit  = static_cast<uint16_t>(1u << g);
                    const uint32_t* gpos = pos_all + (grp_b0 + g) * R_PER_STR;
                    const uint32_t* gbi  = reinterpret_cast<const uint32_t*>(p_bi + g * R_PER_STR * BI_PAGE);
                    for (uint32_t r = 0u; r < R_PER_STR; ++r) {
                        const uint32_t pr = gpos[r];
                        if (pr < 2048u) {
                            const uint32_t lim = pr >> 2;
                            const uint32_t hi  = (lim + 1u < sh_end) ? (lim + 1u) : sh_end;
                            for (uint32_t b4 = 0u; b4 < hi; ++b4) {
                                if (is_my_blk(b4)) insert_union(b4, gbit);
                            }
                        } else {
                            const uint32_t* row_bi = gbi + r * TOPB;
                            for (uint32_t i = 0u; i < TOPB; ++i) {
                                const uint32_t b4 = row_bi[i];
                                if (b4 < sh_end && b4 < NB_MAX_4 && is_my_blk(b4)) {
                                    insert_union(b4, gbit);
                                }
                            }
                            const uint32_t tail_len = (pr + 1u) & 3u;
                            const uint32_t b4_tail  = (pr + 1u) >> 2;
                            if (tail_len > 0u && b4_tail < sh_end && b4_tail < NB_MAX_4 && is_my_blk(b4_tail)) {
                                insert_union(b4_tail, gbit);
                            }
                        }
                    }
                }

                // Collect shared blocks with refcnt >= 2 ((gm & (gm - 1)) != 0) deterministically!
                // Reuse u_tmask[0..sh_nu-1] temporarily to store sh_b4 while sorting alongside phys_b4!
                for (uint32_t i = 0u; i < u_cnt; ++i) {
                    const uint32_t gm = u_gmask[i];
                    if ((gm & (gm - 1u)) != 0u) {
                        if (__builtin_expect(sh_nu < MAX_SH_U, 1)) {
                            const uint32_t b4 = u_b4_all[i];
                            phys_b4[sh_nu] = (pt0[b4 >> 8] << 8) | (b4 & 255u);
                            u_tmask[sh_nu] = b4; // temporary: holds logical b4 during deterministic sort
                            sh_nu++;
                        }
                    }
                }

                // Deterministic 288-bucket sort of (phys_b4, sh_b4) -> identical across all G_M cores!
                if (sh_nu > 32u && sh_nu <= MAX_U_ALL && (sh_nu * 4u <= G_M * R_PER_STR * BI_PAGE)) {
                    sort_by_page_pair(
                        phys_b4,
                        u_tmask,
                        sh_nu,
                        u_ht,
                        u_b4_all,
                        reinterpret_cast<uint32_t*>(p_bi)
                    );
                }

                // Resolve MY stream's exact token mask for each shared block via my_ht!
                for (uint32_t i = 0u; i < sh_nu; ++i) {
                    const uint32_t b4 = u_tmask[i];
                    uint32_t h = ((b4 * 2654435761u) >> MY_HT_SH) & MY_HT_MASK;
                    uint32_t tm = 0u;
                    while (true) {
                        const uint16_t idx = my_ht[h];
                        if (idx == 0xFFFFu) break;
                        if (my_ub4[idx] == b4) {
                            tm = my_tmask[idx];
                            my_tmask[idx] = 0u; // mark consumed in shared phase
                            break;
                        }
                        h = (h + 1u) & MY_HT_MASK;
                    }
                    u_tmask[i] = tm;
                }

                sh_ch_cnt  = (sh_nu + BLKS_CH - 1u) / BLKS_CH;
                sh_pad_end = sh_ch_cnt * BLKS_CH;
                for (uint32_t i = sh_nu; i < sh_pad_end; ++i) u_tmask[i] = 0u;
            }

            // Step 3C: Append all remaining stream-local (divergent or refcnt==1) blocks!
            for (uint32_t k = 0u; k < my_nu; ++k) {
                const uint32_t tm = my_tmask[k];
                if (tm != 0u) {
                    const uint32_t b4 = my_ub4[k];
                    phys_b4[sh_pad_end + div_nu] = (my_pt[b4 >> 8] << 8) | (b4 & 255u);
                    u_tmask[sh_pad_end + div_nu] = tm;
                    div_nu++;
                }
            }
            if (div_nu > 32u && div_nu <= MAX_U_ALL && (div_nu * 4u <= G_M * R_PER_STR * BI_PAGE)) {
                sort_by_page_pair(
                    phys_b4 + sh_pad_end,
                    u_tmask + sh_pad_end,
                    div_nu,
                    u_ht,
                    u_b4_all,
                    reinterpret_cast<uint32_t*>(p_bi)
                );
            }
            div_ch_cnt = (div_nu + BLKS_CH - 1u) / BLKS_CH;
        }

        uint32_t ch_cnt = sh_ch_cnt + div_ch_cnt;
        if (ch_cnt == 0u) {
            // Keep all P_CORES active in tree merge (identical to SDPA_V2_FAST)
            div_ch_cnt = 1u;
            ch_cnt = 1u;
        }
        const uint32_t n_act_p = P_CORES;

        zero64_l1(u_base + OFF_ZERO64);
        volatile tt_l1_ptr uint32_t* one_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(u_base + OFF_ONE);
        one_ptr[0] = 1u;

#ifdef SDPA_V2_OPT2
        uint32_t unm_bits[12];
        for (uint32_t i = 0u; i < 12u; ++i) unm_bits[i] = 0u;
        constexpr uint32_t QT_MASK = (R_PER_QT == 4u) ? 0xFFFFu : ((1u << (R_PER_QT * 4u)) - 1u);
        for (uint32_t ch = 0u; ch < ch_cnt; ++ch) {
            const bool is_sh = (ch < sh_ch_cnt);
            const uint32_t ch_b0  = ch * BLKS_CH;
            const uint32_t sec_end = is_sh ? sh_nu : (sh_pad_end + div_nu);
            if (ch_b0 + BLKS_CH <= sec_end) {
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
        hdr[2] = sh_nu;
        hdr[3] = sh_ch_cnt;
        hdr[4] = div_nu;
        hdr[5] = div_ch_cnt;
#ifdef SDPA_V2_OPT2
        for (uint32_t i = 0u; i < 12u; ++i) hdr[6u + i] = unm_bits[i];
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

        // =========================================================================
        // DM0 K Streaming: Phase 1 (Shared Cross-Stream Multicast) + Phase 2 (Local)
        // =========================================================================
        const uint32_t p_tmp0      = get_write_ptr(cb_tmp_k);
        const uint32_t p_tmp1      = p_tmp0 + 16u * TB8;
        const uint32_t zero64_k    = u_base + OFF_ZERO64;
        const uint32_t one_l1_k    = u_base + OFF_ONE;
        const uint64_t loc_base_k  = get_noc_addr(my_x[noc_index], my_y[noc_index], 0u);
        const uint64_t loc_fence_k = get_noc_addr(my_x[noc_index], my_y[noc_index], zero64_k);

        volatile tt_l1_ptr uint32_t* sem_k_rdy[2] = {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SH_K_RDY0)),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SH_K_RDY1)),
        };
        volatile tt_l1_ptr uint32_t* sem_k_ack[2] = {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SH_K_ACK0)),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SH_K_ACK1)),
        };
        const uint32_t sem_k_rdy_id[2] = {SEM_SH_K_RDY0, SEM_SH_K_RDY1};
        const uint32_t sem_k_ack_id[2] = {SEM_SH_K_ACK0, SEM_SH_K_ACK1};

        if (sh_ch_cnt > 0u) {
            // Prefetch pair 0 of THIS core's first owned shared chunk (ch = g_id) in background!
            uint32_t my_pref_nv = 0u;
            if (g_id < sh_ch_cnt) {
                const uint32_t b0 = g_id * BLKS_CH;
                my_pref_nv = (b0 < sh_nu) ? ((sh_nu - b0 < 16u) ? (sh_nu - b0) : 16u) : 0u;
                for (uint32_t s = 0u; s < my_pref_nv; ++s) {
                    noc_async_read(ksT.get_noc_addr(phys_b4[b0 + s]), p_tmp0 + s * TB8, TB8);
                }
            }

            uint32_t ldr = 0u;
            for (uint32_t ch = 0u; ch < sh_ch_cnt; ++ch) {
                const uint32_t slot = ch & 1u;
                if (g_id == ldr) {
                    ck.reserve_back(CH_TILES);
                    const uint32_t k_dst = ck.get_write_ptr();
                    const uint32_t b_ch0 = ch * BLKS_CH;
                    const uint32_t next_owned = ch + G_M;
                    noc_async_write_one_packet_set_state<true>(loc_base_k, 64u);

                    uint32_t cur_nv = my_pref_nv;
                    for (uint32_t kp = 0u; kp < PAIRS_CH; ++kp) {
                        const uint32_t cur_tmp = (kp & 1u) ? p_tmp1 : p_tmp0;
                        const uint32_t nxt_tmp = (kp & 1u) ? p_tmp0 : p_tmp1;
                        noc_async_read_barrier();
                        invalidate_l1_cache();

                        uint32_t nxt_nv = 0u;
                        if (kp + 1u < PAIRS_CH) {
                            const uint32_t nxt_b0 = b_ch0 + ((kp + 1u) << 4);
                            nxt_nv = (nxt_b0 < sh_nu) ? ((sh_nu - nxt_b0 < 16u) ? (sh_nu - nxt_b0) : 16u) : 0u;
                            for (uint32_t s = 0u; s < nxt_nv; ++s) {
                                noc_async_read(ksT.get_noc_addr(phys_b4[nxt_b0 + s]), nxt_tmp + s * TB8, TB8);
                            }
                        } else if constexpr (PAIRS_CH > 1u) {
                            if (next_owned < sh_ch_cnt) {
                                // cur_tmp is p_tmp1, so p_tmp0 is free -> prefetch next owned chunk!
                                const uint32_t nxt_b0 = next_owned * BLKS_CH;
                                nxt_nv = (nxt_b0 < sh_nu) ? ((sh_nu - nxt_b0 < 16u) ? (sh_nu - nxt_b0) : 16u) : 0u;
                                for (uint32_t s = 0u; s < nxt_nv; ++s) {
                                    noc_async_read(ksT.get_noc_addr(phys_b4[nxt_b0 + s]), p_tmp0 + s * TB8, TB8);
                                }
                                my_pref_nv = nxt_nv;
                            }
                        }

                        const uint32_t kt0_out = k_dst + (kp * 2u) * 8u * TB8;
                        const uint32_t nv0 = (cur_nv < 8u) ? cur_nv : 8u;
                        for (uint32_t s = 0u; s < nv0; ++s) unpack_blk4_slot_dma_t<true>(kt0_out, cur_tmp + s * TB8, s);
                        for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot_dma_t<true>(kt0_out, zero64_k, s);

                        const uint32_t kt1_out = kt0_out + 8u * TB8;
                        const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                        for (uint32_t s = 0u; s < nv1; ++s) unpack_blk4_slot_dma_t<true>(kt1_out, cur_tmp + (8u + s) * TB8, s);
                        for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot_dma_t<true>(kt1_out, zero64_k, s);
                        noc_async_posted_writes_flushed();
                        cur_nv = nxt_nv;
                    }
                    if constexpr (PAIRS_CH == 1u) {
                        if (next_owned < sh_ch_cnt) {
                            const uint32_t nxt_b0 = next_owned * BLKS_CH;
                            my_pref_nv = (nxt_b0 < sh_nu) ? ((sh_nu - nxt_b0 < 16u) ? (sh_nu - nxt_b0) : 16u) : 0u;
                            for (uint32_t s = 0u; s < my_pref_nv; ++s) {
                                noc_async_read(ksT.get_noc_addr(phys_b4[nxt_b0 + s]), p_tmp0 + s * TB8, TB8);
                            }
                        }
                    }
                    // 1 non-posted local fence write guarantees all 32 K tiles landed in L1 before mcast!
                    noc_async_write(zero64_k, loc_fence_k, 64u);
                    noc_async_write_barrier();

                    // Wait for all G_M-1 siblings to reserve this exact cb_k slot, then hardware mcast!
                    noc_semaphore_wait(sem_k_ack[slot], G_M - 1u);
                    noc_semaphore_set(sem_k_ack[slot], 0u);
                    noc_async_write_multicast(
                        k_dst,
                        get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, k_dst),
                        CH_BYTES,
                        G_M - 1u,
                        false
                    );
                    noc_async_write_barrier();
                    noc_semaphore_set_multicast(
                        one_l1_k,
                        get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, get_semaphore(sem_k_rdy_id[slot])),
                        G_M - 1u,
                        false
                    );
                    noc_async_write_barrier();
                    asm volatile("fence" ::: "memory");
                    ck.push_back(CH_TILES);
                } else {
                    ck.reserve_back(CH_TILES);
                    noc_semaphore_inc(get_noc_addr(gx[ldr], gy[ldr], get_semaphore(sem_k_ack_id[slot])), 1u);
                    noc_semaphore_wait(sem_k_rdy[slot], 1u);
                    noc_semaphore_set(sem_k_rdy[slot], 0u);
                    asm volatile("fence" ::: "memory");
                    ck.push_back(CH_TILES);
                }
                ldr++;
                if (ldr == G_M) ldr = 0u;
            }
            noc_async_atomic_barrier();
        }

        // Phase 2: Stream-local divergent K chunks (exact posted-DMA double-buffered loop)
        if (div_ch_cnt > 0u) {
            noc_async_write_one_packet_set_state<true>(loc_base_k, 64u);
            const uint32_t total_pairs = div_ch_cnt * PAIRS_CH;
            const uint32_t b_base0     = sh_pad_end;
            const uint32_t b_end       = sh_pad_end + div_nu;
            uint32_t cur_nv = (b_base0 < b_end) ? ((b_end - b_base0 < 16u) ? (b_end - b_base0) : 16u) : 0u;
            for (uint32_t s = 0u; s < cur_nv; ++s) {
                noc_async_read(ksT.get_noc_addr(phys_b4[b_base0 + s]), p_tmp0 + s * TB8, TB8);
            }
            for (uint32_t dch = 0u; dch < div_ch_cnt; ++dch) {
                ck.reserve_back(CH_TILES);
                const uint32_t k_dst = ck.get_write_ptr();
                for (uint32_t kp = 0u; kp < PAIRS_CH; ++kp) {
                    const uint32_t pair_abs = dch * PAIRS_CH + kp;
                    const uint32_t cur_tmp  = (pair_abs & 1u) ? p_tmp1 : p_tmp0;
                    const uint32_t nxt_tmp  = (pair_abs & 1u) ? p_tmp0 : p_tmp1;
                    noc_async_read_barrier();
                    invalidate_l1_cache();

                    uint32_t nxt_nv = 0u;
                    const uint32_t p_nxt = pair_abs + 1u;
                    if (p_nxt < total_pairs) {
                        const uint32_t nxt_idx0 = b_base0 + (p_nxt << 4);
                        nxt_nv = (nxt_idx0 < b_end) ? ((b_end - nxt_idx0 < 16u) ? (b_end - nxt_idx0) : 16u) : 0u;
                        for (uint32_t s = 0u; s < nxt_nv; ++s) {
                            noc_async_read(ksT.get_noc_addr(phys_b4[nxt_idx0 + s]), nxt_tmp + s * TB8, TB8);
                        }
                    }

                    const uint32_t kt0_out = k_dst + (kp * 2u) * 8u * TB8;
                    const uint32_t nv0 = (cur_nv < 8u) ? cur_nv : 8u;
                    for (uint32_t s = 0u; s < nv0; ++s) unpack_blk4_slot_dma_t<true>(kt0_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot_dma_t<true>(kt0_out, zero64_k, s);

                    const uint32_t kt1_out = kt0_out + 8u * TB8;
                    const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                    for (uint32_t s = 0u; s < nv1; ++s) unpack_blk4_slot_dma_t<true>(kt1_out, cur_tmp + (8u + s) * TB8, s);
                    for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot_dma_t<true>(kt1_out, zero64_k, s);
                    noc_async_posted_writes_flushed();
                    cur_nv = nxt_nv;
                }
                noc_async_write(zero64_k, loc_fence_k, 64u);
                noc_async_write_barrier();
                if (dch + 1u < div_ch_cnt) noc_async_write_one_packet_set_state<true>(loc_base_k, 64u);
                asm volatile("fence" ::: "memory");
                ck.push_back(CH_TILES);
            }
        }
    } else {
        // =========================================================================
        // DM1 (BRISC, NOC_1): Q read -> Shared V Multicast + Per-Stream Masks ->
        //                     Divergent V + Masks -> Root G -> Tree Reduce -> o_mt!
        // =========================================================================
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

        czero.reserve_back(1);
        uint32_t* z32 = reinterpret_cast<uint32_t*>(czero.get_write_ptr());
        for (uint32_t i = 0u; i < TB16 / 4u; ++i) z32[i] = 0u;

        cq.reserve_back(SQ_T * 8u);
        const uint32_t q_l1 = cq.get_write_ptr();
        uint32_t* q32 = reinterpret_cast<uint32_t*>(q_l1);
        for (uint32_t i = 0u; i < (SQ_T * 8u * TB16) / 4u; ++i) q32[i] = 0u;

        for (uint32_t h = 0u; h < NH; ++h) {
            const uint32_t pg_base = (h * MT_TILES + mt) * 8u;
            for (uint32_t d = 0u; d < 8u; ++d) {
                const uint32_t d0 = p_tmp + ((h * 8u + d) * 2u + 0u) * strip_b;
                const uint32_t d1 = p_tmp + ((h * 8u + d) * 2u + 1u) * strip_b;
                noc_async_read(qT.get_noc_addr(pg_base + d, face_off0), d0, strip_b);
                noc_async_read(qT.get_noc_addr(pg_base + d, face_off1), d1, strip_b);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        unpack_tiled_strips_to_q<R_PER_STR, NH>(q_l1, p_tmp, strip_b);

        const uint32_t mask_base = get_write_ptr(cb_mask);
        constexpr uint32_t N_MASK_SLOTS = 2u * SQ_T * K_CHUNK_T;
        uint8_t row_state[64];
        for (uint32_t i = 0u; i < N_MASK_SLOTS * 4u; ++i) row_state[i] = 0u;
        {
            uint32_t* m32 = reinterpret_cast<uint32_t*>(mask_base);
            constexpr uint32_t MASK_WORDS = (N_MASK_SLOTS * TB16) / 4u;
#pragma GCC unroll 8
            for (uint32_t i = 0u; i < MASK_WORDS; ++i) m32[i] = 0u;
        }

        // Wait for DM0's shared + divergent table
        cublk.wait_front(1);
        invalidate_l1_cache();
        const uint32_t u_base     = cublk.get_read_ptr();
        const uint32_t* hdr       = reinterpret_cast<const uint32_t*>(u_base + OFF_HDR);
        const uint32_t ch_cnt     = hdr[0];
        const uint32_t n_act_p    = hdr[1];
        const uint32_t sh_nu      = hdr[2];
        const uint32_t sh_ch_cnt  = hdr[3];
        const uint32_t div_nu     = hdr[4];
        const uint32_t div_ch_cnt = hdr[5];
        const uint32_t sh_pad_end = sh_ch_cnt * BLKS_CH;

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
        for (uint32_t i = 0u; i < 12u; ++i) unm_bits[i] = hdr[6u + i];
        auto emit_chunk_masks = [&](uint32_t ch, uint32_t ch_b0, uint32_t sec_end) {
            for (uint32_t qt = 0u; qt < SQ_T; ++qt) {
                const uint32_t bidx = ch * SQ_T + qt;
                const bool unm = (bidx < 384u) && (((unm_bits[bidx >> 5] >> (bidx & 31u)) & 1u) != 0u);
                if (!unm) {
                    cmask.reserve_back(K_CHUNK_T);
                    const uint32_t m_dst = cmask.get_write_ptr();
                    for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) {
                        const uint32_t idx0 = ch_b0 + kt * 8u;
                        const uint32_t nv   = (idx0 < sec_end) ? ((sec_end - idx0 < 8u) ? (sec_end - idx0) : 8u) : 0u;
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
        auto emit_chunk_masks = [&](uint32_t /*ch*/, uint32_t ch_b0, uint32_t sec_end) {
            cmask.reserve_back(SQ_T * K_CHUNK_T);
            const uint32_t m_dst = cmask.get_write_ptr();
            for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) {
                const uint32_t idx0 = ch_b0 + kt * 8u;
                const uint32_t nv   = (idx0 < sec_end) ? ((sec_end - idx0 < 8u) ? (sec_end - idx0) : 8u) : 0u;
                for (uint32_t qt = 0u; qt < SQ_T; ++qt) {
                    build_mask_tile_r2fast<R_PER_QT, NH>(
                        m_dst + (qt * K_CHUNK_T + kt) * TB16, mask_base, row_state, u_tmask + idx0, qt, nv
                    );
                }
            }
            asm volatile("fence" ::: "memory");
            cmask.push_back(SQ_T * K_CHUNK_T);
        };
#endif

        const uint32_t p_tmp0      = p_tmp;
        const uint32_t p_tmp1      = p_tmp + 16u * TB8;
        const uint32_t zero64_v    = u_base + OFF_ZERO64;
        const uint32_t one_l1_v    = u_base + OFF_ONE;
        const uint64_t loc_base_v  = get_noc_addr(my_x[noc_index], my_y[noc_index], 0u);
        const uint64_t loc_fence_v = get_noc_addr(my_x[noc_index], my_y[noc_index], zero64_v);

        volatile tt_l1_ptr uint32_t* sem_v_rdy[2] = {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SH_V_RDY0)),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SH_V_RDY1)),
        };
        volatile tt_l1_ptr uint32_t* sem_v_ack[2] = {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SH_V_ACK0)),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SH_V_ACK1)),
        };
        const uint32_t sem_v_rdy_id[2] = {SEM_SH_V_RDY0, SEM_SH_V_RDY1};
        const uint32_t sem_v_ack_id[2] = {SEM_SH_V_ACK0, SEM_SH_V_ACK1};

        // Phase 1: Shared V Multicast + Independent Per-Stream Mask Generation
        if (sh_ch_cnt > 0u) {
            uint32_t my_pref_nv = 0u;
            if (g_id < sh_ch_cnt) {
                const uint32_t b0 = g_id * BLKS_CH;
                my_pref_nv = (b0 < sh_nu) ? ((sh_nu - b0 < 16u) ? (sh_nu - b0) : 16u) : 0u;
                for (uint32_t s = 0u; s < my_pref_nv; ++s) {
                    noc_async_read(vsT.get_noc_addr(phys_b4[b0 + s]), p_tmp0 + s * TB8, TB8);
                }
            }

            uint32_t ldr = 0u;
            for (uint32_t ch = 0u; ch < sh_ch_cnt; ++ch) {
                const uint32_t slot  = ch & 1u;
                const uint32_t b_ch0 = ch * BLKS_CH;
                if (g_id == ldr) {
                    // Build own mask overlapped while DRAM read of p_tmp0 finishes!
                    emit_chunk_masks(ch, b_ch0, sh_nu);
                    cv.reserve_back(CH_TILES);
                    const uint32_t v_dst = cv.get_write_ptr();
                    const uint32_t next_owned = ch + G_M;
                    noc_async_write_one_packet_set_state<true>(loc_base_v, 64u);

                    uint32_t cur_nv = my_pref_nv;
                    for (uint32_t kp = 0u; kp < PAIRS_CH; ++kp) {
                        const uint32_t cur_tmp = (kp & 1u) ? p_tmp1 : p_tmp0;
                        const uint32_t nxt_tmp = (kp & 1u) ? p_tmp0 : p_tmp1;
                        noc_async_read_barrier();
                        invalidate_l1_cache();

                        uint32_t nxt_nv = 0u;
                        if (kp + 1u < PAIRS_CH) {
                            const uint32_t nxt_b0 = b_ch0 + ((kp + 1u) << 4);
                            nxt_nv = (nxt_b0 < sh_nu) ? ((sh_nu - nxt_b0 < 16u) ? (sh_nu - nxt_b0) : 16u) : 0u;
                            for (uint32_t s = 0u; s < nxt_nv; ++s) {
                                noc_async_read(vsT.get_noc_addr(phys_b4[nxt_b0 + s]), nxt_tmp + s * TB8, TB8);
                            }
                        } else if constexpr (PAIRS_CH > 1u) {
                            if (next_owned < sh_ch_cnt) {
                                const uint32_t nxt_b0 = next_owned * BLKS_CH;
                                nxt_nv = (nxt_b0 < sh_nu) ? ((sh_nu - nxt_b0 < 16u) ? (sh_nu - nxt_b0) : 16u) : 0u;
                                for (uint32_t s = 0u; s < nxt_nv; ++s) {
                                    noc_async_read(vsT.get_noc_addr(phys_b4[nxt_b0 + s]), p_tmp0 + s * TB8, TB8);
                                }
                                my_pref_nv = nxt_nv;
                            }
                        }

                        const uint32_t kt0_out = v_dst + (kp * 2u) * 8u * TB8;
                        const uint32_t nv0 = (cur_nv < 8u) ? cur_nv : 8u;
                        for (uint32_t s = 0u; s < nv0; ++s) unpack_blk4_slot_dma_t<true>(kt0_out, cur_tmp + s * TB8, s);
                        for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot_dma_t<true>(kt0_out, zero64_v, s);

                        const uint32_t kt1_out = kt0_out + 8u * TB8;
                        const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                        for (uint32_t s = 0u; s < nv1; ++s) unpack_blk4_slot_dma_t<true>(kt1_out, cur_tmp + (8u + s) * TB8, s);
                        for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot_dma_t<true>(kt1_out, zero64_v, s);
                        noc_async_posted_writes_flushed();
                        cur_nv = nxt_nv;
                    }
                    if constexpr (PAIRS_CH == 1u) {
                        if (next_owned < sh_ch_cnt) {
                            const uint32_t nxt_b0 = next_owned * BLKS_CH;
                            my_pref_nv = (nxt_b0 < sh_nu) ? ((sh_nu - nxt_b0 < 16u) ? (sh_nu - nxt_b0) : 16u) : 0u;
                            for (uint32_t s = 0u; s < my_pref_nv; ++s) {
                                noc_async_read(vsT.get_noc_addr(phys_b4[nxt_b0 + s]), p_tmp0 + s * TB8, TB8);
                            }
                        }
                    }
                    noc_async_write(zero64_v, loc_fence_v, 64u);
                    noc_async_write_barrier();

                    noc_semaphore_wait(sem_v_ack[slot], G_M - 1u);
                    noc_semaphore_set(sem_v_ack[slot], 0u);
                    noc_async_write_multicast(
                        v_dst,
                        get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, v_dst),
                        CH_BYTES,
                        G_M - 1u,
                        false
                    );
                    noc_async_write_barrier();
                    noc_semaphore_set_multicast(
                        one_l1_v,
                        get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, get_semaphore(sem_v_rdy_id[slot])),
                        G_M - 1u,
                        false
                    );
                    noc_async_write_barrier();
                    asm volatile("fence" ::: "memory");
                    cv.push_back(CH_TILES);
                } else {
                    cv.reserve_back(CH_TILES);
                    noc_semaphore_inc(get_noc_addr(gx[ldr], gy[ldr], get_semaphore(sem_v_ack_id[slot])), 1u);
                    // Build own mask overlapped while waiting for leader's V multicast!
                    emit_chunk_masks(ch, b_ch0, sh_nu);
                    noc_semaphore_wait(sem_v_rdy[slot], 1u);
                    noc_semaphore_set(sem_v_rdy[slot], 0u);
                    asm volatile("fence" ::: "memory");
                    cv.push_back(CH_TILES);
                }
                ldr++;
                if (ldr == G_M) ldr = 0u;
            }
            noc_async_atomic_barrier();
        }

        // Phase 2: Stream-local divergent V + Masks
        if (div_ch_cnt > 0u) {
            noc_async_write_one_packet_set_state<true>(loc_base_v, 64u);
            const uint32_t total_pairs = div_ch_cnt * PAIRS_CH;
            const uint32_t b_base0     = sh_pad_end;
            const uint32_t b_end       = sh_pad_end + div_nu;
            uint32_t cur_nv = (b_base0 < b_end) ? ((b_end - b_base0 < 16u) ? (b_end - b_base0) : 16u) : 0u;
            for (uint32_t s = 0u; s < cur_nv; ++s) {
                noc_async_read(vsT.get_noc_addr(phys_b4[b_base0 + s]), p_tmp0 + s * TB8, TB8);
            }
            for (uint32_t dch = 0u; dch < div_ch_cnt; ++dch) {
                const uint32_t ch    = sh_ch_cnt + dch;
                const uint32_t ch_b0 = sh_pad_end + dch * BLKS_CH;
                if (dch == 0u) {
                    emit_chunk_masks(ch, ch_b0, b_end);
                }
                uint32_t v_dst = 0u;
                for (uint32_t kp = 0u; kp < PAIRS_CH; ++kp) {
                    const uint32_t pair_abs = dch * PAIRS_CH + kp;
                    const uint32_t cur_tmp  = (pair_abs & 1u) ? p_tmp1 : p_tmp0;
                    const uint32_t nxt_tmp  = (pair_abs & 1u) ? p_tmp0 : p_tmp1;
                    noc_async_read_barrier();
                    invalidate_l1_cache();

                    uint32_t nxt_nv = 0u;
                    const uint32_t p_nxt = pair_abs + 1u;
                    if (p_nxt < total_pairs) {
                        const uint32_t nxt_idx0 = b_base0 + (p_nxt << 4);
                        nxt_nv = (nxt_idx0 < b_end) ? ((b_end - nxt_idx0 < 16u) ? (b_end - nxt_idx0) : 16u) : 0u;
                        for (uint32_t s = 0u; s < nxt_nv; ++s) {
                            noc_async_read(vsT.get_noc_addr(phys_b4[nxt_idx0 + s]), nxt_tmp + s * TB8, TB8);
                        }
                    }

                    if (dch > 0u && kp == 0u) {
                        emit_chunk_masks(ch, ch_b0, b_end);
                    }
                    if (kp == 0u) {
                        cv.reserve_back(CH_TILES);
                        v_dst = cv.get_write_ptr();
                    }

                    const uint32_t kt0_out = v_dst + (kp * 2u) * 8u * TB8;
                    const uint32_t nv0 = (cur_nv < 8u) ? cur_nv : 8u;
                    for (uint32_t s = 0u; s < nv0; ++s) unpack_blk4_slot_dma_t<true>(kt0_out, cur_tmp + s * TB8, s);
                    for (uint32_t s = nv0; s < 8u; ++s) zero_blk4_slot_dma_t<true>(kt0_out, zero64_v, s);

                    const uint32_t kt1_out = kt0_out + 8u * TB8;
                    const uint32_t nv1 = (cur_nv > 8u) ? (cur_nv - 8u) : 0u;
                    for (uint32_t s = 0u; s < nv1; ++s) unpack_blk4_slot_dma_t<true>(kt1_out, cur_tmp + (8u + s) * TB8, s);
                    for (uint32_t s = nv1; s < 8u; ++s) zero_blk4_slot_dma_t<true>(kt1_out, zero64_v, s);
                    noc_async_posted_writes_flushed();
                    cur_nv = nxt_nv;
                }
                noc_async_write(zero64_v, loc_fence_v, 64u);
                noc_async_write_barrier();
                if (dch + 1u < div_ch_cnt) noc_async_write_one_packet_set_state<true>(loc_base_v, 64u);
                asm volatile("fence" ::: "memory");
                cv.push_back(CH_TILES);
            }
        }
        cublk.pop_front(1);

        // Root (p_id == 0): prefetch gate G straight from qkv into freed cb_q BEFORE tree reduction!
        if (p_id == 0u) {
            cq.reserve_back(SQ_T * 8u);
            const uint32_t g_l1 = cq.get_write_ptr();
            const uint32_t qkv_g0 = mt * SRC_XT + BASE_G;
            for (uint32_t h = 0u; h < NH; ++h) {
                for (uint32_t d = 0u; d < 8u; ++d) {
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

        // Race-free 2-semaphore binary tree reduction across active P_CORES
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

        // Root core (p_id == 0): write fused O_final = (O * inv_l) * sigmoid(G) directly to o_mt
        ctx.wait_front(SQ_T * 8u);
        invalidate_l1_cache();
        const uint32_t o_l1 = ctx.get_read_ptr();

        for (uint32_t h = 0u; h < NH; ++h) {
            for (uint32_t d = 0u; d < 8u; ++d) {
                const uint32_t d0 = p_tmp + ((h * 8u + d) * 2u + 0u) * strip_b;
                const uint32_t d1 = p_tmp + ((h * 8u + d) * 2u + 1u) * strip_b;
                for (uint32_t r = 0u; r < R_PER_STR; ++r) {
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
        for (uint32_t h = 0u; h < NH; ++h) {
            for (uint32_t d = 0u; d < 8u; ++d) {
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
