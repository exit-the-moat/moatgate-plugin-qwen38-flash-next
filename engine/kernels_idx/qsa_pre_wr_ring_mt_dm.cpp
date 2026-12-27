// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_pre_wr_ring_mt_dm.cpp: R2-2c Single-Dispatch Fused pre_tiled + kv_write_mt + ring_pack_mt!
//   Eliminates 24 kernel launches/step (2/layer x 12L) AND eliminates k_all, v_all, ki_all DRAM round-trips!
//   Core packing on 110 cores (NKV=1, HD=256, M % 32 == 0, M <= 256):
//     MODE 0 (Q cores, MT*NH):          DM0 reads qkv/wq/cos/sin/ones -> Compute -> DM1 writes q_tiled.
//     MODE 1 (QI cores, MT*4):          DM0 reads qkv/wiq/cos/sin/ones -> Compute -> DM1 writes qi_all.
//     MODE 2 (K + K-write cores, MT):   DM0 reads qkv/wk/cos/sin/ones -> Compute (RMSNorm+RoPE->bf8) ->
//                                       DM1 directly patches all (32/R) streams of mt into kv_store.k!
//     MODE 3 (V-write only, B cores):   DM0 reads V directly from qkv -> Compute (bf16->bf8) ->
//                                       DM1 patches stream b into kv_store.v! (Used when free >= 2*B, e.g. R=4.)
//     MODE 4 (Ring-pack only, B cores): DM0 reads KI directly from qkv -> ring/mean4/RMSNorm/RoPE64/bf8-patch!
//     MODE 5 (V-write + Ring-pack):     DM0 reads V from qkv -> Compute (bf16->bf8) -> DM0 patches kv_store.v
//                                       for n_b streams in mt; SIMULTANEOUSLY DM1 reads KI from qkv and runs
//                                       ring_pack on NOC_1 for the same n_b streams! (Used @ R=8 B=32: 16 cores!)
//
// All output bytes (q_tiled, qi_all, kv_store.k, kv_store.v, ring_all, idx_store.k_pages) are 100% bit-exact
// with the unfused 3-op pipeline (pre_tiled + kv_write_mt + ring_pack_mt).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_x       = 0u;
constexpr uint32_t cb_w       = 1u;
constexpr uint32_t cb_cs      = 2u;
constexpr uint32_t cb_ones    = 3u;
constexpr uint32_t cb_wr_work = 4u;
constexpr uint32_t cb_wr_pt   = 5u;
constexpr uint32_t cb_rg_work = 6u;
constexpr uint32_t cb_rg_pt   = 7u;
constexpr uint32_t cb_out     = 16u;
constexpr uint32_t cb_pk      = 17u;

constexpr uint32_t DHT      = 8u;
constexpr uint32_t TB8      = 1088u;
constexpr uint32_t TB16     = 2048u;
constexpr uint32_t ROW_B    = 256u;
constexpr uint32_t PB_K     = 4352u;
constexpr uint32_t SLOT_STR = 1152u;

FORCE_INLINE float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = static_cast<uint32_t>(b) << 16;
    return v.f;
}

FORCE_INLINE uint16_t f32_to_bf16_rne(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    uint32_t u = v.u;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

FORCE_INLINE float fast_rsqrtf(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u = 0x5F3759DFu - (v.u >> 1);
    float y = v.f;
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

static __attribute__((noinline)) void patch_bf8_page_row(uint8_t* page, uint32_t jr, const uint16_t* row_bf16) {
    constexpr uint32_t TB = 1088u;
    const uint32_t f_row = (jr >> 4) << 1;
    const uint32_t lr    = jr & 15u;
    for (uint32_t t = 0; t < 4u; t++) {
        uint8_t* tile = page + t * TB;
        uint8_t* exps = tile;
        uint8_t* mans = tile + 64u;
        const uint32_t c_tile = t * 32u;
        for (uint32_t fc = 0; fc < 2u; fc++) {
            const uint32_t f = f_row | fc;
            const uint16_t* src = row_bf16 + c_tile + fc * 16u;
            uint32_t max_e = 0u;
            for (uint32_t lc = 0; lc < 16u; lc++) {
                const uint16_t b = src[lc];
                if ((b & 0x7FFFu) != 0u) {
                    const uint32_t e = (b >> 7) & 0xFFu;
                    if (e > max_e) max_e = e;
                }
            }
            exps[f * 16u + lr] = static_cast<uint8_t>(max_e);
            uint8_t* mrow = mans + f * 256u + lr * 16u;
            if (max_e == 0u) {
                for (uint32_t lc = 0; lc < 16u; lc++) mrow[lc] = 0u;
                continue;
            }
            for (uint32_t lc = 0; lc < 16u; lc++) {
                const uint16_t b = src[lc];
                if ((b & 0x7FFFu) == 0u) {
                    mrow[lc] = 0u;
                    continue;
                }
                const uint32_t e = (b >> 7) & 0xFFu;
                const uint32_t diff = max_e - e;
                if (diff >= 7u) {
                    mrow[lc] = 0u;
                    continue;
                }
                const uint32_t sig = 0x80u | (b & 0x7Fu);
                const uint32_t sh = diff + 1u;
                uint32_t mag = (sig + (1u << (sh - 1u))) >> sh;
                if (mag > 0x7Fu) mag = 0x7Fu;
                mrow[lc] = (mag == 0u) ? 0u : static_cast<uint8_t>(((b >> 8) & 0x80u) | mag);
            }
        }
    }
}

template <uint32_t R_PER_STR, uint32_t NB_MAX_4, uint32_t PT_BYTES, uint32_t POS_BYTES,
          typename PosAcc, typename KvAcc, typename PtAcc>
FORCE_INLINE void patch_kv_blk4_streams(
    const PosAcc& ps_acc,
    const KvAcc& st_acc,
    const PtAcc& pt_acc,
    uint32_t b0_str,
    uint32_t n_b
) {
    constexpr uint32_t MAX_BLK = (R_PER_STR <= 1u) ? 1u : ((R_PER_STR <= 4u) ? 2u : 3u);

    const uint32_t p_work = get_write_ptr(cb_wr_work);
    const uint32_t p_pos  = p_work;
    const uint32_t p_dst  = p_work + POS_BYTES;
    const uint32_t p_pt   = get_write_ptr(cb_wr_pt);

    // 1) Read pos_all + all n_b stream page tables in ONE DRAM barrier (overlaps with Compute!)
    noc_async_read(ps_acc.get_noc_addr(0), p_pos, POS_BYTES);
    for (uint32_t s = 0u; s < n_b; ++s) {
        noc_async_read(pt_acc.get_noc_addr(b0_str + s), p_pt + s * PT_BYTES, PT_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint32_t* pos_all = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pos);

    // 2) Read ONLY partial-head existing blk4 records (bi == 0 && (p0 & 3) != 0); blocks starting at sr==0 are zeroed!
    bool any_rd = false;
    for (uint32_t s = 0u; s < n_b; ++s) {
        const uint32_t b  = b0_str + s;
        const uint32_t r0 = b * R_PER_STR;
        const uint32_t p0 = pos_all[r0];
        if ((p0 & 3u) != 0u) {
            const uint32_t blk0 = p0 >> 2;
            if (blk0 < NB_MAX_4) {
                const volatile tt_l1_ptr uint32_t* pt_ptr =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pt + s * PT_BYTES);
                const uint32_t phys_b4 = (pt_ptr[blk0 >> 8] << 8) | (blk0 & 255u);
                if (phys_b4 < NB_MAX_4) {
                    const uint32_t dst_slot = p_dst + (s * MAX_BLK) * SLOT_STR;
                    noc_async_read(st_acc.get_noc_addr(phys_b4), dst_slot, TB8);
                    any_rd = true;
                }
            }
        }
    }
    if (any_rd) noc_async_read_barrier();

    // 3) Wait for packed bfloat8_b tiles in cb_pk (already in L1!)
    cb_wait_front(cb_pk, DHT);
    const uint32_t p_src = get_read_ptr(cb_pk);
    invalidate_l1_cache();

    // 4) Patch all n_b streams in L1
    for (uint32_t s = 0u; s < n_b; ++s) {
        const uint32_t b     = b0_str + s;
        const uint32_t r0    = b * R_PER_STR;
        const uint32_t p0    = pos_all[r0];
        const uint32_t blk0  = p0 >> 2;
        const uint32_t s_dst = p_dst + (s * MAX_BLK) * SLOT_STR;

        for (uint32_t r = 0u; r < R_PER_STR; ++r) {
            const uint32_t lr     = (r0 + r) & 31u;
            const uint32_t f_pair = (lr >> 4) << 1;
            const uint32_t lr_in  = lr & 15u;
            const uint32_t e0_off = f_pair * 16u + lr_in;
            const uint32_t e1_off = (f_pair + 1u) * 16u + lr_in;
            const uint32_t m0_off = 64u + f_pair * 256u + lr_in * 16u;
            const uint32_t m1_off = 64u + (f_pair + 1u) * 256u + lr_in * 16u;

            const uint32_t pr = p0 + r;
            const uint32_t b4 = pr >> 2;
            if (b4 >= NB_MAX_4) continue;
            const uint32_t bi = b4 - blk0;
            const uint32_t sr = pr & 3u;

            volatile tt_l1_ptr uint8_t* dst_b = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(s_dst + bi * SLOT_STR);
            if (sr == 0u) {
                volatile tt_l1_ptr uint32_t* dst_z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_dst + bi * SLOT_STR);
                for (uint32_t z = 0u; z < TB8 / 4u; ++z) dst_z[z] = 0u;
            }
            for (uint32_t d = 0u; d < DHT; ++d) {
                const volatile tt_l1_ptr uint8_t* src_b =
                    reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(p_src + d * TB8);
                dst_b[(d * 2u + 0u) * 4u + sr] = src_b[e0_off];
                dst_b[(d * 2u + 1u) * 4u + sr] = src_b[e1_off];

                const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_b + m0_off);
                const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_b + m1_off);
                volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_b + 64u + (d * 2u + 0u) * 64u + sr * 16u);
                volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_b + 64u + (d * 2u + 1u) * 64u + sr * 16u);
#pragma GCC unroll 4
                for (uint32_t k = 0u; k < 4u; ++k) {
                    d0[k] = s0[k];
                    d1[k] = s1[k];
                }
            }
        }
    }

    // 5) Write ALL patched blk4 records back to DRAM in ONE barrier!
    asm volatile("fence" ::: "memory");
    for (uint32_t s = 0u; s < n_b; ++s) {
        const uint32_t b     = b0_str + s;
        const uint32_t r0    = b * R_PER_STR;
        const uint32_t p0    = pos_all[r0];
        const uint32_t blk0  = p0 >> 2;
        const uint32_t b_end = (p0 + R_PER_STR - 1u) >> 2;
        const uint32_t n_blk = b_end - blk0 + 1u;
        const uint32_t s_dst = p_dst + (s * MAX_BLK) * SLOT_STR;
        const volatile tt_l1_ptr uint32_t* pt_ptr =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pt + s * PT_BYTES);
        for (uint32_t bi = 0u; bi < n_blk && bi < MAX_BLK; ++bi) {
            const uint32_t b4 = blk0 + bi;
            if (b4 < NB_MAX_4) {
                const uint32_t phys_b4 = (pt_ptr[b4 >> 8] << 8) | (b4 & 255u);
                if (phys_b4 < NB_MAX_4) {
                    noc_async_write(s_dst + bi * SLOT_STR, st_acc.get_noc_addr(phys_b4), TB8);
                }
            }
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_pk, DHT);
}

template <uint32_t R_PER_STR, uint32_t SRC_XT, uint32_t BASE_KI, uint32_t PT_BYTES, uint32_t POS_BYTES, uint32_t PK_OFF, uint32_t ACC_BASE>
FORCE_INLINE void run_ring_pack_streams(uint32_t mt, uint32_t b0_str, uint32_t n_b) {
    constexpr uint32_t RING_STRIDE = 4u + R_PER_STR;
    constexpr uint32_t PAGE_STRIDE = 4416u; // align64(4352)
    constexpr uint32_t STR_BUF_SZ  = 1024u + 2048u + 2048u; // ring(1024) + last_ki(2048) + bcs(2048) = 5120 B

    constexpr auto qkv_a  = TensorAccessorArgs<ACC_BASE>();
    constexpr auto ring_a = TensorAccessorArgs<qkv_a.next_compile_time_args_offset()>();
    constexpr auto ikn_a  = TensorAccessorArgs<ring_a.next_compile_time_args_offset()>();
    constexpr auto bcs_a  = TensorAccessorArgs<ikn_a.next_compile_time_args_offset()>();
    constexpr auto pos_a  = TensorAccessorArgs<bcs_a.next_compile_time_args_offset()>();
    constexpr auto kp_a   = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();
    constexpr auto pt_a   = TensorAccessorArgs<kp_a.next_compile_time_args_offset()>();

    const uint32_t qkv_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t ring_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t ikn_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t bcs_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t pos_addr  = get_common_arg_val<uint32_t>(4);
    const uint32_t kp_addr   = get_common_arg_val<uint32_t>(5);
    const uint32_t pt_addr   = get_common_arg_val<uint32_t>(6);

    const auto qkvT  = TensorAccessor(qkv_a,  qkv_addr,  TB16);
    const auto ringT = TensorAccessor(ring_a, ring_addr, ROW_B);
    const auto iknT  = TensorAccessor(ikn_a,  ikn_addr,  ROW_B);
    const auto bcsT  = TensorAccessor(bcs_a,  bcs_addr,  ROW_B);
    const auto posT  = TensorAccessor(pos_a,  pos_addr,  POS_BYTES);
    const auto kpT   = TensorAccessor(kp_a,   kp_addr,   PB_K);
    const auto ptT   = TensorAccessor(pt_a,   pt_addr,   PT_BYTES);

    CircularBuffer cwork(cb_rg_work), cpt(cb_rg_pt);
    cwork.reserve_back(1);
    cpt.reserve_back(1);
    const uint32_t base       = cwork.get_write_ptr();
    const uint32_t l1_ki      = base;
    const uint32_t l1_ikn     = l1_ki + 8192u;
    const uint32_t l1_pos     = l1_ikn + 256u;
    const uint32_t l1_page    = l1_pos + POS_BYTES;
    const uint32_t l1_streams = l1_page + PAGE_STRIDE;
    const uint32_t l1_pt_base = cpt.get_write_ptr();

    // Read KI directly from qkv[mt, BASE_KI + 0..3] ONCE + shared ikn/pos + per-stream ring/last_ki/bcs/pt!
    const uint32_t ki_pg0 = mt * SRC_XT + BASE_KI;
    for (uint32_t t = 0u; t < 4u; ++t) {
        noc_async_read(qkvT.get_noc_addr(ki_pg0 + t), l1_ki + t * TB16, TB16);
    }
    noc_async_read(iknT.get_noc_addr(0), l1_ikn, ROW_B);
    noc_async_read(posT.get_noc_addr(0), l1_pos, POS_BYTES);
    for (uint32_t s = 0u; s < n_b; ++s) {
        const uint32_t b             = b0_str + s;
        const uint32_t r0            = b * R_PER_STR;
        const uint32_t ring_base_row = b * RING_STRIDE;
        const uint32_t sb            = l1_streams + s * STR_BUF_SZ;
        const uint32_t l1_ring       = sb;
        const uint32_t l1_last_ki    = sb + 1024u;
        const uint32_t l1_bcs        = sb + 3072u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            noc_async_read(ringT.get_noc_addr(ring_base_row + i), l1_ring + i * ROW_B, ROW_B);
        }
        for (uint32_t r = 0u; r < R_PER_STR; ++r) {
            noc_async_read(ringT.get_noc_addr(ring_base_row + 4u + r), l1_last_ki + r * ROW_B, ROW_B);
            noc_async_read(bcsT.get_noc_addr(r0 + r), l1_bcs + r * ROW_B, ROW_B);
        }
        noc_async_read(ptT.get_noc_addr(b), l1_pt_base + s * PT_BYTES, PT_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint16_t* ki_tiles = reinterpret_cast<const uint16_t*>(l1_ki);
    const uint16_t* ikn      = reinterpret_cast<const uint16_t*>(l1_ikn);
    const uint32_t* pos_arr  = reinterpret_cast<const uint32_t*>(l1_pos);
    uint8_t* page_buf        = reinterpret_cast<uint8_t*>(l1_page);

    for (uint32_t s = 0u; s < n_b; ++s) {
        const uint32_t b             = b0_str + s;
        const uint32_t r0            = b * R_PER_STR;
        const uint32_t ring_base_row = b * RING_STRIDE;
        const uint32_t sb            = l1_streams + s * STR_BUF_SZ;
        const uint32_t l1_ring       = sb;
        const uint32_t l1_last_ki    = sb + 1024u;
        const uint32_t l1_bcs        = sb + 3072u;

        uint16_t* ring           = reinterpret_cast<uint16_t*>(l1_ring);
        uint16_t* last_ki        = reinterpret_cast<uint16_t*>(l1_last_ki);
        const uint16_t* bcs      = reinterpret_cast<const uint16_t*>(l1_bcs);
        const volatile tt_l1_ptr uint32_t* pt_ptr =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l1_pt_base + s * PT_BYTES);

        const uint32_t prev_keep = pos_arr[PK_OFF + b];
        const uint32_t p0_now    = pos_arr[r0];
        if (prev_keep > 0u && prev_keep <= R_PER_STR && p0_now >= prev_keep) {
            const uint32_t prev_p0 = p0_now - prev_keep;
            for (uint32_t j = 0u; j < prev_keep; ++j) {
                const uint32_t rr = (prev_p0 + j) & 3u;
                uint16_t* rdst = ring + rr * 128u;
                const uint16_t* ksrc = last_ki + j * 128u;
                for (uint32_t c = 0u; c < 128u; ++c) rdst[c] = ksrc[c];
            }
        }

        asm volatile("fence" ::: "memory");
        for (uint32_t i = 0u; i < 4u; ++i) {
            noc_async_write(l1_ring + i * ROW_B, ringT.get_noc_addr(ring_base_row + i), ROW_B);
        }

        for (uint32_t r = 0u; r < R_PER_STR; ++r) {
            const uint32_t lr     = (r0 + r) & 31u;
            const uint32_t f_base = (lr >> 4) * 512u;
            const uint32_t lr_in  = lr & 15u;
            uint16_t* kdst = last_ki + r * 128u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint16_t* tile = ki_tiles + t * 1024u + f_base;
                const uint16_t* f0 = tile + lr_in * 16u;
                const uint16_t* f1 = tile + 256u + lr_in * 16u;
                uint16_t* dst = kdst + t * 32u;
                for (uint32_t c = 0u; c < 16u; ++c) dst[c]      = f0[c];
                for (uint32_t c = 0u; c < 16u; ++c) dst[c + 16] = f1[c];
            }
        }
        asm volatile("fence" ::: "memory");
        for (uint32_t r = 0u; r < R_PER_STR; ++r) {
            noc_async_write(l1_last_ki + r * ROW_B, ringT.get_noc_addr(ring_base_row + 4u + r), ROW_B);
        }
        noc_async_write_barrier();

        int32_t loaded_pg = -1;
        for (uint32_t r = 0u; r < R_PER_STR; ++r) {
            const uint32_t p  = pos_arr[r0 + r];
            const uint32_t rr = p & 3u;
            uint16_t* rdst = ring + rr * 128u;
            const uint16_t* ksrc = last_ki + r * 128u;
            for (uint32_t c = 0u; c < 128u; ++c) rdst[c] = ksrc[c];

            if (((p + 1u) & 3u) == 0u) {
                const uint32_t j      = p >> 2;
                const uint32_t log_pg = j >> 5;
                const int32_t  pg     = static_cast<int32_t>((pt_ptr[log_pg >> 3] << 3) | (log_pg & 7u));
                const uint32_t jr     = j & 31u;

                if (loaded_pg != pg) {
                    if (loaded_pg >= 0) {
                        asm volatile("fence" ::: "memory");
                        noc_async_write(l1_page, kpT.get_noc_addr(static_cast<uint32_t>(loaded_pg)), PB_K);
                        noc_async_write_barrier();
                    }
                    if (jr == 0u) {
                        uint32_t* pz = reinterpret_cast<uint32_t*>(l1_page);
                        for (uint32_t z = 0u; z < PB_K / 4u; ++z) pz[z] = 0u;
                    } else {
                        noc_async_read(kpT.get_noc_addr(static_cast<uint32_t>(pg)), l1_page, PB_K);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                    }
                    loaded_pg = pg;
                }

                float y[128];
                float ss = 0.0f;
                for (uint32_t c = 0u; c < 128u; ++c) {
                    const float m = 0.25f * (
                        bf16_to_f32(ring[c])
                        + bf16_to_f32(ring[128u + c])
                        + bf16_to_f32(ring[256u + c])
                        + bf16_to_f32(ring[384u + c])
                    );
                    y[c] = m;
                    ss += m * m;
                }
                const float inv = fast_rsqrtf(ss * (1.0f / 128.0f) + 1e-6f);
                for (uint32_t c = 0u; c < 128u; ++c) {
                    y[c] = y[c] * inv * bf16_to_f32(ikn[c]);
                }
                const uint16_t* bcos = bcs + r * 128u;
                const uint16_t* bsin = bcs + r * 128u + 64u;
                for (uint32_t c = 0u; c < 32u; ++c) {
                    const float a   = y[c];
                    const float b_v = y[c + 32u];
                    y[c]       = a * bf16_to_f32(bcos[c])       - b_v * bf16_to_f32(bsin[c]);
                    y[c + 32u] = b_v * bf16_to_f32(bcos[c + 32u]) + a * bf16_to_f32(bsin[c + 32u]);
                }
                uint16_t row_bf16[128];
                for (uint32_t c = 0u; c < 128u; ++c) row_bf16[c] = f32_to_bf16_rne(y[c]);
                patch_bf8_page_row(page_buf, jr, row_bf16);
            }
        }

        asm volatile("fence" ::: "memory");
        if (loaded_pg >= 0) {
            noc_async_write(l1_page, kpT.get_noc_addr(static_cast<uint32_t>(loaded_pg)), PB_K);
            if (s + 1u < n_b) noc_async_write_barrier();
        }
    }
    noc_async_write_barrier();
}

template <uint32_t IDX, uint32_t TAG>
FORCE_INLINE constexpr uint32_t ct_arg_dep() {
    (void)TAG;
    return get_compile_time_arg_val(IDX);
}

template <uint32_t ROLE, uint32_t MODE, uint32_t NT, uint32_t SRC_XT, uint32_t ACC_BASE>
FORCE_INLINE void run_pre_q_qi_dm() {
    constexpr auto qkv_a  = TensorAccessorArgs<ACC_BASE>();
    constexpr auto w_a    = TensorAccessorArgs<qkv_a.next_compile_time_args_offset()>();
    constexpr auto cos_a  = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto sin_a  = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto ones_a = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();
    constexpr auto dst_a  = TensorAccessorArgs<ones_a.next_compile_time_args_offset()>();

    const uint32_t qkv_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t cos_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t sin_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t ones_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t dst_addr  = get_common_arg_val<uint32_t>(5);

    const uint32_t mt   = get_arg_val<uint32_t>(0);
    const uint32_t col0 = get_arg_val<uint32_t>(1);
    const uint32_t arg2 = get_arg_val<uint32_t>(2);

    if constexpr (ROLE == 0u) {
        const auto qkvT  = TensorAccessor(qkv_a,  qkv_addr,  TB16);
        const auto wT    = TensorAccessor(w_a,    w_addr,    TB16);
        const auto cosT  = TensorAccessor(cos_a,  cos_addr,  TB16);
        const auto sinT  = TensorAccessor(sin_a,  sin_addr,  TB16);
        const auto onesT = TensorAccessor(ones_a, ones_addr, TB16);

        CircularBuffer cx(cb_x), cw(cb_w), ccs(cb_cs), cones(cb_ones);
        cx.reserve_back(NT);
        cw.reserve_back(NT);
        ccs.reserve_back(4);
        cones.reserve_back(1);

        const uint32_t px  = cx.get_write_ptr();
        const uint32_t pw  = cw.get_write_ptr();
        const uint32_t pcs = ccs.get_write_ptr();
        const uint32_t po  = cones.get_write_ptr();

        const uint32_t x_pg0  = mt * SRC_XT + col0;
        const uint32_t cs_pg0 = mt * 8u;

        for (uint32_t j = 0; j < NT; ++j) {
            noc_async_read(qkvT.get_noc_addr(x_pg0 + j), px + j * TB16, TB16);
            noc_async_read(wT.get_noc_addr(j),           pw + j * TB16, TB16);
        }
        noc_async_read(onesT.get_noc_addr(0),         po,              TB16);
        noc_async_read(cosT.get_noc_addr(cs_pg0),     pcs,             TB16);
        noc_async_read(cosT.get_noc_addr(cs_pg0 + 1), pcs + TB16,      TB16);
        noc_async_read(sinT.get_noc_addr(cs_pg0),     pcs + 2u * TB16, TB16);
        noc_async_read(sinT.get_noc_addr(cs_pg0 + 1), pcs + 3u * TB16, TB16);
        noc_async_read_barrier();

        cw.push_back(NT);
        cones.push_back(1);
        cx.push_back(NT);
        ccs.push_back(4);
    } else {
        const auto dstT = TensorAccessor(dst_a, dst_addr, TB16);
        CircularBuffer cout(cb_out);
        cout.wait_front(NT);
        const uint32_t rp = cout.get_read_ptr();

        if constexpr (MODE == 0u) {
            const uint32_t dst_pg0 = arg2;
            for (uint32_t j = 0; j < NT; ++j) {
                noc_async_write(rp + j * TB16, dstT.get_noc_addr(dst_pg0 + j), TB16);
            }
            noc_async_write_barrier();
        } else {
            const uint32_t h = arg2;
            static constexpr uint32_t SRC_F0[4] = {0u, 256u, 1024u, 1280u};
            static constexpr uint32_t SRC_F1[4] = {512u, 768u, 1536u, 1792u};
            const uint32_t dst_f0 = SRC_F0[h];
            const uint32_t dst_f1 = SRC_F1[h];
            const uint32_t sg0 = mt * 4u;
            for (uint32_t s = 0; s < 4u; ++s) {
                const uint32_t pg_base = (sg0 + s) * 4u;
                const uint32_t sf0 = SRC_F0[s];
                const uint32_t sf1 = SRC_F1[s];
                for (uint32_t t = 0; t < 4u; ++t) {
                    const uint32_t t_src = rp + t * TB16;
                    noc_async_write(t_src + sf0, dstT.get_noc_addr(pg_base + t, dst_f0), 256u);
                    noc_async_write(t_src + sf1, dstT.get_noc_addr(pg_base + t, dst_f1), 256u);
                }
            }
            noc_async_write_barrier();
        }
        cout.pop_front(NT);
    }
}

template <uint32_t NT, uint32_t SRC_XT, uint32_t ACC_BASE>
FORCE_INLINE void run_mode2_reader() {
    constexpr auto qkv_a  = TensorAccessorArgs<ACC_BASE>();
    constexpr auto w_a    = TensorAccessorArgs<qkv_a.next_compile_time_args_offset()>();
    constexpr auto cos_a  = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto sin_a  = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto ones_a = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();

    const uint32_t qkv_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t cos_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t sin_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t ones_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t mt   = get_arg_val<uint32_t>(0);
    const uint32_t col0 = get_arg_val<uint32_t>(1);

    const auto qkvT  = TensorAccessor(qkv_a,  qkv_addr,  TB16);
    const auto wT    = TensorAccessor(w_a,    w_addr,    TB16);
    const auto cosT  = TensorAccessor(cos_a,  cos_addr,  TB16);
    const auto sinT  = TensorAccessor(sin_a,  sin_addr,  TB16);
    const auto onesT = TensorAccessor(ones_a, ones_addr, TB16);

    CircularBuffer cx(cb_x), cw(cb_w), ccs(cb_cs), cones(cb_ones);
    cx.reserve_back(NT);
    cw.reserve_back(NT);
    ccs.reserve_back(4);
    cones.reserve_back(1);

    const uint32_t px  = cx.get_write_ptr();
    const uint32_t pw  = cw.get_write_ptr();
    const uint32_t pcs = ccs.get_write_ptr();
    const uint32_t po  = cones.get_write_ptr();

    const uint32_t x_pg0  = mt * SRC_XT + col0;
    const uint32_t cs_pg0 = mt * 8u;

    for (uint32_t j = 0; j < NT; ++j) {
        noc_async_read(qkvT.get_noc_addr(x_pg0 + j), px + j * TB16, TB16);
        noc_async_read(wT.get_noc_addr(j),           pw + j * TB16, TB16);
    }
    noc_async_read(onesT.get_noc_addr(0),         po,              TB16);
    noc_async_read(cosT.get_noc_addr(cs_pg0),     pcs,             TB16);
    noc_async_read(cosT.get_noc_addr(cs_pg0 + 1), pcs + TB16,      TB16);
    noc_async_read(sinT.get_noc_addr(cs_pg0),     pcs + 2u * TB16, TB16);
    noc_async_read(sinT.get_noc_addr(cs_pg0 + 1), pcs + 3u * TB16, TB16);
    noc_async_read_barrier();

    cw.push_back(NT);
    cones.push_back(1);
    cx.push_back(NT);
    ccs.push_back(4);
}

template <uint32_t R_PER_STR, uint32_t NB_MAX_4, uint32_t PT_BYTES, uint32_t POS_BYTES, uint32_t ACC_BASE, uint32_t RTA_B0_IDX>
FORCE_INLINE void run_kv_patch_writer() {
    constexpr auto ps_a = TensorAccessorArgs<ACC_BASE>();
    constexpr auto kv_a = TensorAccessorArgs<ps_a.next_compile_time_args_offset()>();
    constexpr auto pt_a = TensorAccessorArgs<kv_a.next_compile_time_args_offset()>();

    const uint32_t ps_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t pt_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t b0_str = get_arg_val<uint32_t>(RTA_B0_IDX);
    const uint32_t n_b    = get_arg_val<uint32_t>(RTA_B0_IDX + 1u);

    const auto ps_acc = TensorAccessor(ps_a, ps_addr, POS_BYTES);
    const auto kv_acc = TensorAccessor(kv_a, kv_addr, TB8);
    const auto pt_acc = TensorAccessor(pt_a, pt_addr, PT_BYTES);
    patch_kv_blk4_streams<R_PER_STR, NB_MAX_4, PT_BYTES, POS_BYTES>(ps_acc, kv_acc, pt_acc, b0_str, n_b);
}

template <uint32_t SRC_XT, uint32_t BASE_V, uint32_t ACC_BASE>
FORCE_INLINE void run_mode3_reader() {
    constexpr auto qkv_a    = TensorAccessorArgs<ACC_BASE>();
    const uint32_t qkv_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t mt       = get_arg_val<uint32_t>(0);
    const auto qkvT         = TensorAccessor(qkv_a, qkv_addr, TB16);
    const uint32_t pg_base  = mt * SRC_XT + BASE_V;

    cb_reserve_back(cb_x, DHT);
    const uint32_t wp = get_write_ptr(cb_x);
    for (uint32_t d = 0u; d < DHT; ++d) {
        noc_async_read(qkvT.get_noc_addr(pg_base + d), wp + d * TB16, TB16);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, DHT);
}

template <uint32_t R_PER_STR, uint32_t SRC_XT, uint32_t BASE_V, uint32_t NB_MAX_4, uint32_t PT_BYTES, uint32_t POS_BYTES, uint32_t ACC_BASE>
FORCE_INLINE void run_mode5_reader() {
    constexpr auto qkv_a = TensorAccessorArgs<ACC_BASE>();
    constexpr auto ps_a  = TensorAccessorArgs<qkv_a.next_compile_time_args_offset()>();
    constexpr auto vs_a  = TensorAccessorArgs<ps_a.next_compile_time_args_offset()>();
    constexpr auto pt_a  = TensorAccessorArgs<vs_a.next_compile_time_args_offset()>();

    const uint32_t qkv_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ps_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t vs_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t pt_addr  = get_common_arg_val<uint32_t>(3);

    const uint32_t mt     = get_arg_val<uint32_t>(0);
    const uint32_t b0_str = get_arg_val<uint32_t>(1);
    const uint32_t n_b    = get_arg_val<uint32_t>(2);

    const auto qkvT = TensorAccessor(qkv_a, qkv_addr, TB16);
    const uint32_t pg_base = mt * SRC_XT + BASE_V;
    cb_reserve_back(cb_x, DHT);
    const uint32_t wp = get_write_ptr(cb_x);
    for (uint32_t d = 0u; d < DHT; ++d) {
        noc_async_read(qkvT.get_noc_addr(pg_base + d), wp + d * TB16, TB16);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, DHT);

    const auto ps_acc = TensorAccessor(ps_a, ps_addr, POS_BYTES);
    const auto vs_acc = TensorAccessor(vs_a, vs_addr, TB8);
    const auto pt_acc = TensorAccessor(pt_a, pt_addr, PT_BYTES);
    patch_kv_blk4_streams<R_PER_STR, NB_MAX_4, PT_BYTES, POS_BYTES>(ps_acc, vs_acc, pt_acc, b0_str, n_b);
}

template <uint32_t ROLE, uint32_t MODE>
FORCE_INLINE void dispatch_pre_wr_ring_mt() {
    constexpr uint32_t TAG = MODE * 2u + ROLE;
    if constexpr (MODE == 0u || MODE == 1u) {
        run_pre_q_qi_dm<ROLE, MODE, ct_arg_dep<2u, TAG>(), ct_arg_dep<3u, TAG>(), 4u>();
    } else if constexpr (MODE == 2u) {
        if constexpr (ROLE == 0u) {
            run_mode2_reader<ct_arg_dep<2u, TAG>(), ct_arg_dep<3u, TAG>(), 4u>();
        } else {
            run_kv_patch_writer<
                ct_arg_dep<2u, TAG>(), ct_arg_dep<3u, TAG>(), ct_arg_dep<4u, TAG>(), ct_arg_dep<5u, TAG>(), 6u, 2u>();
        }
    } else if constexpr (MODE == 3u) {
        if constexpr (ROLE == 0u) {
            run_mode3_reader<ct_arg_dep<2u, TAG>(), ct_arg_dep<3u, TAG>(), 4u>();
        } else {
            run_kv_patch_writer<
                ct_arg_dep<2u, TAG>(), ct_arg_dep<3u, TAG>(), ct_arg_dep<4u, TAG>(), ct_arg_dep<5u, TAG>(), 6u, 1u>();
        }
    } else if constexpr (MODE == 4u) {
        if constexpr (ROLE == 0u) {
            const uint32_t mt     = get_arg_val<uint32_t>(0);
            const uint32_t b0_str = get_arg_val<uint32_t>(1);
            const uint32_t n_b    = get_arg_val<uint32_t>(2);
            run_ring_pack_streams<
                ct_arg_dep<2u, TAG>(), ct_arg_dep<3u, TAG>(), ct_arg_dep<4u, TAG>(),
                ct_arg_dep<5u, TAG>(), ct_arg_dep<6u, TAG>(), ct_arg_dep<7u, TAG>(), 8u>(mt, b0_str, n_b);
        }
    } else {
        if constexpr (ROLE == 0u) {
            run_mode5_reader<
                ct_arg_dep<2u, TAG>(), ct_arg_dep<3u, TAG>(), ct_arg_dep<4u, TAG>(),
                ct_arg_dep<5u, TAG>(), ct_arg_dep<6u, TAG>(), ct_arg_dep<7u, TAG>(), 8u>();
        } else {
            const uint32_t mt     = get_arg_val<uint32_t>(0);
            const uint32_t b0_str = get_arg_val<uint32_t>(1);
            const uint32_t n_b    = get_arg_val<uint32_t>(2);
            run_ring_pack_streams<
                ct_arg_dep<2u, TAG>(), ct_arg_dep<3u, TAG>(), ct_arg_dep<4u, TAG>(),
                ct_arg_dep<5u, TAG>(), ct_arg_dep<6u, TAG>(), ct_arg_dep<7u, TAG>(), 8u>(mt, b0_str, n_b);
        }
    }
}
} // namespace

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t MODE = get_compile_time_arg_val(1);
    dispatch_pre_wr_ring_mt<ROLE, MODE>();
}
