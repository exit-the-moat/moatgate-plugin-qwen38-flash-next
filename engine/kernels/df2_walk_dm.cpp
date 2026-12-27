// SPDX-License-Identifier: Apache-2.0
// df2_walk_dm.cpp: B-core on-device DFlash2 top-16 cross-card merge + 7-step candidate selector walk!
// Runs inside the traced draft pass across B cores (1 core per stream b = 0..B-1):
//   - NCRISC (ROLE=0): reads 4-card top-16 from core (0,0) topk_ag_buf -> exact 4-way sorted merge ->
//     reads hp directly in TILE layout -> pipelines pred/succ DRAM codebook gathers into cb_p/cb_h/cb_s!
//   - TRISC (COMPUTE): HiFi4 FP32 mul_tiles(pred, hp) + matmul_tiles(succ, ph) -> hardware RNE bf16 cb_ed!
//   - BRISC (ROLE=1): adds unary vals[e][k] + ed_bf[k], picks argmax, feeds prev_id back to NCRISC,
//     and writes 7 uint32 drafted token IDs (32-B stride) to core (0,0) L1 out_toks!
//
// Compile-time args:
//   0: ROLE (0 = NCRISC, 1 = BRISC)
//   1: B (4..32)
//   2: ND (4)
//   3: N_DRAFT (7)
//   4: V_SHARD (per-card vocab stride, e.g. 62080)
//   5: COMPACT_TK (1 if topk_ag_buf has B*7 active rows, 0 if B*8 full rows)
//   6: LS_ROW (0 if reading _ls_d, B if reading coalesced _anc_rm)
//   7: LS_PAGE_B (256 if reading _ls_d, H*2 if reading coalesced _anc_rm)
//   8+: TensorAccessorArgs(hp_tile), TensorAccessorArgs(ls_anc_d), TensorAccessorArgs(pred_tab), TensorAccessorArgs(succ_tab)
//
// Common runtime args:
//   [topk_ag_addr, c0_x, c0_y, hp_addr, ls_anc_addr, pred_addr, succ_addr, out_toks_addr]
// Per-core runtime args:
//   [b]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_p = 0, cb_h = 1, cb_s = 2, cb_scr = 4, cb_ed = 16;
constexpr uint32_t TK = 16u;
constexpr uint32_t RANK_B = 512u; // 256 bf16 = 512 B

static FORCE_INLINE uint32_t f32_to_ord_key(uint32_t bb) {
    return (bb & 0x80000000u) ? ~bb : (bb | 0x80000000u);
}

static FORCE_INLINE void pack_col0_8tiles(uint32_t cb_base, const volatile tt_l1_ptr uint16_t* vec256) {
    for (uint32_t j = 0; j < 8u; j++) {
#ifdef DF2_WALK_V2
        uint16_t* t = reinterpret_cast<uint16_t*>(cb_base + j * 2048u);
#else
        volatile tt_l1_ptr uint16_t* t = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb_base + j * 2048u);
#endif
        const volatile tt_l1_ptr uint16_t* v = vec256 + j * 32u;
        #pragma GCC unroll 8
        for (uint32_t r = 0; r < 16u; r++) {
            t[r * 16u] = v[r];
            t[512u + r * 16u] = v[16u + r];
        }
    }
}

static FORCE_INLINE void pack_succ_8tiles(uint32_t cb_base, const volatile tt_l1_ptr uint32_t* succ_raw) {
#ifdef DF2_WALK_V2
    for (uint32_t k = 0; k < TK; k++) {
        const uint32_t* row = reinterpret_cast<const uint32_t*>(reinterpret_cast<uint32_t>(succ_raw) + k * 512u);
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t* t32 = reinterpret_cast<uint32_t*>(cb_base + j * 2048u);
            uint32_t* f0 = t32 + k * 8u;
            uint32_t* f1 = t32 + 128u + k * 8u;
            const uint32_t* src = row + j * 16u;
            uint32_t a0 = src[0], a1 = src[1], a2 = src[2], a3 = src[3];
            uint32_t a4 = src[4], a5 = src[5], a6 = src[6], a7 = src[7];
            f0[0] = a0; f0[1] = a1; f0[2] = a2; f0[3] = a3;
            f0[4] = a4; f0[5] = a5; f0[6] = a6; f0[7] = a7;
            uint32_t b0 = src[8], b1 = src[9], b2 = src[10], b3 = src[11];
            uint32_t b4 = src[12], b5 = src[13], b6 = src[14], b7 = src[15];
            f1[0] = b0; f1[1] = b1; f1[2] = b2; f1[3] = b3;
            f1[4] = b4; f1[5] = b5; f1[6] = b6; f1[7] = b7;
        }
    }
#else
    for (uint32_t k = 0; k < TK; k++) {
        const volatile tt_l1_ptr uint32_t* row = succ_raw + k * 128u;
        for (uint32_t j = 0; j < 8u; j++) {
            volatile tt_l1_ptr uint32_t* t32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base + j * 2048u);
            volatile tt_l1_ptr uint32_t* f0 = t32 + k * 8u;
            volatile tt_l1_ptr uint32_t* f1 = t32 + 128u + k * 8u;
            const volatile tt_l1_ptr uint32_t* src = row + j * 16u;
            #pragma GCC unroll 8
            for (uint32_t w = 0; w < 8u; w++) {
                f0[w] = src[w];
                f1[w] = src[8u + w];
            }
        }
    }
#endif
}

void kernel_main() {
    constexpr uint32_t ROLE       = get_compile_time_arg_val(0);
    constexpr uint32_t B          = get_compile_time_arg_val(1);
    constexpr uint32_t ND         = get_compile_time_arg_val(2);
    constexpr uint32_t N_DRAFT    = get_compile_time_arg_val(3);
    constexpr uint32_t V_SHARD    = get_compile_time_arg_val(4);
    constexpr uint32_t COMPACT_TK = get_compile_time_arg_val(5);
    constexpr uint32_t LS_ROW     = get_compile_time_arg_val(6);
    constexpr uint32_t LS_PAGE_B  = get_compile_time_arg_val(7);

    constexpr auto hp_a   = TensorAccessorArgs<8>();
    constexpr auto ls_a   = TensorAccessorArgs<hp_a.next_compile_time_args_offset()>();
    constexpr auto pred_a = TensorAccessorArgs<ls_a.next_compile_time_args_offset()>();
    constexpr auto succ_a = TensorAccessorArgs<pred_a.next_compile_time_args_offset()>();

    const uint32_t topk_addr     = get_common_arg_val<uint32_t>(0);
    const uint32_t c0_x          = get_common_arg_val<uint32_t>(1);
    const uint32_t c0_y          = get_common_arg_val<uint32_t>(2);
    const uint32_t hp_addr       = get_common_arg_val<uint32_t>(3);
    const uint32_t ls_anc_addr   = get_common_arg_val<uint32_t>(4);
    const uint32_t pred_addr     = get_common_arg_val<uint32_t>(5);
    const uint32_t succ_addr     = get_common_arg_val<uint32_t>(6);
    const uint32_t out_toks_addr = get_common_arg_val<uint32_t>(7);

    const uint32_t b = get_arg_val<uint32_t>(0);

    // Shared scratch L1 map inside cb_scr (32 KB)
    const uint32_t scr_base   = CircularBuffer(cb_scr).get_write_ptr();
    const uint32_t topk_raw_a = scr_base;            // 3,584 B (4 * 7 * 128 B)
    const uint32_t cvals_a    = scr_base + 3584u;    //   448 B (7 * 16 * 4 B)
    const uint32_t cids_a     = scr_base + 4032u;    //   448 B (7 * 16 * 4 B)
    const uint32_t hp_raw_a   = scr_base + 4480u;    // 3,584 B (7 * 512 B)
    const uint32_t succ_raw_a = scr_base + 8064u;    // 8,192 B (16 * 512 B)
    const uint32_t pred_raw_a = scr_base + 16256u;   //   512 B (1 * 512 B)
    const uint32_t ls_raw_a   = scr_base + 16768u;   //   256 B (64 uint32s: [0..31]=Ls, [32..63]=anchors)
    const uint32_t sh_prev_a  = scr_base + 17024u;   //     4 B (BRISC -> NCRISC prev_id handoff)
    const uint32_t out_loc_a  = scr_base + 17056u;   //    32 B (8 uint32s output staging)

    volatile tt_l1_ptr uint32_t* cvals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cvals_a);
    volatile tt_l1_ptr uint32_t* cids  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cids_a);
    volatile tt_l1_ptr uint32_t* sh_prev = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sh_prev_a);

    if constexpr (ROLE == 0) {
        const auto hpT   = TensorAccessor(hp_a, hp_addr, 2048u);
        const auto lsT   = TensorAccessor(ls_a, ls_anc_addr, LS_PAGE_B);
        const auto predT = TensorAccessor(pred_a, pred_addr, RANK_B);
        const auto succT = TensorAccessor(succ_a, succ_addr, RANK_B);
        CircularBuffer cp(cb_p), ch(cb_h), cs(cb_s);

        // 1. Issue async reads for topk_ag_buf (ND * 7 * 128 B from core (0,0)), ls_anc_d (256 B),
        //    and all 8 full 2048-B tiles of stream b's single tile-row tm = b >> 2 into cb_h (100% 64-B DRAM-aligned!)
        constexpr uint32_t M_TK = COMPACT_TK ? (B * N_DRAFT) : (B * (N_DRAFT + 1u));
        const uint32_t row_base = COMPACT_TK ? (b * N_DRAFT) : (b * (N_DRAFT + 1u) + 1u);
        for (uint32_t r = 0; r < ND; r++) {
            const uint32_t src_off = (r * M_TK + row_base) * 128u;
            noc_async_read(get_noc_addr(c0_x, c0_y, topk_addr + src_off), topk_raw_a + r * (N_DRAFT * 128u), N_DRAFT * 128u);
        }
        noc_async_read(lsT.get_noc_addr(LS_ROW), ls_raw_a, 256u);
        const uint32_t hp_tile_buf = ch.get_write_ptr();
        const uint32_t tm_b = (b * (N_DRAFT + 1u)) >> 5;
        for (uint32_t j = 0; j < 8u; j++) {
            noc_async_read(hpT.get_noc_addr(tm_b * 8u + j), hp_tile_buf + j * 2048u, 2048u);
        }

        // Zero cb_p (8 tiles) ONCE while async reads are in flight
#ifdef DF2_WALK_V2
        {
            const uint64_t z0 = get_noc_addr(MEM_ZEROS_BASE);
            const uint32_t zp_base = cp.get_write_ptr();
            for (uint32_t z = 0; z < 2048u; z += 512u) noc_async_read(z0, zp_base + z, 512u);
            noc_async_read_barrier();
            const uint64_t zt = get_noc_addr(zp_base);
            noc_async_read(zt, zp_base + 2048u, 2048u);
            noc_async_read_barrier();
            noc_async_read(zt, zp_base + 4096u, 4096u);
            noc_async_read_barrier();
            noc_async_read(zt, zp_base + 8192u, 8192u);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
#else
        {
            volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cp.get_write_ptr());
            for (uint32_t w = 0; w < 8u * 512u; w++) {
                zp[w] = 0u;
            }
        }

        noc_async_read_barrier();
        invalidate_l1_cache();
#endif

        // Extract stream b's 7 draft rows from the 8 loaded tiles into hp_raw_a (7 * 512 B), then zero cb_h ONCE!
        for (uint32_t e = 0; e < N_DRAFT; e++) {
            const uint32_t rr = (b * (N_DRAFT + 1u) + (e + 1u)) & 31u;
            const uint32_t f0_off = ((rr >> 4) << 10) + ((rr & 15u) << 5);
            const uint32_t f1_off = f0_off + 512u;
            volatile tt_l1_ptr uint32_t* dst32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hp_raw_a + e * RANK_B);
            for (uint32_t j = 0; j < 8u; j++) {
                const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hp_tile_buf + j * 2048u + f0_off);
                const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hp_tile_buf + j * 2048u + f1_off);
                #pragma GCC unroll 8
                for (uint32_t w = 0; w < 8u; w++) {
                    dst32[j * 16u + w] = s0[w];
                    dst32[j * 16u + 8u + w] = s1[w];
                }
            }
        }
#ifdef DF2_WALK_V2
        // Zero cb_h (16 KB) via local NOC DMA from already-zeroed cb_p (overlaps with 4-way merge!)
        {
            const uint64_t zt = get_noc_addr(cp.get_write_ptr());
            noc_async_read(zt, hp_tile_buf,         8192u);
            noc_async_read(zt, hp_tile_buf + 8192u, 8192u);
        }
#else
        {
            volatile tt_l1_ptr uint32_t* zh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hp_tile_buf);
            for (uint32_t w = 0; w < 8u * 512u; w++) {
                zh[w] = 0u;
            }
        }
#endif

        // 2. Exact 4-way sorted merge of ND x 16 -> top 16 (value desc, global_id asc) for each slot e = 0..6
        const volatile tt_l1_ptr uint32_t* tk_in = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(topk_raw_a);
        for (uint32_t e = 0; e < N_DRAFT; e++) {
            uint32_t pos[ND];
            for (uint32_t r = 0; r < ND; r++) pos[r] = 0u;
            for (uint32_t k = 0; k < TK; k++) {
                uint32_t best_r = 0u;
                uint32_t best_key = 0u;
                uint32_t best_gid = 0xFFFFFFFFu;
                uint32_t best_raw = 0u;
                bool has_any = false;
                for (uint32_t r = 0; r < ND; r++) {
                    const uint32_t p = pos[r];
                    if (p >= TK) continue;
                    const uint32_t row_u32 = (r * N_DRAFT + e) * 32u;
                    const uint32_t raw_v = tk_in[row_u32 + p];
                    const uint32_t loc_id = tk_in[row_u32 + TK + p];
                    if (loc_id == 0xFFFFFFFFu) continue;
                    const uint32_t gid = loc_id + r * V_SHARD;
                    const uint32_t key = f32_to_ord_key(raw_v);
                    if (!has_any || key > best_key || (key == best_key && gid < best_gid)) {
                        has_any = true;
                        best_r = r;
                        best_key = key;
                        best_gid = gid;
                        best_raw = raw_v;
                    }
                }
                cvals[e * TK + k] = best_raw;
                cids[e * TK + k] = best_gid;
                if (has_any) pos[best_r]++;
            }
        }
        asm volatile("fence" ::: "memory");

        // Wake BRISC: cvals + cids ready!
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)) = 1u;
        asm volatile("fence" ::: "memory");

        // 3. Prefetch slot 0 succ_tab[16] + pred_tab[anchor[b]] simultaneously!
        const volatile tt_l1_ptr uint32_t* ls_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ls_raw_a);
        uint32_t prev_id = ls_u32[32u + b];
        noc_async_read(predT.get_noc_addr(prev_id), pred_raw_a, RANK_B);
        for (uint32_t k = 0; k < TK; k++) {
            noc_async_read(succT.get_noc_addr(cids[k]), succ_raw_a + k * RANK_B, RANK_B);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        // Pack & push slot 0 cb_s, cb_p, cb_h
        cs.reserve_back(8);
        pack_succ_8tiles(cs.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(succ_raw_a));
        asm volatile("fence" ::: "memory");
        cs.push_back(8);

        cp.reserve_back(8);
        ch.reserve_back(8);
        pack_col0_8tiles(cp.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pred_raw_a));
        pack_col0_8tiles(ch.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(hp_raw_a));
        asm volatile("fence" ::: "memory");
        cp.push_back(8);
        ch.push_back(8);

        // 4. Pipelined loop for slots e = 1..N_DRAFT-1: prefetch succ[e] while TRISC runs slot e-1!
        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        for (uint32_t e = 1u; e < N_DRAFT; e++) {
            for (uint32_t k = 0; k < TK; k++) {
                noc_async_read(succT.get_noc_addr(cids[e * TK + k]), succ_raw_a + k * RANK_B, RANK_B);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            cs.reserve_back(8);
            pack_succ_8tiles(cs.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(succ_raw_a));
            asm volatile("fence" ::: "memory");
            cs.push_back(8);

            // Wait for BRISC's argmax decision from slot e - 1
            while (true) {
                invalidate_l1_cache();
                if (*sem1 >= e) break;
            }
            prev_id = *sh_prev;
            noc_async_read(predT.get_noc_addr(prev_id), pred_raw_a, RANK_B);
#ifdef DF2_WALK_V2
            // Overlap cb_h packing with pred DRAM read!
            ch.reserve_back(8);
            pack_col0_8tiles(ch.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(hp_raw_a + e * RANK_B));
            noc_async_read_barrier();
            invalidate_l1_cache();
            cp.reserve_back(8);
            pack_col0_8tiles(cp.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pred_raw_a));
#else
            noc_async_read_barrier();
            invalidate_l1_cache();

            cp.reserve_back(8);
            ch.reserve_back(8);
            pack_col0_8tiles(cp.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pred_raw_a));
            pack_col0_8tiles(ch.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(hp_raw_a + e * RANK_B));
#endif
            asm volatile("fence" ::: "memory");
            cp.push_back(8);
            ch.push_back(8);
        }
    } else {
        // ROLE == 1 (BRISC): 7-step argmax walk + write 32 B to core (0,0) out_toks
        CircularBuffer ced(cb_ed);
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        while (true) {
            invalidate_l1_cache();
            if (*sem0 >= 1u) break;
        }
        invalidate_l1_cache();

        volatile tt_l1_ptr uint32_t* out_loc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_loc_a);
        for (uint32_t i = 0; i < 8u; i++) out_loc[i] = 0u;

        for (uint32_t e = 0; e < N_DRAFT; e++) {
            ced.wait_front(1);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint16_t* ed16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ced.get_read_ptr());
            uint32_t best_k = 0u;
            float best_sc = -1e38f;
            for (uint32_t k = 0; k < TK; k++) {
                const uint32_t ed_bits = static_cast<uint32_t>(ed16[k * 16u]) << 16;
                const uint32_t uv_bits = cvals[e * TK + k];
                float ed_f, uv_f;
                __builtin_memcpy(&ed_f, &ed_bits, 4);
                __builtin_memcpy(&uv_f, &uv_bits, 4);
                const float sc = ed_f + uv_f;
                if (k == 0u || sc > best_sc) {
                    best_sc = sc;
                    best_k = k;
                }
            }
            const uint32_t tok = cids[e * TK + best_k];
            out_loc[e] = tok;
            *sh_prev = tok;
            asm volatile("fence" ::: "memory");
            ced.pop_front(1);
            if (e + 1u < N_DRAFT) {
                *sem1 = e + 1u;
                asm volatile("fence" ::: "memory");
            }
        }
        asm volatile("fence" ::: "memory");
        noc_async_write(out_loc_a, get_noc_addr(c0_x, c0_y, out_toks_addr + b * 32u), 32u);
        noc_async_write_barrier();
    }
}
