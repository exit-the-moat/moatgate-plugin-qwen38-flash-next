// SPDX-License-Identifier: Apache-2.0
// df2_prep_batch_dm.cpp: HT-core (80c Qwen3.8 / 64c Qwen4) on-device DFlash2 batch prep inside trace!
// Eliminates CPU tilize + 3 H2D transfers (cos_b, sin_b, mask_d [393 KB x 4!]) + 8x shrinks emb H2D!
// Inputs:
//   anc_rm: [1, 1, B, H] bf16 RM (row b = anchor embedding of stream b)
//   msk_rm: [1, 1, 1, H] bf16 RM (row 0 = mask token embedding)
//   ctab_d: [1, 1, maxc+64, 128] bf16 RM
//   stab_d: [1, 1, maxc+64, 128] bf16 RM
//   ls_d  : [1, 1, 1, 32] uint32 RM (128 B: ls[0..B-1] = context len L_b)
// Outputs:
//   emb_d : [1, 1, 32*NT_M, H] bf16 TILE
//   cos_b : [1, 1, 32*NT_M, 128] bf16 TILE
//   sin_b : [1, 1, 32*NT_M, 128] bf16 TILE
//   mask_d: [B, 1, BLOCK, TA] bf16 TILE (honors IS_CAUSAL = 0 or 1!)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DF2_HT
#define DF2_HT 64u
#endif
#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 8u
#endif
#ifndef DF2_IS_CAUSAL
#define DF2_IS_CAUSAL 1u
#endif

constexpr uint32_t TB = 2048u;

FORCE_INLINE constexpr uint32_t rowoff(uint32_t r, uint32_t f) {
    return ((r >> 4) << 10) + (f << 9) + ((r & 15u) << 5);
}

FORCE_INLINE void copy32b(uint32_t dst_addr, uint32_t src_addr) {
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_addr);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; i++) d[i] = s[i];
}

void kernel_main() {
    constexpr uint32_t B     = get_compile_time_arg_val(0);
    constexpr uint32_t NT_M  = get_compile_time_arg_val(1);
    constexpr uint32_t MAXC  = get_compile_time_arg_val(2);
    constexpr uint32_t NT_TA = get_compile_time_arg_val(3);

    constexpr auto anc_a = TensorAccessorArgs<4>();
    constexpr auto msk_a = TensorAccessorArgs<anc_a.next_compile_time_args_offset()>();
    constexpr auto ct_a  = TensorAccessorArgs<msk_a.next_compile_time_args_offset()>();
    constexpr auto st_a  = TensorAccessorArgs<ct_a.next_compile_time_args_offset()>();
    constexpr auto ls_a  = TensorAccessorArgs<st_a.next_compile_time_args_offset()>();
    constexpr auto emb_a = TensorAccessorArgs<ls_a.next_compile_time_args_offset()>();
    constexpr auto cb_a  = TensorAccessorArgs<emb_a.next_compile_time_args_offset()>();
    constexpr auto sb_a  = TensorAccessorArgs<cb_a.next_compile_time_args_offset()>();
    constexpr auto mk_a  = TensorAccessorArgs<sb_a.next_compile_time_args_offset()>();

    constexpr uint32_t H_BYTES = DF2_HT * 64u;
    constexpr uint32_t S_PER_T = 32u / DF2_BLOCK_SZ;

    const uint32_t c = get_arg_val<uint32_t>(0);
    const auto anc = TensorAccessor(anc_a, get_common_arg_val<uint32_t>(0), H_BYTES);
    const auto msk = TensorAccessor(msk_a, get_common_arg_val<uint32_t>(1), H_BYTES);
    const auto ctb = TensorAccessor(ct_a,  get_common_arg_val<uint32_t>(2), 256u);
    const auto stb = TensorAccessor(st_a,  get_common_arg_val<uint32_t>(3), 256u);
#if defined(DF2_DEV_EMB) || !defined(DF2_COALESCE_LS)
    const auto ls  = TensorAccessor(ls_a,  get_common_arg_val<uint32_t>(4), 256u);
#endif
    const auto emb = TensorAccessor(emb_a, get_common_arg_val<uint32_t>(5), TB);
    const auto cob = TensorAccessor(cb_a,  get_common_arg_val<uint32_t>(6), TB);
    const auto sib = TensorAccessor(sb_a,  get_common_arg_val<uint32_t>(7), TB);
#ifndef DF2_SKIP_MASK
    const auto mkd = TensorAccessor(mk_a,  get_common_arg_val<uint32_t>(8), TB);
#endif
#ifdef DF2_COPY_LS_C0
    const uint32_t ls_src_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t ls_dst_addr = get_common_arg_val<uint32_t>(9);
#endif

    // Scratch CB 0: 4 tiles (8192 B), all buffers 64-B aligned:
    //   [0..2047]   = out tile A (emb / cos / mask)
    //   [2048..4095]= out tile B (sin / mask)
    //   [4096..4159]= p_msk (64B)
    //   [4160..4415]= p_ls  (256B: [0..31]=Ls, [32..63]=anchor_ids)
    //   [4416..5439]= p_anc (up to 16 * 64B = 1024B)
    //   [5440..7487]= p_cs  (32 * 64B = 2048B <= 8192)
    const uint32_t base = CircularBuffer(0).get_write_ptr();
    const uint32_t p_t0 = base;
    const uint32_t p_t1 = base + 2048u;
    const uint32_t p_msk = base + 4096u; // 64B
    const uint32_t p_ls  = base + 4160u; // 256B
    const uint32_t p_anc = base + 4416u; // up to 16 * 64B = 1024B (4416..5439)
    const uint32_t p_cs  = base + 5440u; // 32 * 64B = 2048B (5440..7487 <= 8192)

    // 1. ALL HT cores build emb_d [1, 1, 32*NT_M, H] TILE
    const uint32_t col_off = c * 64u;
    noc_async_read(msk.get_noc_addr(0, col_off), p_msk, 64u);
#ifdef DF2_DEV_EMB
    // DF2_DEV_EMB: ALL cores read 256B ls_d ([0..31]=Ls, [32..63]=anchor token IDs) and gather directly from _emb_dev!
    noc_async_read(ls.get_noc_addr(0), p_ls, 256u);
#else
#if defined(DF2_SKIP_MASK)
    if (c < 4u * NT_M) {
#elif defined(DF2_PREP_V2)
    if (c < B + 4u * NT_M) {
#else
    if (c < 4u + B) {
#endif
#ifdef DF2_COALESCE_LS
        noc_async_read(anc.get_noc_addr(B, 0), p_ls, 128u);
#elif defined(DF2_COPY_LS_C0)
        noc_async_read(ls.get_noc_addr(0), p_ls, (c == 0u) ? 256u : 128u);
#else
        noc_async_read(ls.get_noc_addr(0), p_ls, 128u);
#endif
    }
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();

#ifdef DF2_COPY_LS_C0
    // Card-0 local sync: mirror 256B _ls_d_c0 -> _ls_d so downstream SDPA_V2 & dev_walk read uniform _ls_d on all 4 cards!
    if (c == 0u && ls_dst_addr != ls_src_addr) {
        const auto ls_dst = TensorAccessor(ls_a, ls_dst_addr, 256u);
        noc_async_write(p_ls, ls_dst.get_noc_addr(0), 256u);
    }
#endif

    const volatile tt_l1_ptr uint32_t* Ls = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_ls);

    for (uint32_t tm = 0; tm < NT_M; tm++) {
        for (uint32_t s = 0; s < S_PER_T; s++) {
            const uint32_t b = tm * S_PER_T + s;
#ifdef DF2_DEV_EMB
            const uint32_t row_id = Ls[32u + b];
#else
            const uint32_t row_id = b;
#endif
            noc_async_read(anc.get_noc_addr(row_id, col_off), p_anc + s * 64u, 64u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t s = 0; s < S_PER_T; s++) {
            const uint32_t r0 = s * DF2_BLOCK_SZ;
            const uint32_t pa = p_anc + s * 64u;
            copy32b(p_t0 + rowoff(r0, 0), pa);
            copy32b(p_t0 + rowoff(r0, 1), pa + 32u);
            for (uint32_t r = 1; r < DF2_BLOCK_SZ; r++) {
                copy32b(p_t0 + rowoff(r0 + r, 0), p_msk);
                copy32b(p_t0 + rowoff(r0 + r, 1), p_msk + 32u);
            }
        }
        asm volatile("fence" ::: "memory");
        noc_async_write(p_t0, emb.get_noc_addr(tm * DF2_HT + c), TB);
        if (tm + 1u < NT_M) {
            noc_async_writes_flushed();
        }
    }
    noc_async_write_barrier();

#if defined(DF2_SKIP_MASK)
    // 2. DF2_SKIP_MASK: SDPA_V2 computes mask on-device from ls_d -> skip 544-tile mask_d write completely!
    // Parallelize cos_b & sin_b across 4*NT_M cores (1 tile/core -> 8x parallel at R=8!).
    if (c < 4u * NT_M) {
        const uint32_t tm = c >> 2;
        const uint32_t col = c & 3u;
        const uint32_t hd_off = col * 64u;
        for (uint32_t s = 0; s < S_PER_T; s++) {
            const uint32_t L = Ls[tm * S_PER_T + s];
            for (uint32_t r = 0; r < DF2_BLOCK_SZ; r++) {
                noc_async_read(ctb.get_noc_addr(L + r, hd_off), p_cs + (s * DF2_BLOCK_SZ + r) * 64u, 64u);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t r = 0; r < 32u; r++) {
            copy32b(p_t0 + rowoff(r, 0), p_cs + r * 64u);
            copy32b(p_t0 + rowoff(r, 1), p_cs + r * 64u + 32u);
        }
        asm volatile("fence" ::: "memory");
        noc_async_write(p_t0, cob.get_noc_addr(tm * 4u + col), TB);

        for (uint32_t s = 0; s < S_PER_T; s++) {
            const uint32_t L = Ls[tm * S_PER_T + s];
            for (uint32_t r = 0; r < DF2_BLOCK_SZ; r++) {
                noc_async_read(stb.get_noc_addr(L + r, hd_off), p_cs + (s * DF2_BLOCK_SZ + r) * 64u, 64u);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t r = 0; r < 32u; r++) {
            copy32b(p_t1 + rowoff(r, 0), p_cs + r * 64u);
            copy32b(p_t1 + rowoff(r, 1), p_cs + r * 64u + 32u);
        }
        asm volatile("fence" ::: "memory");
        noc_async_write(p_t1, sib.get_noc_addr(tm * 4u + col), TB);
        noc_async_write_barrier();
    }
#else
#ifdef DF2_PREP_V2
    // 2. Cores B..(B + 4*NT_M - 1) build cos_b & sin_b (1 tile/core -> 8x parallel at R=8!) in parallel with mask_d!
    if (c >= B && c < B + 4u * NT_M) {
        const uint32_t idx_cs = c - B;
        const uint32_t tm = idx_cs >> 2;
        const uint32_t col = idx_cs & 3u;
        const uint32_t hd_off = col * 64u;
        for (uint32_t s = 0; s < S_PER_T; s++) {
            const uint32_t L = Ls[tm * S_PER_T + s];
            for (uint32_t r = 0; r < DF2_BLOCK_SZ; r++) {
                noc_async_read(ctb.get_noc_addr(L + r, hd_off), p_cs + (s * DF2_BLOCK_SZ + r) * 64u, 64u);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t r = 0; r < 32u; r++) {
            copy32b(p_t0 + rowoff(r, 0), p_cs + r * 64u);
            copy32b(p_t0 + rowoff(r, 1), p_cs + r * 64u + 32u);
        }
        asm volatile("fence" ::: "memory");
        noc_async_write(p_t0, cob.get_noc_addr(tm * 4u + col), TB);

        for (uint32_t s = 0; s < S_PER_T; s++) {
            const uint32_t L = Ls[tm * S_PER_T + s];
            for (uint32_t r = 0; r < DF2_BLOCK_SZ; r++) {
                noc_async_read(stb.get_noc_addr(L + r, hd_off), p_cs + (s * DF2_BLOCK_SZ + r) * 64u, 64u);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t r = 0; r < 32u; r++) {
            copy32b(p_t1 + rowoff(r, 0), p_cs + r * 64u);
            copy32b(p_t1 + rowoff(r, 1), p_cs + r * 64u + 32u);
        }
        asm volatile("fence" ::: "memory");
        noc_async_write(p_t1, sib.get_noc_addr(tm * 4u + col), TB);
        noc_async_write_barrier();
    }

    // 3. Cores 0..(B-1) build mask_d [B, 1, BLOCK, TA] TILE in parallel with cos_b/sin_b!
    if (c < B) {
        const uint32_t b = c;
#else
    // 2. Cores 0..3 build cos_b & sin_b [1, 1, 32*NT_M, 128] TILE
    if (c < 4u) {
        const uint32_t hd_off = c * 64u;
        for (uint32_t tm = 0; tm < NT_M; tm++) {
            // Read cos rows
            for (uint32_t s = 0; s < S_PER_T; s++) {
                const uint32_t L = Ls[tm * S_PER_T + s];
                for (uint32_t r = 0; r < DF2_BLOCK_SZ; r++) {
                    noc_async_read(ctb.get_noc_addr(L + r, hd_off), p_cs + (s * DF2_BLOCK_SZ + r) * 64u, 64u);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = 0; r < 32u; r++) {
                copy32b(p_t0 + rowoff(r, 0), p_cs + r * 64u);
                copy32b(p_t0 + rowoff(r, 1), p_cs + r * 64u + 32u);
            }
            asm volatile("" ::: "memory");
            noc_async_write(p_t0, cob.get_noc_addr(tm * 4u + c), TB);

            // Read sin rows
            for (uint32_t s = 0; s < S_PER_T; s++) {
                const uint32_t L = Ls[tm * S_PER_T + s];
                for (uint32_t r = 0; r < DF2_BLOCK_SZ; r++) {
                    noc_async_read(stb.get_noc_addr(L + r, hd_off), p_cs + (s * DF2_BLOCK_SZ + r) * 64u, 64u);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = 0; r < 32u; r++) {
                copy32b(p_t1 + rowoff(r, 0), p_cs + r * 64u);
                copy32b(p_t1 + rowoff(r, 1), p_cs + r * 64u + 32u);
            }
            asm volatile("" ::: "memory");
            noc_async_write(p_t1, sib.get_noc_addr(tm * 4u + c), TB);
            noc_async_write_barrier();
        }
    }

    // 3. Cores 4..(4+B-1) build mask_d [B, 1, BLOCK, TA] TILE (honors DF2_IS_CAUSAL!)
    if (c >= 4u && c < 4u + B) {
        const uint32_t b = c - 4u;
#endif
        const uint32_t L = Ls[b];
        const uint32_t NEG_INF32 = 0xFF80FF80u;
        const uint16_t NEG_INF16 = 0xFF80u;

        // Pre-fill p_t0 with all 0.0f and p_t1 with all -inf so bulk tiles need ZERO loops!
        volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_t0);
        volatile tt_l1_ptr uint32_t* n32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_t1);
        for (uint32_t w = 0; w < 512u; w++) {
            z32[w] = 0u;
            n32[w] = NEG_INF32;
        }
        asm volatile("" ::: "memory");

        // Write all clean full-0 and full-(-inf) tiles first (pipelined!)
        for (uint32_t tc = 0; tc < NT_TA; tc++) {
            const uint32_t c0 = tc * 32u;
            if (c0 + 32u <= L) {
                noc_async_write(p_t0, mkd.get_noc_addr(b * NT_TA + tc), TB);
            } else if (c0 >= L && c0 < MAXC) {
                noc_async_write(p_t1, mkd.get_noc_addr(b * NT_TA + tc), TB);
            }
        }
        noc_async_write_barrier();

        // Now handle the (at most 1) straddling tile (c0 < L < c0 + 32)
        if ((L & 31u) != 0u && L < MAXC) {
            const uint32_t tc = L >> 5;
            const uint32_t k = L & 31u;
            // Reuse p_t0 as scratch (all -inf then zero cols 0..k-1 for rows 0..BLOCK-1)
            for (uint32_t w = 0; w < 512u; w++) z32[w] = NEG_INF32;
            volatile tt_l1_ptr uint16_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p_t0);
            volatile tt_l1_ptr uint16_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p_t0 + 512u);
            const uint32_t k0 = (k < 16u) ? k : 16u;
            const uint32_t k1 = (k > 16u) ? (k - 16u) : 0u;
            for (uint32_t r = 0; r < DF2_BLOCK_SZ; r++) {
                for (uint32_t j = 0; j < k0; j++) f0[r * 16u + j] = 0u;
                for (uint32_t j = 0; j < k1; j++) f1[r * 16u + j] = 0u;
            }
            asm volatile("" ::: "memory");
            noc_async_write(p_t0, mkd.get_noc_addr(b * NT_TA + tc), TB);
            noc_async_write_barrier();
        }

        // Finally handle the tail draft-block tile (tc = MAXC >> 5, cols MAXC..MAXC+BLOCK-1)
        {
            const uint32_t tc_tail = MAXC >> 5;
            for (uint32_t w = 0; w < 512u; w++) z32[w] = NEG_INF32;
            volatile tt_l1_ptr uint16_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p_t0);
            for (uint32_t r = 0; r < DF2_BLOCK_SZ; r++) {
                const uint32_t lim = (DF2_IS_CAUSAL != 0u) ? (r + 1u) : DF2_BLOCK_SZ;
                for (uint32_t j = 0; j < lim; j++) f0[r * 16u + j] = 0u;
            }
            asm volatile("" ::: "memory");
            noc_async_write(p_t0, mkd.get_noc_addr(b * NT_TA + tc_tail), TB);
            noc_async_write_barrier();
        }
    }
#endif
}
