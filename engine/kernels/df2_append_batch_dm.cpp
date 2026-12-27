// SPDX-License-Identifier: Apache-2.0
// df2_append_batch_dm.cpp: (2*NL*NKV)-core 5-layer fused batched DFlash2 incremental KV appender for M = 32*NT_M (B = 4..32).
// Core cid in 0..(2*N_K - 1):
//   0..N_K-1       : K head (L, h) -> RMSNorm(kn_all[L]) + HD=128 HF RoPE -> splice keep[b] rows into k_buf[L][b]
//   N_K..2*N_K-1   : V head (L, h) -> bypass compute -> splice keep[b] rows into v_buf[L][b]
// pos_d: [1, 1, 1, 64] uint32 RM (256 B) with pv[2*b]=L0_b, pv[2*b+1]=keep_b (0..8) for b=0..B-1.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DF2_NL
#define DF2_NL 5u
#endif
#ifndef DF2_NKV
#define DF2_NKV 2u
#endif
#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 8u
#endif

constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_g = 3, cb_ones = 4, cb_v = 5, cb_dst = 6, cb_pos = 7, cb_out = 16;
constexpr uint32_t TB = 2048;

FORCE_INLINE constexpr uint32_t rowoff(uint32_t r, uint32_t f) {
    return ((r >> 4) << 10) + (f << 9) + ((r & 15u) << 5);
}

FORCE_INLINE void bcast_row0_to_all32(uint32_t tile_addr) {
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr);
    for (uint32_t r = 0; r < 16; r++) {
        const uint32_t ro = r << 3;
        for (uint32_t w = 0; w < 8; w++) {
            const uint32_t v0 = t[w], v1 = t[128 + w];
            if (r > 0) {
                t[ro + w]       = v0;
                t[128 + ro + w] = v1;
            }
            t[256 + ro + w] = v0;
            t[384 + ro + w] = v1;
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NT_H = get_compile_time_arg_val(1);
    constexpr uint32_t B    = get_compile_time_arg_val(2);
    constexpr uint32_t NT_M = get_compile_time_arg_val(3);

    constexpr uint32_t N_K      = DF2_NL * DF2_NKV;
    constexpr uint32_t KV_TILES = 2u * N_K * 4u;
    constexpr uint32_t S_PER_T  = 32u / DF2_BLOCK_SZ;

    constexpr auto kv_a  = TensorAccessorArgs<4>();
    constexpr auto cos_a = TensorAccessorArgs<kv_a.next_compile_time_args_offset()>();
    constexpr auto sin_a = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto kn_a  = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();
    constexpr auto pos_a = TensorAccessorArgs<kn_a.next_compile_time_args_offset()>();
    constexpr auto dst_a = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();

    const uint32_t cid      = get_arg_val<uint32_t>(0);
    const uint32_t L        = get_arg_val<uint32_t>(1);
    const uint32_t h        = get_arg_val<uint32_t>(2);
    const uint32_t dst_addr = get_arg_val<uint32_t>(3);
#ifdef DF2_QKV_TM_PAR
    const uint32_t tm_start = get_arg_val<uint32_t>(4);
    const uint32_t tm_end   = tm_start + get_arg_val<uint32_t>(5);
#else
    constexpr uint32_t tm_start = 0u;
    constexpr uint32_t tm_end   = NT_M;
#endif

    if constexpr (ROLE == 0) {
        const auto kv = TensorAccessor(kv_a, get_common_arg_val<uint32_t>(0), TB);
        if (cid >= N_K) {
            CircularBuffer cv(cb_v);
            for (uint32_t tm = tm_start; tm < tm_end; tm++) {
                cv.reserve_back(4);
                const uint32_t p = cv.get_write_ptr();
                const uint32_t base = tm * KV_TILES + cid * 4u;
                for (uint32_t c = 0; c < 4; c++) {
                    noc_async_read(kv.get_noc_addr(base + c), p + c * TB, TB);
                }
                noc_async_read_barrier();
                cv.push_back(4);
            }
            return;
        }

        const auto cos_t = TensorAccessor(cos_a, get_common_arg_val<uint32_t>(1), TB);
        const auto sin_t = TensorAccessor(sin_a, get_common_arg_val<uint32_t>(2), TB);
        const auto kn_t  = TensorAccessor(kn_a,  get_common_arg_val<uint32_t>(3), TB);

        CircularBuffer cx(cb_x), cc(cb_c), cs(cb_s), cg(cb_g), c1(cb_ones);
        cg.reserve_back(4);
        c1.reserve_back(1);
        const uint32_t pg = cg.get_write_ptr();
        const uint32_t p1 = c1.get_write_ptr();
        for (uint32_t c = 0; c < 4; c++) {
            noc_async_read(kn_t.get_noc_addr(L * 4u + c), pg + c * TB, TB);
        }
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1);
        for (uint32_t w = 0; w < 512; w++) o32[w] = 0x3C003C00u;
        c1.push_back(1);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t c = 0; c < 4; c++) bcast_row0_to_all32(pg + c * TB);
        cg.push_back(4);

        for (uint32_t tm = tm_start; tm < tm_end; tm++) {
            cx.reserve_back(4);
            cc.reserve_back(4);
            cs.reserve_back(4);
            const uint32_t px = cx.get_write_ptr();
            const uint32_t pc = cc.get_write_ptr();
            const uint32_t ps = cs.get_write_ptr();
            const uint32_t base = tm * KV_TILES + cid * 4u;
            const uint32_t cs0  = tm * 4u;
            for (uint32_t c = 0; c < 4; c++) {
                noc_async_read(kv.get_noc_addr(base + c), px + c * TB, TB);
                noc_async_read(cos_t.get_noc_addr(cs0 + c), pc + c * TB, TB);
                noc_async_read(sin_t.get_noc_addr(cs0 + c), ps + c * TB, TB);
            }
            noc_async_read_barrier();
            cx.push_back(4);
            cc.push_back(4);
            cs.push_back(4);
        }
    } else {
        constexpr uint32_t POS_BYTES = 256u;
        const auto pt  = TensorAccessor(pos_a, get_common_arg_val<uint32_t>(4), POS_BYTES);
        const auto dst = TensorAccessor(dst_a, dst_addr, TB);

        const uint32_t p_pos = CircularBuffer(cb_pos).get_write_ptr();
        const uint32_t p_dst = CircularBuffer(cb_dst).get_write_ptr();

        noc_async_read(pt.get_noc_addr(0), p_pos, POS_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* pv = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pos);

        const uint32_t src_cb = (cid < N_K) ? cb_out : cb_v;
        CircularBuffer csrc(src_cb);

        for (uint32_t tm = tm_start; tm < tm_end; tm++) {
            csrc.wait_front(4);
            invalidate_l1_cache();
            const uint32_t p_src = csrc.get_read_ptr();
            for (uint32_t s = 0; s < S_PER_T; s++) {
                const uint32_t b = tm * S_PER_T + s;
                if (b >= B) continue;
                const uint32_t L0   = pv[2 * b];
                const uint32_t keep = pv[2 * b + 1];
                if (keep == 0u) continue;

                const uint32_t blk0 = L0 >> 5;
                const uint32_t blk1 = (L0 + keep - 1u) >> 5;
                const uint32_t p0_base = ((b * DF2_NKV + h) * NT_H + blk0) * 4u;
                const uint32_t p1_base = ((b * DF2_NKV + h) * NT_H + blk1) * 4u;

                for (uint32_t c = 0; c < 4; c++) {
                    noc_async_read(dst.get_noc_addr(p0_base + c), p_dst + c * TB, TB);
                }
                if (blk1 != blk0) {
                    for (uint32_t c = 0; c < 4; c++) {
                        noc_async_read(dst.get_noc_addr(p1_base + c), p_dst + (4u + c) * TB, TB);
                    }
                }
                noc_async_read_barrier();
                invalidate_l1_cache();

                for (uint32_t r = 0; r < keep; r++) {
                    const uint32_t srow = s * DF2_BLOCK_SZ + r;
                    const uint32_t pos = L0 + r;
                    const uint32_t blk_off = ((pos >> 5) == blk0) ? 0u : 4u;
                    const uint32_t drow = pos & 31u;
                    const uint32_t so0 = rowoff(srow, 0), so1 = rowoff(srow, 1);
                    const uint32_t do0 = rowoff(drow, 0), do1 = rowoff(drow, 1);
                    for (uint32_t c = 0; c < 4; c++) {
                        const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_src + c * TB + so0);
                        const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_src + c * TB + so1);
                        volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_dst + (blk_off + c) * TB + do0);
                        volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_dst + (blk_off + c) * TB + do1);
                        for (uint32_t w = 0; w < 8; w++) {
                            d0[w] = s0[w];
                            d1[w] = s1[w];
                        }
                    }
                }
                asm volatile("" ::: "memory");

                for (uint32_t c = 0; c < 4; c++) {
                    noc_async_write(p_dst + c * TB, dst.get_noc_addr(p0_base + c), TB);
                }
                if (blk1 != blk0) {
                    for (uint32_t c = 0; c < 4; c++) {
                        noc_async_write(p_dst + (4u + c) * TB, dst.get_noc_addr(p1_base + c), TB);
                    }
                }
#ifdef DF2_QKV_TM_PAR
                noc_async_writes_flushed();
#else
                noc_async_write_barrier();
#endif
            }
            csrc.pop_front(4);
        }
#ifdef DF2_QKV_TM_PAR
        noc_async_write_barrier();
#endif
    }
}
