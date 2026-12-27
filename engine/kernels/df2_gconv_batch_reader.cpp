// SPDX-License-Identifier: Apache-2.0
// df2_gconv_batch_reader.cpp: HT-core batched DFlash2 grouped_conv (+ optional 4-shard TP4 sum) for M = 32 * NT_M.
// Core c (0..HT-1) owns col-tile c across all NT_M row-tiles.
// Inside each 32-row tile, there are (32 / DF2_BLOCK_SZ) independent streams:
//   row 0 of each stream shifted = 0, rows 1..BSZ-1 = x[0..BSZ-2].
// When SUM_ND > 1 (e.g. 4 after RingAG4 [1, 4, M, H]), reads all SUM_ND rank shards per tm into cb_x0 and shifts each into cb_x1.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 8u
#endif
#ifndef DF2_HT
#define DF2_HT 64u
#endif
#ifndef DF2_PT
#define DF2_PT 4u
#endif
constexpr uint32_t cb_x0 = 0, cb_x1 = 1, cb_b0 = 2, cb_d0 = 3, cb_b1 = 4, cb_d1 = 5, cb_res = 6, cb_scr = 7;

void kernel_main() {
#ifdef DF2_SWIGLU_MODE
    // 1-op fused silu(gate) * up reader: reads gu [1, 1, 32*NT_M, 2*FF_LOC] (gate in [0..HT-1], up in [HT..2*HT-1])
    constexpr uint32_t NT_M = get_compile_time_arg_val(0);
    constexpr auto gua = TensorAccessorArgs<1>();
    const uint32_t c       = get_arg_val<uint32_t>(0);
    const uint32_t gu_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t tb = 2048u;
    const auto gu = TensorAccessor(gua, gu_addr, tb);
    CircularBuffer cx0(cb_x0), cx1(cb_x1);
    for (uint32_t tm = 0; tm < NT_M; tm++) {
        cx0.reserve_back(1);
        cx1.reserve_back(1);
        const uint32_t row_base = tm * (2u * DF2_HT);
        noc_async_read(gu.get_noc_addr(row_base + c),          cx0.get_write_ptr(), tb);
        noc_async_read(gu.get_noc_addr(row_base + DF2_HT + c), cx1.get_write_ptr(), tb);
        noc_async_read_barrier();
        cx0.push_back(1);
        cx1.push_back(1);
    }
#else
    constexpr uint32_t SIDE    = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(1);
    constexpr uint32_t NT_M    = get_compile_time_arg_val(2);
    constexpr uint32_t SUM_ND  = get_compile_time_arg_val(3);
    constexpr auto xa = TensorAccessorArgs<4>();
    constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ba = TensorAccessorArgs<pa.next_compile_time_args_offset()>();

    const uint32_t c      = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t r_addr = HAS_RES ? get_common_arg_val<uint32_t>(3) : 0;

    constexpr uint32_t tb = 2048;
    constexpr uint32_t NT_RANK = NT_M * DF2_HT;
    const auto xx = TensorAccessor(xa, x_addr, tb);
    const auto pp = TensorAccessor(pa, p_addr, tb);
    const auto bb = TensorAccessor(ba, b_addr, 128);

    CircularBuffer cx0(cb_x0), cx1(cb_x1), cb0(cb_b0), cd0(cb_d0), cb1(cb_b1), cd1(cb_d1), cscr(cb_scr);
    cscr.reserve_back(1);
    const uint32_t pscr = cscr.get_write_ptr();
    // scratch layout (2560 B): [0..511]=d0_top, [512..1023]=d0_bot, [1024..1535]=d1_top, [1536..2047]=d1_bot, [2048..2175]=base_pk

    // Read base_pk[c] ONCE and broadcast across all 4 faces (32 rows) of cb_b0 / cb_b1
    cb0.reserve_back(1);
    cb1.reserve_back(1);
    noc_async_read(bb.get_noc_addr(c), pscr + 2048, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();

    volatile tt_l1_ptr uint32_t* bp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pscr + 2048);
    volatile tt_l1_ptr uint32_t* b0_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb0.get_write_ptr());
    volatile tt_l1_ptr uint32_t* b0_f1 = b0_f0 + 128;
    volatile tt_l1_ptr uint32_t* b0_f2 = b0_f0 + 256;
    volatile tt_l1_ptr uint32_t* b0_f3 = b0_f0 + 384;
    volatile tt_l1_ptr uint32_t* b1_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb1.get_write_ptr());
    volatile tt_l1_ptr uint32_t* b1_f1 = b1_f0 + 128;
    volatile tt_l1_ptr uint32_t* b1_f2 = b1_f0 + 256;
    volatile tt_l1_ptr uint32_t* b1_f3 = b1_f0 + 384;
    for (uint32_t t = 0; t < 16; t++) {
        const uint32_t off = t * 8;
        #pragma GCC unroll 8
        for (uint32_t w = 0; w < 8; w++) {
            const uint32_t v00 = bp[w], v01 = bp[8 + w], v10 = bp[16 + w], v11 = bp[24 + w];
            b0_f0[off + w] = v00; b0_f2[off + w] = v00;
            b0_f1[off + w] = v01; b0_f3[off + w] = v01;
            b1_f0[off + w] = v10; b1_f2[off + w] = v10;
            b1_f1[off + w] = v11; b1_f3[off + w] = v11;
        }
    }
    cb0.push_back(1);
    cb1.push_back(1);

    const uint32_t dt = c >> 4;
    const uint32_t col0 = (c << 1) & 31;
    const uint32_t face_off = (col0 >> 4) * 512;
    const uint32_t col_in_face = col0 & 15;

    for (uint32_t tm = 0; tm < NT_M; tm++) {
        cx0.reserve_back(SUM_ND);
        cx1.reserve_back(SUM_ND);
        cd0.reserve_back(1);
        cd1.reserve_back(1);

        const uint32_t px0 = cx0.get_write_ptr();
        const uint32_t x_tid = tm * DF2_HT + c;
        const uint32_t p0_tid = tm * (4u * DF2_PT) + SIDE * (2u * DF2_PT) + dt;
        const uint32_t p1_tid = tm * (4u * DF2_PT) + SIDE * (2u * DF2_PT) + DF2_PT + dt;

        if constexpr (SUM_ND > 1) {
            for (uint32_t rk = 0; rk < SUM_ND; rk++) {
                noc_async_read(xx.get_noc_addr(rk * NT_RANK + x_tid), px0 + rk * tb, tb);
            }
        } else {
            noc_async_read(xx.get_noc_addr(x_tid), px0, tb);
        }
        noc_async_read(pp.get_noc_addr(p0_tid, face_off),        pscr,        512);
        noc_async_read(pp.get_noc_addr(p0_tid, face_off + 1024), pscr + 512,  512);
        noc_async_read(pp.get_noc_addr(p1_tid, face_off),        pscr + 1024, 512);
        noc_async_read(pp.get_noc_addr(p1_tid, face_off + 1024), pscr + 1536, 512);

        if constexpr (HAS_RES) {
            constexpr auto ra = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
            CircularBuffer cres(cb_res);
            cres.reserve_back(1);
            const auto rr = TensorAccessor(ra, r_addr, tb);
            noc_async_read(rr.get_noc_addr(x_tid), cres.get_write_ptr(), tb);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        // Shift x independently per BSZ-row stream inside each 32x32 tile (for all SUM_ND shards)
        const uint32_t px1 = cx1.get_write_ptr();
#ifdef DF2_GCONV_V2
        // Hardware local-NOC DMA shift overlapped with CPU d0/d1 broadcast (100% bit-exact, zero scalar copy!)
        const uint64_t zeros_addr = get_noc_addr(MEM_ZEROS_BASE);
        constexpr uint32_t BSZ = DF2_BLOCK_SZ;
        constexpr uint32_t SUBS = 16u / BSZ;
        constexpr uint32_t SHIFT_B = (BSZ - 1u) * 32u;
        for (uint32_t rk = 0; rk < SUM_ND; rk++) {
            const uint32_t s_base = px0 + rk * tb;
            const uint32_t d_base = px1 + rk * tb;
            for (uint32_t f = 0; f < 4u; f++) {
                const uint32_t sf = s_base + f * 512u;
                const uint32_t df = d_base + f * 512u;
                for (uint32_t sub = 0; sub < SUBS; sub++) {
                    const uint32_t r0_b = sub * (BSZ * 32u);
                    noc_async_read(zeros_addr, df + r0_b, 32u);
                    noc_async_read(get_noc_addr(sf + r0_b), df + r0_b + 32u, SHIFT_B);
                }
            }
        }
        // Broadcast d0 / d1 across cols while local NOC DMA shifts px0 -> px1 in parallel!
        uint32_t* d0_u = reinterpret_cast<uint32_t*>(cd0.get_write_ptr());
        uint32_t* d1_u = reinterpret_cast<uint32_t*>(cd1.get_write_ptr());
        for (uint32_t half = 0; half < 2; half++) {
            const volatile tt_l1_ptr uint16_t* s_d0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pscr + half * 512);
            const volatile tt_l1_ptr uint16_t* s_d1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pscr + 1024 + half * 512);
            const uint32_t f0 = half * 256;
            const uint32_t f1 = f0 + 128;
            for (uint32_t t = 0; t < 16; t++) {
                const uint32_t idx = t * 16 + col_in_face;
                const uint32_t v00 = s_d0[idx], v01 = s_d0[idx + 1];
                const uint32_t v10 = s_d1[idx], v11 = s_d1[idx + 1];
                const uint32_t w00 = v00 | (v00 << 16), w01 = v01 | (v01 << 16);
                const uint32_t w10 = v10 | (v10 << 16), w11 = v11 | (v11 << 16);
                const uint32_t off = t * 8;
                #pragma GCC unroll 8
                for (uint32_t w = 0; w < 8; w++) {
                    d0_u[f0 + off + w] = w00;
                    d0_u[f1 + off + w] = w01;
                    d1_u[f0 + off + w] = w10;
                    d1_u[f1 + off + w] = w11;
                }
            }
        }
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");
        cx0.push_back(SUM_ND);
        cx1.push_back(SUM_ND);
        if constexpr (HAS_RES) {
            CircularBuffer(cb_res).push_back(1);
        }
        cd0.push_back(1);
        cd1.push_back(1);
#else
        for (uint32_t rk = 0; rk < SUM_ND; rk++) {
            volatile tt_l1_ptr uint32_t* x0_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(px0 + rk * tb);
            volatile tt_l1_ptr uint32_t* x1_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(px1 + rk * tb);
            for (uint32_t half = 0; half < 2; half++) {
                const uint32_t f0 = half * 256;
                const uint32_t f1 = f0 + 128;
                constexpr uint32_t BSZ = DF2_BLOCK_SZ;
                constexpr uint32_t SUBS = 16u / BSZ;
                for (uint32_t sub = 0; sub < SUBS; sub++) {
                    const uint32_t r0 = sub * (BSZ * 8u);
                    #pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8; w++) {
                        x1_u[f0 + r0 + w] = 0;
                        x1_u[f1 + r0 + w] = 0;
                    }
                    for (uint32_t t = 1; t < BSZ; t++) {
                        const uint32_t dst_w = r0 + t * 8, src_w = r0 + (t - 1) * 8;
                        #pragma GCC unroll 8
                        for (uint32_t w = 0; w < 8; w++) {
                            x1_u[f0 + dst_w + w] = x0_u[f0 + src_w + w];
                            x1_u[f1 + dst_w + w] = x0_u[f1 + src_w + w];
                        }
                    }
                }
            }
        }
        cx0.push_back(SUM_ND);
        cx1.push_back(SUM_ND);
        if constexpr (HAS_RES) {
            CircularBuffer(cb_res).push_back(1);
        }

        // Broadcast d0 / d1 across cols for all 32 rows (top 16 -> Face 0/1, bot 16 -> Face 2/3)
        volatile tt_l1_ptr uint32_t* d0_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd0.get_write_ptr());
        volatile tt_l1_ptr uint32_t* d1_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd1.get_write_ptr());
        for (uint32_t half = 0; half < 2; half++) {
            volatile tt_l1_ptr uint16_t* s_d0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pscr + half * 512);
            volatile tt_l1_ptr uint16_t* s_d1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pscr + 1024 + half * 512);
            const uint32_t f0 = half * 256;
            const uint32_t f1 = f0 + 128;
            for (uint32_t t = 0; t < 16; t++) {
                const uint32_t idx = t * 16 + col_in_face;
                const uint32_t v00 = s_d0[idx], v01 = s_d0[idx + 1];
                const uint32_t v10 = s_d1[idx], v11 = s_d1[idx + 1];
                const uint32_t w00 = v00 | (v00 << 16), w01 = v01 | (v01 << 16);
                const uint32_t w10 = v10 | (v10 << 16), w11 = v11 | (v11 << 16);
                const uint32_t off = t * 8;
                #pragma GCC unroll 8
                for (uint32_t w = 0; w < 8; w++) {
                    d0_u[f0 + off + w] = w00;
                    d0_u[f1 + off + w] = w01;
                    d1_u[f0 + off + w] = w10;
                    d1_u[f1 + off + w] = w11;
                }
            }
        }
        cd0.push_back(1);
        cd1.push_back(1);
#endif
    }
#endif
}
