// SPDX-License-Identifier: Apache-2.0
// df2_gconv_rmsn_batch_dm.cpp: 80-core (0,0)..(7,9) fused [RingAG4] + Sum4 + GroupedConv + ResidualAdd + RMSNorm DM kernel!
// Loads base_pk[c] and norm_w[c] ONCE into L1 across all NT_M tiles.
// Under DF2_FUSE_AG4: reads my_rank directly from x_loc (zero local copy!), overlaps proj/res/my_rank reads + d0/d1
// broadcast with EDM fabric transfer, waits on SEM_AG >= tm + 1, then reads 3 remote ranks from L1 o_t!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 8u
#endif
#ifndef DF2_HT
#define DF2_HT 80u
#endif
#ifndef DF2_PT
#define DF2_PT 5u
#endif

constexpr uint32_t CB_X0        = 0;
constexpr uint32_t CB_X1        = 1;
constexpr uint32_t CB_B0        = 2;
constexpr uint32_t CB_D0        = 3;
constexpr uint32_t CB_B1        = 4;
constexpr uint32_t CB_D1        = 5;
constexpr uint32_t CB_RES       = 6;
constexpr uint32_t CB_SCR       = 7;
constexpr uint32_t CB_NW        = 8;
constexpr uint32_t CB_XNORM     = 10;
constexpr uint32_t CB_PART      = 12;
constexpr uint32_t CB_ROW_G     = 13;
constexpr uint32_t CB_RSUM      = 14;
constexpr uint32_t CB_COL_G     = 15;
constexpr uint32_t CB_RES_OUT   = 16;
constexpr uint32_t CB_RSQRT_SRC = 17;
constexpr uint32_t CB_RSQRT     = 18;
constexpr uint32_t CB_XNW       = 19;
constexpr uint32_t CB_H_OUT     = 20;

constexpr uint32_t TB     = 2048u;
constexpr uint32_t TB_F32 = 4096u;

FORCE_INLINE uint64_t mcast_rect_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    return (noc_index == 1)
        ? get_noc_multicast_addr(x1, y1, x0, y0, addr)
        : get_noc_multicast_addr(x0, y0, x1, y1, addr);
}

void kernel_main() {
    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr uint32_t SIDE      = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_RES   = get_compile_time_arg_val(2);
    constexpr uint32_t WRITE_RES = get_compile_time_arg_val(3);
    constexpr uint32_t NT_M      = get_compile_time_arg_val(4);
    constexpr uint32_t SUM_ND    = get_compile_time_arg_val(5);

    constexpr auto x_a    = TensorAccessorArgs<6>();
    constexpr auto p_a    = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto b_a    = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();
    constexpr auto r_a    = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();
    constexpr auto nw_a   = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto ro_a   = TensorAccessorArgs<nw_a.next_compile_time_args_offset()>();
    constexpr auto ho_a   = TensorAccessorArgs<ro_a.next_compile_time_args_offset()>();
#ifdef DF2_FUSE_AG4
    constexpr auto xloc_a = TensorAccessorArgs<ho_a.next_compile_time_args_offset()>();
#endif

    const uint32_t x_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr    = get_common_arg_val<uint32_t>(2);
    const uint32_t r_addr    = get_common_arg_val<uint32_t>(3);
    const uint32_t nw_addr   = get_common_arg_val<uint32_t>(4);
    const uint32_t ro_addr   = get_common_arg_val<uint32_t>(5);
    const uint32_t ho_addr   = get_common_arg_val<uint32_t>(6);
    const uint32_t rt_x      = get_common_arg_val<uint32_t>(7);
    const uint32_t rt_y      = get_common_arg_val<uint32_t>(8);
    const uint32_t xaA       = get_common_arg_val<uint32_t>(9);
    const uint32_t yaA       = get_common_arg_val<uint32_t>(10);
    const uint32_t xbA       = get_common_arg_val<uint32_t>(11);
    const uint32_t ybA       = get_common_arg_val<uint32_t>(12);
    const uint32_t nA        = get_common_arg_val<uint32_t>(13);
    const uint32_t xaB       = get_common_arg_val<uint32_t>(14);
    const uint32_t yaB       = get_common_arg_val<uint32_t>(15);
    const uint32_t xbB       = get_common_arg_val<uint32_t>(16);
    const uint32_t ybB       = get_common_arg_val<uint32_t>(17);
    const uint32_t nB        = get_common_arg_val<uint32_t>(18);
#ifdef DF2_FUSE_AG4
    const uint32_t xloc_addr = get_common_arg_val<uint32_t>(19);
    const uint32_t my_rank   = get_common_arg_val<uint32_t>(20);
#endif

    const uint32_t c    = get_arg_val<uint32_t>(0);
    const uint32_t rl_x = get_arg_val<uint32_t>(1);
    const uint32_t rl_y = get_arg_val<uint32_t>(2);

    const uint32_t lx = c & 7u;
    const uint32_t ly = c >> 3;
    const bool is_rl   = (lx == 0u);
    const bool is_root = (c == 0u);

    if constexpr (IS_WRITER == 0) {
        constexpr uint32_t NT_RANK = NT_M * DF2_HT;
        const auto xx  = TensorAccessor(x_a,  x_addr,  TB);
        const auto pp  = TensorAccessor(p_a,  p_addr,  TB);
        const auto bb  = TensorAccessor(b_a,  b_addr,  128u);
        const auto nwT = TensorAccessor(nw_a, nw_addr, TB);
#ifdef DF2_FUSE_AG4
        const auto xloc = TensorAccessor(xloc_a, xloc_addr, TB);
        volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
#endif

        cb_reserve_back(CB_SCR, 1);
        const uint32_t pscr = get_write_ptr(CB_SCR);

        // 1. Load base_pk[c] and norm_w[c] ONCE into L1
        cb_reserve_back(CB_B0, 1);
        cb_reserve_back(CB_B1, 1);
        cb_reserve_back(CB_NW, 1);
        const uint32_t p_nw = get_write_ptr(CB_NW);
        noc_async_read(bb.get_noc_addr(c), pscr + 2048u, 128u);
        noc_async_read(nwT.get_noc_addr(c), p_nw, TB);
        noc_async_read_barrier();
        invalidate_l1_cache();

        // Broadcast base_pk[c] -> CB_B0 / CB_B1
        volatile tt_l1_ptr uint32_t* bp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pscr + 2048u);
        volatile tt_l1_ptr uint32_t* b0_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_B0));
        volatile tt_l1_ptr uint32_t* b0_f1 = b0_f0 + 128u;
        volatile tt_l1_ptr uint32_t* b0_f2 = b0_f0 + 256u;
        volatile tt_l1_ptr uint32_t* b0_f3 = b0_f0 + 384u;
        volatile tt_l1_ptr uint32_t* b1_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_B1));
        volatile tt_l1_ptr uint32_t* b1_f1 = b1_f0 + 128u;
        volatile tt_l1_ptr uint32_t* b1_f2 = b1_f0 + 256u;
        volatile tt_l1_ptr uint32_t* b1_f3 = b1_f0 + 384u;
        for (uint32_t t = 0; t < 16u; ++t) {
            const uint32_t off = t * 8u;
            #pragma GCC unroll 8
            for (uint32_t w = 0; w < 8u; ++w) {
                const uint32_t v00 = bp[w], v01 = bp[8u + w], v10 = bp[16u + w], v11 = bp[24u + w];
                b0_f0[off + w] = v00; b0_f2[off + w] = v00;
                b0_f1[off + w] = v01; b0_f3[off + w] = v01;
                b1_f0[off + w] = v10; b1_f2[off + w] = v10;
                b1_f1[off + w] = v11; b1_f3[off + w] = v11;
            }
        }
        // Broadcast norm_w[c] row 0 -> all 32 rows of CB_NW
        volatile tt_l1_ptr uint32_t* nf0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_nw);
        volatile tt_l1_ptr uint32_t* nf1 = nf0 + 128u;
        volatile tt_l1_ptr uint32_t* nf2 = nf0 + 256u;
        volatile tt_l1_ptr uint32_t* nf3 = nf0 + 384u;
        uint32_t w0[8], w1[8];
        #pragma GCC unroll 8
        for (uint32_t w = 0; w < 8u; ++w) {
            w0[w] = nf0[w];
            w1[w] = nf1[w];
        }
        for (uint32_t t = 0; t < 16u; ++t) {
            const uint32_t off = t * 8u;
            #pragma GCC unroll 8
            for (uint32_t w = 0; w < 8u; ++w) {
                nf0[off + w] = w0[w]; nf2[off + w] = w0[w];
                nf1[off + w] = w1[w]; nf3[off + w] = w1[w];
            }
        }
        asm volatile("fence" ::: "memory");
        cb_push_back(CB_B0, 1);
        cb_push_back(CB_B1, 1);
        cb_push_back(CB_NW, 1);

        const uint32_t dt = c >> 4;
        const uint32_t col0 = (c << 1) & 31u;
        const uint32_t face_off = (col0 >> 4) * 512u;
        const uint32_t col_in_face = col0 & 15u;
        const uint64_t zeros_addr = get_noc_addr(MEM_ZEROS_BASE);
        constexpr uint32_t BSZ = DF2_BLOCK_SZ;
        constexpr uint32_t SUBS = 16u / BSZ;
        constexpr uint32_t SHIFT_B = (BSZ - 1u) * 32u;

        for (uint32_t tm = 0; tm < NT_M; ++tm) {
            cb_reserve_back(CB_X0, SUM_ND);
            cb_reserve_back(CB_X1, SUM_ND);
            cb_reserve_back(CB_D0, 1);
            cb_reserve_back(CB_D1, 1);
            if constexpr (HAS_RES) {
                cb_reserve_back(CB_RES, 1);
            }

            const uint32_t px0 = get_write_ptr(CB_X0);
            const uint32_t px1 = get_write_ptr(CB_X1);
            const uint32_t x_tid = tm * DF2_HT + c;
            const uint32_t p0_tid = tm * (4u * DF2_PT) + SIDE * (2u * DF2_PT) + dt;
            const uint32_t p1_tid = tm * (4u * DF2_PT) + SIDE * (2u * DF2_PT) + DF2_PT + dt;

            // Read proj + res (+ my_rank local input under DF2_FUSE_AG4, or all x under non-AG4)
            noc_async_read(pp.get_noc_addr(p0_tid, face_off),          pscr,          512u);
            noc_async_read(pp.get_noc_addr(p0_tid, face_off + 1024u),  pscr + 512u,   512u);
            noc_async_read(pp.get_noc_addr(p1_tid, face_off),          pscr + 1024u,  512u);
            noc_async_read(pp.get_noc_addr(p1_tid, face_off + 1024u),  pscr + 1536u,  512u);
            if constexpr (HAS_RES) {
                const auto rr = TensorAccessor(r_a, r_addr, TB);
                noc_async_read(rr.get_noc_addr(x_tid), get_write_ptr(CB_RES), TB);
            }
#ifdef DF2_FUSE_AG4
            // Read my_rank directly from ag4_in (zero EDM local copy!) while EDMs transfer remote ranks!
            noc_async_read(xloc.get_noc_addr(x_tid), px0 + my_rank * TB, TB);
            noc_async_read_barrier();
            invalidate_l1_cache();

            // Overlap d0/d1 broadcast AND my_rank local-NOC shift with EDM fabric transfer!
            {
                const uint32_t s_base = px0 + my_rank * TB;
                const uint32_t d_base = px1 + my_rank * TB;
                for (uint32_t f = 0; f < 4u; ++f) {
                    const uint32_t sf = s_base + f * 512u;
                    const uint32_t df = d_base + f * 512u;
                    for (uint32_t sub = 0; sub < SUBS; ++sub) {
                        const uint32_t r0_b = sub * (BSZ * 32u);
                        noc_async_read(zeros_addr, df + r0_b, 32u);
                        noc_async_read(get_noc_addr(sf + r0_b), df + r0_b + 32u, SHIFT_B);
                    }
                }
            }
            volatile tt_l1_ptr uint32_t* d0_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_D0));
            volatile tt_l1_ptr uint32_t* d1_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_D1));
            for (uint32_t half = 0; half < 2u; ++half) {
                const volatile tt_l1_ptr uint16_t* s_d0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pscr + half * 512u);
                const volatile tt_l1_ptr uint16_t* s_d1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pscr + 1024u + half * 512u);
                const uint32_t f0 = half * 256u;
                const uint32_t f1 = f0 + 128u;
                for (uint32_t t = 0; t < 16u; ++t) {
                    const uint32_t idx = t * 16u + col_in_face;
                    const uint32_t v00 = s_d0[idx], v01 = s_d0[idx + 1u];
                    const uint32_t v10 = s_d1[idx], v11 = s_d1[idx + 1u];
                    const uint32_t w00 = v00 | (v00 << 16), w01 = v01 | (v01 << 16);
                    const uint32_t w10 = v10 | (v10 << 16), w11 = v11 | (v11 << 16);
                    const uint32_t off = t * 8u;
                    #pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8u; ++w) {
                        d0_u[f0 + off + w] = w00;
                        d0_u[f1 + off + w] = w01;
                        d1_u[f0 + off + w] = w10;
                        d1_u[f1 + off + w] = w11;
                    }
                }
            }
            // Wait for 3 remote ranks of tile tm to land in o_t, then read + local-NOC shift them!
            noc_semaphore_wait_min(sem_ag, tm + 1u);
            for (uint32_t rk = 0; rk < SUM_ND; ++rk) {
                if (rk == my_rank) continue;
                noc_async_read(xx.get_noc_addr(rk * NT_RANK + x_tid), px0 + rk * TB, TB);
            }
            noc_async_read_barrier();
            for (uint32_t rk = 0; rk < SUM_ND; ++rk) {
                if (rk == my_rank) continue;
                const uint32_t s_base = px0 + rk * TB;
                const uint32_t d_base = px1 + rk * TB;
                for (uint32_t f = 0; f < 4u; ++f) {
                    const uint32_t sf = s_base + f * 512u;
                    const uint32_t df = d_base + f * 512u;
                    for (uint32_t sub = 0; sub < SUBS; ++sub) {
                        const uint32_t r0_b = sub * (BSZ * 32u);
                        noc_async_read(zeros_addr, df + r0_b, 32u);
                        noc_async_read(get_noc_addr(sf + r0_b), df + r0_b + 32u, SHIFT_B);
                    }
                }
            }
            noc_async_read_barrier();
            asm volatile("fence" ::: "memory");
#else
            if constexpr (SUM_ND > 1) {
                for (uint32_t rk = 0; rk < SUM_ND; ++rk) {
                    noc_async_read(xx.get_noc_addr(rk * NT_RANK + x_tid), px0 + rk * TB, TB);
                }
            } else {
                noc_async_read(xx.get_noc_addr(x_tid), px0, TB);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            // Hardware local-NOC DMA shift overlapped with CPU d0/d1 broadcast
            for (uint32_t rk = 0; rk < SUM_ND; ++rk) {
                const uint32_t s_base = px0 + rk * TB;
                const uint32_t d_base = px1 + rk * TB;
                for (uint32_t f = 0; f < 4u; ++f) {
                    const uint32_t sf = s_base + f * 512u;
                    const uint32_t df = d_base + f * 512u;
                    for (uint32_t sub = 0; sub < SUBS; ++sub) {
                        const uint32_t r0_b = sub * (BSZ * 32u);
                        noc_async_read(zeros_addr, df + r0_b, 32u);
                        noc_async_read(get_noc_addr(sf + r0_b), df + r0_b + 32u, SHIFT_B);
                    }
                }
            }
            volatile tt_l1_ptr uint32_t* d0_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_D0));
            volatile tt_l1_ptr uint32_t* d1_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_D1));
            for (uint32_t half = 0; half < 2u; ++half) {
                const volatile tt_l1_ptr uint16_t* s_d0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pscr + half * 512u);
                const volatile tt_l1_ptr uint16_t* s_d1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pscr + 1024u + half * 512u);
                const uint32_t f0 = half * 256u;
                const uint32_t f1 = f0 + 128u;
                for (uint32_t t = 0; t < 16u; ++t) {
                    const uint32_t idx = t * 16u + col_in_face;
                    const uint32_t v00 = s_d0[idx], v01 = s_d0[idx + 1u];
                    const uint32_t v10 = s_d1[idx], v11 = s_d1[idx + 1u];
                    const uint32_t w00 = v00 | (v00 << 16), w01 = v01 | (v01 << 16);
                    const uint32_t w10 = v10 | (v10 << 16), w11 = v11 | (v11 << 16);
                    const uint32_t off = t * 8u;
                    #pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8u; ++w) {
                        d0_u[f0 + off + w] = w00;
                        d0_u[f1 + off + w] = w01;
                        d1_u[f0 + off + w] = w10;
                        d1_u[f1 + off + w] = w11;
                    }
                }
            }
            noc_async_read_barrier();
            asm volatile("fence" ::: "memory");
#endif
            cb_push_back(CB_X0, SUM_ND);
            cb_push_back(CB_X1, SUM_ND);
            if constexpr (HAS_RES) {
                cb_push_back(CB_RES, 1);
            }
            cb_push_back(CB_D0, 1);
            cb_push_back(CB_D1, 1);
        }
    } else {
        const auto roT = TensorAccessor(ro_a, ro_addr, TB);
        const auto hoT = TensorAccessor(ho_a, ho_addr, TB);

        const uint32_t sem_row_addr = get_semaphore(0);
        const uint32_t sem_col_addr = get_semaphore(1);
        const uint32_t sem_rsq_addr = get_semaphore(2);
        volatile tt_l1_ptr uint32_t* sem_row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_row_addr);
        volatile tt_l1_ptr uint32_t* sem_col = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_col_addr);
        volatile tt_l1_ptr uint32_t* sem_rsq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rsq_addr);

        const uint32_t row_g_base = get_write_ptr(CB_ROW_G);
        const uint32_t col_g_base = get_write_ptr(CB_COL_G);
        const uint32_t rsq_base   = get_write_ptr(CB_RSQRT);

        for (uint32_t tm = 0; tm < NT_M; ++tm) {
            const uint32_t slot = tm & 1u;
            const uint32_t tid = tm * DF2_HT + c;

            // Launch residual_out write asynchronously (overlaps x^2 + matmul(ones)!)
            if constexpr (WRITE_RES) {
                cb_wait_front(CB_RES_OUT, 1);
                noc_async_write(get_read_ptr(CB_RES_OUT), roT.get_noc_addr(tid), TB);
            }

            // Stage 1: send partial sum-of-squares tile (fp32) to row leader (0, y)
            if (is_rl) {
                cb_reserve_back(CB_ROW_G, 8);
            }
            cb_wait_front(CB_PART, 1);
            noc_async_write(
                get_read_ptr(CB_PART),
                get_noc_addr(rl_x, rl_y, row_g_base + (slot * 8u + lx) * TB_F32),
                TB_F32);
            noc_async_write_barrier();
            cb_pop_front(CB_PART, 1);
            if constexpr (WRITE_RES) {
                cb_pop_front(CB_RES_OUT, 1);
            }

            if (!is_rl) {
                noc_semaphore_inc(get_noc_addr(rl_x, rl_y, sem_row_addr), 1u);
            } else {
                noc_semaphore_wait_min(sem_row, 7u * (tm + 1u));
                cb_push_back(CB_ROW_G, 8);

                // Stage 2: send row-sum tile (fp32) to root (0, 0)
                if (is_root) {
                    cb_reserve_back(CB_COL_G, 10);
                }
                cb_wait_front(CB_RSUM, 1);
                noc_async_write(
                    get_read_ptr(CB_RSUM),
                    get_noc_addr(rt_x, rt_y, col_g_base + (slot * 10u + ly) * TB_F32),
                    TB_F32);
                noc_async_write_barrier();
                cb_pop_front(CB_RSUM, 1);

                if (!is_root) {
                    noc_semaphore_inc(get_noc_addr(rt_x, rt_y, sem_col_addr), 1u);
                } else {
                    noc_semaphore_wait_min(sem_col, 9u * (tm + 1u));
                    cb_push_back(CB_COL_G, 10);
                }
            }

            // Stage 3: 2-rect physical multicast of fp32 rsqrt tile from root (0, 0) to all 80 workers
            if (is_root) {
                cb_wait_front(CB_RSQRT_SRC, 1);
                const uint32_t p_rsq = get_read_ptr(CB_RSQRT_SRC);
                cb_reserve_back(CB_RSQRT, 1);
                const uint32_t rsq_dst = rsq_base + slot * TB_F32;
                noc_async_write(p_rsq, get_noc_addr(rt_x, rt_y, rsq_dst), TB_F32);
                if (nA > 1u) {
                    noc_async_write_multicast(p_rsq, mcast_rect_addr(xaA, yaA, xbA, ybA, rsq_dst), TB_F32, nA - 1u);
                }
                if (nB > 0u) {
                    noc_async_write_multicast(p_rsq, mcast_rect_addr(xaB, yaB, xbB, ybB, rsq_dst), TB_F32, nB);
                }
                noc_async_write_barrier();
                cb_pop_front(CB_RSQRT_SRC, 1);
                cb_push_back(CB_RSQRT, 1);

                *sem_rsq = tm + 1u;
                asm volatile("fence" ::: "memory");
                if (nA > 1u) {
                    noc_semaphore_set_multicast(sem_rsq_addr, mcast_rect_addr(xaA, yaA, xbA, ybA, sem_rsq_addr), nA - 1u);
                }
                if (nB > 0u) {
                    noc_semaphore_set_multicast(sem_rsq_addr, mcast_rect_addr(xaB, yaB, xbB, ybB, sem_rsq_addr), nB);
                }
                noc_async_write_barrier();
            } else {
                cb_reserve_back(CB_RSQRT, 1);
                noc_semaphore_wait_min(sem_rsq, tm + 1u);
                cb_push_back(CB_RSQRT, 1);
            }

            // Stage 4: write normalized h_next tile
            cb_wait_front(CB_H_OUT, 1);
            noc_async_write(get_read_ptr(CB_H_OUT), hoT.get_noc_addr(tid), TB);
            noc_async_writes_flushed();
            cb_pop_front(CB_H_OUT, 1);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
