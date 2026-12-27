// SPDX-License-Identifier: Apache-2.0
// df2_rmsn80_mt_dm.cpp: 80-core (0,0)..(7,9) harvesting-safe multi-tile RMSNorm DM kernel (H=2560, M=32*NT_M).
// 2-stage reduction: 10 row-leaders (0,y) sum 8 cores/row -> root (0,0) sums 10 row-leaders -> 2-rect physical mcast.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t CB_X         = 0;
constexpr uint32_t CB_NW        = 1;
constexpr uint32_t CB_PART      = 4;
constexpr uint32_t CB_ROW_G     = 5;
constexpr uint32_t CB_RSUM      = 6;
constexpr uint32_t CB_COL_G     = 7;
constexpr uint32_t CB_RSQRT_SRC = 8;
constexpr uint32_t CB_RSQRT     = 9;
constexpr uint32_t CB_XNW       = 10;
constexpr uint32_t CB_OUT       = 16;

constexpr uint32_t TB     = 2048u;
constexpr uint32_t TB_F32 = 4096u;
constexpr uint32_t HT     = 80u;

FORCE_INLINE uint64_t mcast_rect_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    return (noc_index == 1)
        ? get_noc_multicast_addr(x1, y1, x0, y0, addr)
        : get_noc_multicast_addr(x0, y0, x1, y1, addr);
}

void kernel_main() {
    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr uint32_t NT_M      = get_compile_time_arg_val(1);
    constexpr auto x_a   = TensorAccessorArgs<2>();
    constexpr auto nw_a  = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto out_a = TensorAccessorArgs<nw_a.next_compile_time_args_offset()>();

    const uint32_t x_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t nw_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t rt_x     = get_common_arg_val<uint32_t>(3);
    const uint32_t rt_y     = get_common_arg_val<uint32_t>(4);
    const uint32_t xaA      = get_common_arg_val<uint32_t>(5);
    const uint32_t yaA      = get_common_arg_val<uint32_t>(6);
    const uint32_t xbA      = get_common_arg_val<uint32_t>(7);
    const uint32_t ybA      = get_common_arg_val<uint32_t>(8);
    const uint32_t nA       = get_common_arg_val<uint32_t>(9);
    const uint32_t xaB      = get_common_arg_val<uint32_t>(10);
    const uint32_t yaB      = get_common_arg_val<uint32_t>(11);
    const uint32_t xbB      = get_common_arg_val<uint32_t>(12);
    const uint32_t ybB      = get_common_arg_val<uint32_t>(13);
    const uint32_t nB       = get_common_arg_val<uint32_t>(14);

    const uint32_t c    = get_arg_val<uint32_t>(0);
    const uint32_t rl_x = get_arg_val<uint32_t>(1);
    const uint32_t rl_y = get_arg_val<uint32_t>(2);

    const uint32_t lx = c & 7u;
    const uint32_t ly = c >> 3;
    const bool is_rl   = (lx == 0u);
    const bool is_root = (c == 0u);

    if constexpr (IS_WRITER == 0) {
        const auto xT  = TensorAccessor(x_a,  x_addr,  TB);
        const auto nwT = TensorAccessor(nw_a, nw_addr, TB);

        // Load norm_w[c] ONCE and broadcast row 0 to all 32 rows (Face 0->0,2; Face 1->1,3)
        cb_reserve_back(CB_NW, 1);
        const uint32_t p_nw = get_write_ptr(CB_NW);
        noc_async_read(nwT.get_noc_addr(c), p_nw, TB);
        noc_async_read_barrier();
        invalidate_l1_cache();

        volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_nw);
        volatile tt_l1_ptr uint32_t* f1 = f0 + 128u;
        volatile tt_l1_ptr uint32_t* f2 = f0 + 256u;
        volatile tt_l1_ptr uint32_t* f3 = f0 + 384u;
        uint32_t w0[8], w1[8];
        #pragma GCC unroll 8
        for (uint32_t w = 0; w < 8u; ++w) {
            w0[w] = f0[w];
            w1[w] = f1[w];
        }
        for (uint32_t t = 0; t < 16u; ++t) {
            const uint32_t off = t * 8u;
            #pragma GCC unroll 8
            for (uint32_t w = 0; w < 8u; ++w) {
                f0[off + w] = w0[w];
                f2[off + w] = w0[w];
                f1[off + w] = w1[w];
                f3[off + w] = w1[w];
            }
        }
        asm volatile("fence" ::: "memory");
        cb_push_back(CB_NW, 1);

        for (uint32_t tm = 0; tm < NT_M; ++tm) {
            cb_reserve_back(CB_X, 1);
            noc_async_read(xT.get_noc_addr(tm * HT + c), get_write_ptr(CB_X), TB);
            noc_async_read_barrier();
            cb_push_back(CB_X, 1);
        }
    } else {
        const auto outT = TensorAccessor(out_a, out_addr, TB);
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

            // Stage 4: write normalized output tile
            cb_wait_front(CB_OUT, 1);
            noc_async_write(get_read_ptr(CB_OUT), outT.get_noc_addr(tm * HT + c), TB);
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, 1);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
