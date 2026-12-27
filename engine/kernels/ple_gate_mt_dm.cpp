// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ple_gate_mt_dm.cpp: 80-core (10x8) fused DevPLE gate + rms_norm(gv4)*nc DM!
//   Replaces all 21 pre-conv TTNN ops in _run_dev_ple_mt with ONE single 80-core program!
//   - Core (x, y) on (0,0)..(9,7) has c = y * 10 + x (0..79) and owns col-tile c across HC=4 & MT.
//   - DM1 (ROLE=1, NOC_1): loads static wkq[0..3, c] and nc[0..3, c] ONCE, streams pv[mt, c]
//     (read ONCE per mt, reused across s=0..3!), h[s, mt, c], pk[mt, s*80+c], and writes gv4 & gvn4.
//   - DM0 (ROLE=0, NOC_0): builds fp32 ones tiles, executes 2-stage row (10->1) + col (8->1) reduction
//     tree in FP32, and 2D hardware multicasts (gate[0..31], scale_v[0..31]) (128 B) from (0,0) to all 80 cores!
//
// CTAs: [ROLE, MT_S, acc(h), acc(pk), acc(pv), acc(wkq), acc(nc), acc(gv4), acc(gvn4)]
// Common RTAs: [h_a, pk_a, pv_a, wkq_a, nc_a, gv4_a, gvn4_a, n_rects,
//               r0_x0, r0_y0, r0_x1, r0_y1, r0_n, r1_x0, r1_y0, r1_x1, r1_y1, r1_n,
//               r2_x0, r2_y0, r2_x1, r2_y1, r2_n]
// Per-core RTAs: [c, x, y, rlead_x, rlead_y, glead_x, glead_y]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_wkq     = 0;   // 4 bf16
constexpr uint32_t cb_nc      = 1;   // 4 bf16
constexpr uint32_t cb_pv      = 2;   // 2 bf16
constexpr uint32_t cb_h       = 3;   // 2 bf16
constexpr uint32_t cb_pk      = 4;   // 2 bf16
constexpr uint32_t cb_ones_c  = 5;   // 1 f32 (col 0 = 1.0f)
constexpr uint32_t cb_ones_r  = 6;   // 2 f32 (tile 0: row 0 cols 0..9; tile 1: row 0 cols 0..7)
constexpr uint32_t cb_p       = 8;   // 4 f32 (local 32-row partials in col 0)
constexpr uint32_t cb_st1     = 9;   // 8 f32 (2x 4 double-buffered row-reduce staging)
constexpr uint32_t cb_r1      = 10;  // 4 f32 (row-reduced sums in row 0)
constexpr uint32_t cb_st2     = 11;  // 8 f32 (2x 4 double-buffered col-reduce staging)
constexpr uint32_t cb_bcast   = 13;  // 2 bf16 ([0]=gate row0, [1]=scale_v row0)
constexpr uint32_t cb_gate_b  = 14;  // 2 bf16 (broadcast gate tile)
constexpr uint32_t cb_scv_b   = 15;  // 2 bf16 (broadcast scale_v tile)
constexpr uint32_t cb_gv_out  = 16;  // 2 bf16
constexpr uint32_t cb_gvn_out = 17;  // 2 bf16
constexpr uint32_t cb_scr     = 18;  // 1 u32 page (1024 B)

constexpr uint32_t SEM_ROW_E = 0u;
constexpr uint32_t SEM_ROW_O = 1u;
constexpr uint32_t SEM_COL_E = 2u;
constexpr uint32_t SEM_COL_O = 3u;
constexpr uint32_t SEM_BCAST = 4u;

constexpr uint32_t BF_PAGE  = 2048u;
constexpr uint32_t F32_PAGE = 4096u;
constexpr uint32_t NT_H     = 80u;
constexpr uint32_t NT_S     = 320u;

static FORCE_INLINE void broadcast_rows32_to_tile(uint32_t dst_addr, const uint16_t* vals32) {
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_addr);
    for (uint32_t r = 0; r < 16u; r++) {
        const uint16_t v = vals32[r];
        const uint32_t vp = (uint32_t(v) << 16) | uint32_t(v);
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8u; i++) {
            dst32[r * 8u + i]        = vp;
            dst32[128u + r * 8u + i] = vp;
        }
    }
    for (uint32_t r = 0; r < 16u; r++) {
        const uint16_t v = vals32[16u + r];
        const uint32_t vp = (uint32_t(v) << 16) | uint32_t(v);
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8u; i++) {
            dst32[256u + r * 8u + i] = vp;
            dst32[384u + r * 8u + i] = vp;
        }
    }
}

// Zero unused rows [r_start..31] of an FP32 tile (leaves rows [0..r_start-1] untouched for race-free startup!)
static FORCE_INLINE void zero_f32_tile_tail(uint32_t tile_addr, uint32_t r_start) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr);
    for (uint32_t r = r_start; r < 16u; r++) {
        const uint32_t off0 = r * 16u;
        const uint32_t off1 = 256u + r * 16u;
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 16u; i++) {
            p[off0 + i] = 0u;
            p[off1 + i] = 0u;
        }
    }
    for (uint32_t i = 512u; i < 1024u; i++) {
        p[i] = 0u;
    }
}

// Extract col 0 (32 FP32 values = 128 B) of an FP32 tile into contiguous dst[0..31]
static FORCE_INLINE void extract_f32_col0(uint32_t dst_addr, uint32_t src_tile) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_tile);
    #pragma GCC unroll 8
    for (uint32_t r = 0; r < 16u; r++) {
        d[r]       = s[r * 16u];
        d[16u + r] = s[512u + r * 16u];
    }
}

// Extract row 0 (32 FP32 values = 128 B) of an FP32 tile into contiguous dst[0..31]
static FORCE_INLINE void extract_f32_row0(uint32_t dst_addr, uint32_t src_tile) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_tile);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < 16u; i++) {
        d[i]       = s[i];
        d[16u + i] = s[256u + i];
    }
}

// Copy contiguous 32 FP32 values (128 B) into row `row` (0..15) of an FP32 tile in local L1
static FORCE_INLINE void store_f32_row_local(uint32_t dst_tile, uint32_t row, uint32_t src_addr) {
    volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + row * 64u);
    volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + 1024u + row * 64u);
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < 16u; i++) {
        d0[i] = s[i];
        d1[i] = s[16u + i];
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t MT_S = get_compile_time_arg_val(1);

    constexpr auto h_a    = TensorAccessorArgs<2>();
    constexpr auto pk_a   = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto pv_a   = TensorAccessorArgs<pk_a.next_compile_time_args_offset()>();
    constexpr auto wkq_a  = TensorAccessorArgs<pv_a.next_compile_time_args_offset()>();
    constexpr auto nc_a   = TensorAccessorArgs<wkq_a.next_compile_time_args_offset()>();
    constexpr auto gv4_a  = TensorAccessorArgs<nc_a.next_compile_time_args_offset()>();
    constexpr auto gvn4_a = TensorAccessorArgs<gv4_a.next_compile_time_args_offset()>();

    const uint32_t c  = get_arg_val<uint32_t>(0);
    const uint32_t cx = get_arg_val<uint32_t>(1);
    const uint32_t cy = get_arg_val<uint32_t>(2);
    const uint32_t rlx = get_arg_val<uint32_t>(3);
    const uint32_t rly = get_arg_val<uint32_t>(4);
    const uint32_t glx = get_arg_val<uint32_t>(5);
    const uint32_t gly = get_arg_val<uint32_t>(6);

    if constexpr (ROLE == 0) {
        CircularBuffer cones_c(cb_ones_c), cones_r(cb_ones_r);
        CircularBuffer cp(cb_p), cst1(cb_st1), cr1(cb_r1), cst2(cb_st2);
        CircularBuffer cbcast(cb_bcast), cgb(cb_gate_b), csb(cb_scv_b);

        const uint32_t scr_base     = get_write_ptr(cb_scr);
        const uint32_t sbuf_base    = scr_base;            // +0..511 (4 x 128 B)
        const uint32_t bcast_rx0    = scr_base + 512u;     // +512..767 (2 x 128 B double-buffered)
        const uint32_t bcast_tx     = scr_base + 768u;     // +768..895 (128 B)
        const uint32_t sem_val_addr = scr_base + 896u;     // +896..959 (64 B)

        const uint32_t st1_base = cst1.get_write_ptr();
        const uint32_t st2_base = cst2.get_write_ptr();

        // Build cb_ones_c (FP32 col 0 = 1.0f) ONCE
        cones_c.reserve_back(1);
        {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cones_c.get_write_ptr());
            for (uint32_t i = 0; i < 1024u; i++) p[i] = 0u;
            for (uint32_t r = 0; r < 16u; r++) {
                p[r * 16u]        = 0x3F800000u;
                p[512u + r * 16u] = 0x3F800000u;
            }
        }
        asm volatile("fence" ::: "memory");
        cones_c.push_back(1);

        // Build cb_ones_r (tile 0: row 0 cols 0..9 = 1.0f; tile 1: row 0 cols 0..7 = 1.0f) ONCE on x==0
        if (cx == 0u) {
            cones_r.reserve_back(2);
            const uint32_t pr = cones_r.get_write_ptr();
            volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pr);
            volatile tt_l1_ptr uint32_t* p1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pr + F32_PAGE);
            for (uint32_t i = 0; i < 1024u; i++) {
                p0[i] = 0u;
                p1[i] = 0u;
            }
            for (uint32_t i = 0; i < 10u; i++) p0[i] = 0x3F800000u;
            for (uint32_t i = 0; i < 8u; i++)  p1[i] = 0x3F800000u;
            // Zero tail rows [10..31] of cb_st1 (disjoint from worker rows 0..9!)
            for (uint32_t t = 0; t < 8u; t++) zero_f32_tile_tail(st1_base + t * F32_PAGE, 10u);
            if (cy == 0u) {
                // Zero tail rows [8..31] of cb_st2 (disjoint from row-leader rows 0..7!)
                for (uint32_t t = 0; t < 8u; t++) zero_f32_tile_tail(st2_base + t * F32_PAGE, 8u);
            }
            asm volatile("fence" ::: "memory");
            cones_r.push_back(2);
        }

        const uint32_t n_rects = get_common_arg_val<uint32_t>(7);
        uint32_t rx0[3], ry0[3], rx1[3], ry1[3], rn[3];
        if (cx == 0u && cy == 0u) {
            for (uint32_t ri = 0; ri < n_rects; ri++) {
                const uint32_t base_a = 8u + ri * 5u;
                rx0[ri] = get_common_arg_val<uint32_t>(base_a + 0u);
                ry0[ri] = get_common_arg_val<uint32_t>(base_a + 1u);
                rx1[ri] = get_common_arg_val<uint32_t>(base_a + 2u);
                ry1[ri] = get_common_arg_val<uint32_t>(base_a + 3u);
                rn[ri]  = get_common_arg_val<uint32_t>(base_a + 4u);
            }
        }

        volatile tt_l1_ptr uint32_t* sem_row_e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROW_E));
        volatile tt_l1_ptr uint32_t* sem_row_o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROW_O));
        volatile tt_l1_ptr uint32_t* sem_col_e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_COL_E));
        volatile tt_l1_ptr uint32_t* sem_col_o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_COL_O));
        volatile tt_l1_ptr uint32_t* sem_bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_BCAST));

        uint32_t step = 0u;
        for (uint32_t mt = 0; mt < MT_S; mt++) {
            for (uint32_t s = 0; s < 4u; s++, step++) {
                const uint32_t n_stat = (s == 0u) ? 4u : 3u;
                const uint32_t slot   = step & 1u;
                const uint32_t round  = (step >> 1) + 1u;

                // 1. Wait local partial sums from TRISC -> extract col 0 into sbuf[0..n_stat-1]
                cp.wait_front(n_stat);
                invalidate_l1_cache();
                const uint32_t pp = cp.get_read_ptr();
                for (uint32_t k = 0; k < n_stat; k++) {
                    extract_f32_col0(sbuf_base + k * 128u, pp + k * F32_PAGE);
                }
                asm volatile("fence" ::: "memory");
                cp.pop_front(n_stat);

                const uint32_t st1_slot = st1_base + slot * 4u * F32_PAGE;
                const uint32_t st2_slot = st2_base + slot * 4u * F32_PAGE;
                const uint32_t rsem_id  = slot ? SEM_ROW_O : SEM_ROW_E;
                const uint32_t csem_id  = slot ? SEM_COL_O : SEM_COL_E;

                // 2. Stage 1: Row reduction (x = 1..9 -> (0, y))
                if (cx != 0u) {
                    const uint32_t row_off0 = cx * 64u;
                    for (uint32_t k = 0; k < n_stat; k++) {
                        const uint32_t src_k = sbuf_base + k * 128u;
                        const uint32_t dst_t = st1_slot + k * F32_PAGE;
                        noc_async_write(src_k,       get_noc_addr(rlx, rly, dst_t + row_off0),         64u);
                        noc_async_write(src_k + 64u, get_noc_addr(rlx, rly, dst_t + 1024u + row_off0), 64u);
                    }
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(rlx, rly, get_semaphore(rsem_id)), 1u);
                } else {
                    cst1.reserve_back(4);
                    for (uint32_t k = 0; k < n_stat; k++) {
                        store_f32_row_local(st1_slot + k * F32_PAGE, 0u, sbuf_base + k * 128u);
                    }
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_wait_min(slot ? sem_row_o : sem_row_e, round * 9u);
                    cst1.push_back(4);

                    // Wait TRISC row-sum in cb_r1[0..n_stat-1] -> extract row 0
                    cr1.wait_front(n_stat);
                    invalidate_l1_cache();
                    const uint32_t pr1 = cr1.get_read_ptr();
                    for (uint32_t k = 0; k < n_stat; k++) {
                        extract_f32_row0(sbuf_base + k * 128u, pr1 + k * F32_PAGE);
                    }
                    asm volatile("fence" ::: "memory");
                    cr1.pop_front(n_stat);

                    // 3. Stage 2: Col reduction (y = 1..7 -> (0, 0))
                    if (cy != 0u) {
                        const uint32_t row_off0 = cy * 64u;
                        for (uint32_t k = 0; k < n_stat; k++) {
                            const uint32_t src_k = sbuf_base + k * 128u;
                            const uint32_t dst_t = st2_slot + k * F32_PAGE;
                            noc_async_write(src_k,       get_noc_addr(glx, gly, dst_t + row_off0),         64u);
                            noc_async_write(src_k + 64u, get_noc_addr(glx, gly, dst_t + 1024u + row_off0), 64u);
                        }
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(glx, gly, get_semaphore(csem_id)), 1u);
                    } else {
                        cst2.reserve_back(4);
                        for (uint32_t k = 0; k < n_stat; k++) {
                            store_f32_row_local(st2_slot + k * F32_PAGE, 0u, sbuf_base + k * 128u);
                        }
                        asm volatile("fence" ::: "memory");
                        noc_semaphore_wait_min(slot ? sem_col_o : sem_col_e, round * 7u);
                        cst2.push_back(4);

                        // Wait (0,0) TRISC (gate, scale_v) in cb_bcast[0..1] row 0 -> pack 128 B & 2D multicast!
                        cbcast.wait_front(2);
                        invalidate_l1_cache();
                        const uint32_t pb = cbcast.get_read_ptr();
                        const volatile tt_l1_ptr uint16_t* g0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pb);
                        const volatile tt_l1_ptr uint16_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pb + BF_PAGE);
                        volatile tt_l1_ptr uint16_t* tx = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bcast_tx);
                        for (uint32_t i = 0; i < 16u; i++) {
                            tx[i]        = g0[i];
                            tx[16u + i]  = g0[256u + i];
                            tx[32u + i]  = s0[i];
                            tx[48u + i]  = s0[256u + i];
                        }
                        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_val_addr) = step + 1u;
                        asm volatile("fence" ::: "memory");
                        cbcast.pop_front(2);

                        const uint32_t rx_dst = bcast_rx0 + slot * 128u;
                        for (uint32_t ri = 0; ri < n_rects; ri++) {
                            if (rn[ri] > 0u) {
                                noc_async_write_multicast(
                                    bcast_tx,
                                    get_noc_multicast_addr(rx0[ri], ry0[ri], rx1[ri], ry1[ri], rx_dst),
                                    128u, rn[ri]);
                            }
                        }
                        noc_async_write_barrier();
                        const uint32_t bsem_addr = get_semaphore(SEM_BCAST);
                        for (uint32_t ri = 0; ri < n_rects; ri++) {
                            if (rn[ri] > 0u) {
                                noc_semaphore_set_multicast(
                                    sem_val_addr,
                                    get_noc_multicast_addr(rx0[ri], ry0[ri], rx1[ri], ry1[ri], bsem_addr),
                                    rn[ri]);
                            }
                        }
                    }
                }

                // 4. All 80 cores broadcast (gate, scale_v) into cb_gate_b & cb_scv_b for TRISC!
                const uint32_t src_bcast = (cx == 0u && cy == 0u) ? bcast_tx : (bcast_rx0 + slot * 128u);
                if (!(cx == 0u && cy == 0u)) {
                    noc_semaphore_wait_min(sem_bcast, step + 1u);
                    invalidate_l1_cache();
                }
                const volatile tt_l1_ptr uint16_t* bx = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(src_bcast);
                uint16_t g_loc[32], s_loc[32];
                for (uint32_t i = 0; i < 32u; i++) {
                    g_loc[i] = bx[i];
                    s_loc[i] = bx[32u + i];
                }
                cgb.reserve_back(1);
                csb.reserve_back(1);
                broadcast_rows32_to_tile(cgb.get_write_ptr(), g_loc);
                broadcast_rows32_to_tile(csb.get_write_ptr(), s_loc);
                asm volatile("fence" ::: "memory");
                cgb.push_back(1);
                csb.push_back(1);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else {
        const auto hh   = TensorAccessor(h_a,    get_common_arg_val<uint32_t>(0), BF_PAGE);
        const auto pk   = TensorAccessor(pk_a,   get_common_arg_val<uint32_t>(1), BF_PAGE);
        const auto pv   = TensorAccessor(pv_a,   get_common_arg_val<uint32_t>(2), BF_PAGE);
        const auto wkq  = TensorAccessor(wkq_a,  get_common_arg_val<uint32_t>(3), BF_PAGE);
        const auto nc   = TensorAccessor(nc_a,   get_common_arg_val<uint32_t>(4), BF_PAGE);
        const auto gv4  = TensorAccessor(gv4_a,  get_common_arg_val<uint32_t>(5), BF_PAGE);
        const auto gvn4 = TensorAccessor(gvn4_a, get_common_arg_val<uint32_t>(6), BF_PAGE);

        CircularBuffer cwkq(cb_wkq), cnc(cb_nc), cpv(cb_pv), ch_cb(cb_h), cpk(cb_pk);
        CircularBuffer cgv_out(cb_gv_out), cgvn_out(cb_gvn_out);

        // Load static wkq[0..3, c] and nc[0..3, c] ONCE (8 tiles = 16 KB)
        cwkq.reserve_back(4);
        cnc.reserve_back(4);
        const uint32_t p_wkq = cwkq.get_write_ptr();
        const uint32_t p_nc  = cnc.get_write_ptr();
        for (uint32_t s = 0; s < 4u; s++) {
            noc_async_read(wkq.get_noc_addr(s * NT_H + c), p_wkq + s * BF_PAGE, BF_PAGE);
            noc_async_read(nc.get_noc_addr(s * NT_H + c),  p_nc  + s * BF_PAGE, BF_PAGE);
        }
        noc_async_read_barrier();
        cwkq.push_back(4);
        cnc.push_back(4);

        for (uint32_t mt = 0; mt < MT_S; mt++) {
            // Read pv[mt, c] ONCE per mt (reused across all 4 streams s=0..3!)
            cpv.reserve_back(1);
            noc_async_read(pv.get_noc_addr(mt * NT_H + c), cpv.get_write_ptr(), BF_PAGE);

            for (uint32_t s = 0; s < 4u; s++) {
                ch_cb.reserve_back(1);
                cpk.reserve_back(1);
                noc_async_read(hh.get_noc_addr((s * MT_S + mt) * NT_H + c), ch_cb.get_write_ptr(), BF_PAGE);
                noc_async_read(pk.get_noc_addr(mt * NT_S + s * NT_H + c),   cpk.get_write_ptr(),   BF_PAGE);
                noc_async_read_barrier();
                if (s == 0u) cpv.push_back(1);
                ch_cb.push_back(1);
                cpk.push_back(1);

                cgv_out.wait_front(1);
                cgvn_out.wait_front(1);
                const uint32_t out_page = (s * MT_S + mt) * NT_H + c;
                noc_async_write(cgv_out.get_read_ptr(),  gv4.get_noc_addr(out_page),  BF_PAGE);
                noc_async_write(cgvn_out.get_read_ptr(), gvn4.get_noc_addr(out_page), BF_PAGE);
                noc_async_writes_flushed();
                cgv_out.pop_front(1);
                cgvn_out.pop_front(1);
            }
        }
        noc_async_write_barrier();
    }
}
