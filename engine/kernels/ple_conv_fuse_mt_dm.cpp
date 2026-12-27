// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ple_conv_fuse_mt_dm.cpp: 80-core (10x8) fused DevPLE dilated-3 conv + chist + silu + gv4 + h DM.
//   Core c (0..79) owns col-tile c across all HC=4 streams and all MT tile-rows.
//   - DM0 (ROLE=0, NOC_0): batched read of gvn4[s, mt, c] + B_PT streams' cbuf[b, s*80+c] (1 barrier/mt),
//     builds ch[b] & tp0/tp1/tp2 directly in L1 CB cb_taps[0..3] (slot 3 = gvn4, zero DRAM tp0/tp1/tp2!),
//     writes updated ch[b] to _ple_ch (bit-exact layout for _run_ple_commit_mt).
//   - DM1 (ROLE=1, NOC_1): loads static conv weights cw[s=0..3, k=0..3, c] (16 tiles = 32 KB) ONCE into L1,
//     streams gv4[s, mt, c] & h[s, mt, c] into cb_gv/cb_h overlapped with TRISC, writes h_out[s, mt, c].
//
// CTAs: [ROLE, B_S, R_S, MT_S, acc(cbuf), acc(gvn4), acc(ch), acc(cw), acc(gv4), acc(h), acc(h_out)]
// Common RTAs: [cbuf_a, gvn4_a, ch_a, cw_a, gv4_a, h_a, hout_a]
// Per-core RTAs: [c] (0..79)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_taps = 0;   // 8 bf16 (2x 4: tp0, tp1, tp2, gvn4)
constexpr uint32_t cb_cw   = 1;   // 16 bf16 (HC=4 x 4 taps, resident)
constexpr uint32_t cb_gv   = 2;   // 2 bf16
constexpr uint32_t cb_h    = 3;   // 2 bf16
constexpr uint32_t cb_scr  = 4;   // 16 bf16 (DM0 scratch: 8 cbuf + 8 ch)
constexpr uint32_t cb_out  = 16;  // 2 bf16

constexpr uint32_t BF_PAGE = 2048u;
constexpr uint32_t NT_H    = 80u;   // H / 32 = 2560 / 32
constexpr uint32_t NT_S    = 320u;  // HC * NT_H = 4 * 80

FORCE_INLINE uint32_t row_off(uint32_t r) {
    return (r < 16u) ? (r << 5) : (1024u + ((r - 16u) << 5));
}

FORCE_INLINE void copy_row(uint32_t dst_tile, uint32_t dr, uint32_t src_tile, uint32_t sr) {
    const uint32_t doff = row_off(dr);
    const uint32_t soff = row_off(sr);
    volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + doff);
    const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_tile + soff);
    volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + doff + 512u);
    const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_tile + soff + 512u);
    #pragma GCC unroll 8
    for (uint32_t w = 0; w < 8; w++) {
        d0[w] = s0[w];
        d1[w] = s1[w];
    }
}

FORCE_INLINE void zero_row(uint32_t dst_tile, uint32_t dr) {
    const uint32_t doff = row_off(dr);
    volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + doff);
    volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + doff + 512u);
    #pragma GCC unroll 8
    for (uint32_t w = 0; w < 8; w++) {
        d0[w] = 0u;
        d1[w] = 0u;
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t B_S  = get_compile_time_arg_val(1);
    constexpr uint32_t R_S  = get_compile_time_arg_val(2);
    constexpr uint32_t MT_S = get_compile_time_arg_val(3);

    constexpr auto cb_a   = TensorAccessorArgs<4>();
    constexpr auto gvn_a  = TensorAccessorArgs<cb_a.next_compile_time_args_offset()>();
    constexpr auto ch_a   = TensorAccessorArgs<gvn_a.next_compile_time_args_offset()>();
    constexpr auto cw_a   = TensorAccessorArgs<ch_a.next_compile_time_args_offset()>();
    constexpr auto gv_a   = TensorAccessorArgs<cw_a.next_compile_time_args_offset()>();
    constexpr auto h_a    = TensorAccessorArgs<gv_a.next_compile_time_args_offset()>();
    constexpr auto hout_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();

    const uint32_t c = get_arg_val<uint32_t>(0);
    constexpr uint32_t B_PT = 32u / R_S;  // 8 for R=4, 4 for R=8

    if constexpr (ROLE == 0) {
        const auto cbuf = TensorAccessor(cb_a,  get_common_arg_val<uint32_t>(0), BF_PAGE);
        const auto gvn4 = TensorAccessor(gvn_a, get_common_arg_val<uint32_t>(1), BF_PAGE);
        const auto ch   = TensorAccessor(ch_a,  get_common_arg_val<uint32_t>(2), BF_PAGE);

        CircularBuffer ctaps(cb_taps);
        const uint32_t p_cb_base = get_write_ptr(cb_scr);
        const uint32_t p_ch_base = p_cb_base + 8u * BF_PAGE;

        for (uint32_t s = 0; s < 4u; s++) {
            const uint32_t s_col = s * NT_H + c;
            for (uint32_t mt = 0; mt < MT_S; mt++) {
                ctaps.reserve_back(4);
                const uint32_t p_taps = ctaps.get_write_ptr();
                const uint32_t p_t0   = p_taps + 0u * BF_PAGE;
                const uint32_t p_t1   = p_taps + 1u * BF_PAGE;
                const uint32_t p_t2   = p_taps + 2u * BF_PAGE;
                const uint32_t p_gv   = p_taps + 3u * BF_PAGE;

                const uint32_t b_begin = mt * B_PT;
                const uint32_t b_end   = (b_begin + B_PT <= B_S) ? (b_begin + B_PT) : B_S;
                const uint32_t nb      = b_end - b_begin;

                // Batched read: gvn4[s, mt, c] + nb streams' cbuf[b, s*80+c] (1 barrier per (s, mt)!)
                noc_async_read(gvn4.get_noc_addr((s * MT_S + mt) * NT_H + c), p_gv, BF_PAGE);
                for (uint32_t bi = 0; bi < nb; bi++) {
                    const uint32_t stid = (b_begin + bi) * NT_S + s_col;
                    noc_async_read(cbuf.get_noc_addr(stid), p_cb_base + bi * BF_PAGE, BF_PAGE);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();

                for (uint32_t bi = 0; bi < nb; bi++) {
                    const uint32_t r0   = bi * R_S;
                    const uint32_t p_cb = p_cb_base + bi * BF_PAGE;
                    const uint32_t p_ch = p_ch_base + bi * BF_PAGE;
                    for (uint32_t r = 0; r < 9u; r++) copy_row(p_ch, r, p_cb, r);
                    for (uint32_t r = 0; r < R_S; r++) copy_row(p_ch, 9u + r, p_gv, r0 + r);
                    for (uint32_t r = 0; r < R_S; r++) {
                        copy_row(p_t0, r0 + r, p_ch, r);
                        copy_row(p_t1, r0 + r, p_ch, 3u + r);
                        copy_row(p_t2, r0 + r, p_ch, 6u + r);
                    }
                }
                if (nb < B_PT) {
                    for (uint32_t r = nb * R_S; r < 32u; r++) {
                        zero_row(p_t0, r);
                        zero_row(p_t1, r);
                        zero_row(p_t2, r);
                    }
                }
                asm volatile("fence" ::: "memory");
                ctaps.push_back(4);

                for (uint32_t bi = 0; bi < nb; bi++) {
                    const uint32_t stid = (b_begin + bi) * NT_S + s_col;
                    noc_async_write(p_ch_base + bi * BF_PAGE, ch.get_noc_addr(stid), BF_PAGE);
                }
                noc_async_writes_flushed();
            }
        }
        noc_async_write_barrier();
    } else {
        const auto cw   = TensorAccessor(cw_a,   get_common_arg_val<uint32_t>(3), BF_PAGE);
        const auto gv4  = TensorAccessor(gv_a,   get_common_arg_val<uint32_t>(4), BF_PAGE);
        const auto hh   = TensorAccessor(h_a,    get_common_arg_val<uint32_t>(5), BF_PAGE);
        const auto hout = TensorAccessor(hout_a, get_common_arg_val<uint32_t>(6), BF_PAGE);

        CircularBuffer ccw(cb_cw), cgv(cb_gv), ch_cb(cb_h), cout(cb_out);

        // Load static conv weights cw[s=0..3, k=0..3, c] ONCE (16 tiles = 32 KB)
        ccw.reserve_back(16);
        const uint32_t p_cw = ccw.get_write_ptr();
        for (uint32_t idx = 0; idx < 16u; idx++) {
            noc_async_read(cw.get_noc_addr(idx * NT_H + c), p_cw + idx * BF_PAGE, BF_PAGE);
        }

        // Prefetch step 0 (s=0, mt=0) alongside cw load!
        constexpr uint32_t TOTAL = 4u * MT_S;
        cgv.reserve_back(1);
        ch_cb.reserve_back(1);
        noc_async_read(gv4.get_noc_addr(c), cgv.get_write_ptr(), BF_PAGE);
        noc_async_read(hh.get_noc_addr(c),  ch_cb.get_write_ptr(), BF_PAGE);
        noc_async_read_barrier();
        ccw.push_back(16);
        cgv.push_back(1);
        ch_cb.push_back(1);

        for (uint32_t step = 0; step < TOTAL; step++) {
            if (step + 1u < TOTAL) {
                const uint32_t nxt_page = (step + 1u) * NT_H + c;
                cgv.reserve_back(1);
                ch_cb.reserve_back(1);
                noc_async_read(gv4.get_noc_addr(nxt_page), cgv.get_write_ptr(), BF_PAGE);
                noc_async_read(hh.get_noc_addr(nxt_page),  ch_cb.get_write_ptr(), BF_PAGE);
            }
            cout.wait_front(1);
            noc_async_write(cout.get_read_ptr(), hout.get_noc_addr(step * NT_H + c), BF_PAGE);
            noc_async_writes_flushed();
            cout.pop_front(1);
            if (step + 1u < TOTAL) {
                noc_async_read_barrier();
                cgv.push_back(1);
                ch_cb.push_back(1);
            }
        }
        noc_async_write_barrier();
    }
}
