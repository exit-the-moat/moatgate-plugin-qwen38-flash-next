// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_qkv_pre_tiled_dm.cpp: Full-Tile 1-Wave Batched QKV+QI+V+KI Pre-Processing (M % 32 == 0, M <= 256)!
//   Processes 32 tokens simultaneously per full [32, 32] tile (zero 64-B scattered reads, zero cos/sin extraction,
//   zero gpk copy — G stays directly in qkv for fused SDPA-v2 sigmoid-gate!).
//
//   ROLE == 0 (Reader, NCRISC):
//     - MODE == 0 (Q/K, NT=8) or MODE == 1 (QI, NT=4):
//         Reads w[0..NT-1], ones[0], cos[mt*8 + 0..1], sin[mt*8 + 0..1], and x = qkv[mt*SRC_XT + col0 .. +NT-1]
//         in ONE single DRAM barrier -> pushes to Compute!
//     - MODE == 2 (V + KI DM-only copy, no Compute):
//         Reads V (8 tiles) + KI (4 tiles) directly from qkv[mt] -> writes directly to v_all & ki_all!
//
//   ROLE == 1 (Writer, BRISC):
//     - MODE == 0 (Q -> q_tiled [1, NH, M_PAD, 256], or K -> k_all [1, 1, M_PAD, 256]):
//         Writes NT=8 contiguous 2 KB tiles directly to dst_pg0 + 0..7!
//     - MODE == 1 (QI -> qi_all [1, N_SG, 32, 128]):
//         Writes 4 subgroups x 4 tiles x 2 faces of 256-B contiguous slices (ZERO 32-B writes!).
//
// CTAs:
//   MODE == 0 or 1: [ROLE, MODE, NT, SRC_XT, acc(qkv), acc(w), acc(cos), acc(sin), acc(ones), acc(dst)]
//   MODE == 2:      [ROLE, MODE, NT, SRC_XT, acc(qkv), acc(v_dst), acc(ki_dst)]
// Common RTAs:
//   MODE == 0 or 1: [qkv_a, w_a, cos_a, sin_a, ones_a, dst_a]
//   MODE == 2:      [qkv_a, v_a, ki_a, base_v, base_ki]
// Per-core RTAs:
//   MODE == 0: [mt, col0, dst_pg0]
//   MODE == 1: [mt, col0, head_idx]
//   MODE == 2: [mt0, n_mt]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_x    = 0u;
constexpr uint32_t cb_w    = 1u;
constexpr uint32_t cb_cs   = 2u;
constexpr uint32_t cb_ones = 3u;
constexpr uint32_t cb_out  = 16u;
constexpr uint32_t TB16    = 2048u;
} // namespace

template <uint32_t ROLE, uint32_t MODE, uint32_t NT, uint32_t SRC_XT, uint32_t BASE = 4u>
FORCE_INLINE void run_pre_tiled_compute_dm() {
    constexpr auto qkv_a  = TensorAccessorArgs<BASE>();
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

        // Issue ALL DRAM reads in one burst -> ONE single read barrier!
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
            // Contiguous full-tile write for Q (q_tiled [1, NH, M_PAD, 256]) or K (k_all [1, 1, M_PAD, 256])!
            const uint32_t dst_pg0 = arg2;
            for (uint32_t j = 0; j < NT; ++j) {
                noc_async_write(rp + j * TB16, dstT.get_noc_addr(dst_pg0 + j), TB16);
            }
            noc_async_write_barrier();
        } else {
            // QI (MODE == 1, NT == 4): write head h into 4 subgroups sg = mt*4 + 0..3 of qi_all [1, N_SG, 32, 128]
            // Each (subgroup, tile, face) is a 256-B contiguous 256-B-aligned slice!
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

template <uint32_t ROLE, uint32_t MODE, uint32_t NT, uint32_t SRC_XT>
FORCE_INLINE void run_pre_tiled_dm() {
    if constexpr (MODE == 2u) {
        // DM-only full-tile V (8 tiles) + KI (4 tiles) copy from qkv -> v_all, ki_all
        if constexpr (ROLE == 0u) {
            constexpr auto qkv_a = TensorAccessorArgs<4>();
            constexpr auto v_a   = TensorAccessorArgs<qkv_a.next_compile_time_args_offset()>();
            constexpr auto ki_a  = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();

            const uint32_t qkv_addr = get_common_arg_val<uint32_t>(0);
            const uint32_t v_addr   = get_common_arg_val<uint32_t>(1);
            const uint32_t ki_addr  = get_common_arg_val<uint32_t>(2);
            const uint32_t base_v   = get_common_arg_val<uint32_t>(3);
            const uint32_t base_ki  = get_common_arg_val<uint32_t>(4);

            const uint32_t mt0  = get_arg_val<uint32_t>(0);
            const uint32_t n_mt = get_arg_val<uint32_t>(1);

            const auto qkvT = TensorAccessor(qkv_a, qkv_addr, TB16);
            const auto vT   = TensorAccessor(v_a,   v_addr,   TB16);
            const auto kiT  = TensorAccessor(ki_a,  ki_addr,  TB16);

            CircularBuffer cbuf(cb_x);
            cbuf.reserve_back(12);
            const uint32_t l1_v  = cbuf.get_write_ptr();
            const uint32_t l1_ki = l1_v + 8u * TB16;

            for (uint32_t i = 0; i < n_mt; ++i) {
                const uint32_t mt = mt0 + i;
                const uint32_t row_pg = mt * SRC_XT;
                for (uint32_t j = 0; j < 8u; ++j) {
                    noc_async_read(qkvT.get_noc_addr(row_pg + base_v + j), l1_v + j * TB16, TB16);
                }
                for (uint32_t j = 0; j < 4u; ++j) {
                    noc_async_read(qkvT.get_noc_addr(row_pg + base_ki + j), l1_ki + j * TB16, TB16);
                }
                noc_async_read_barrier();

                for (uint32_t j = 0; j < 8u; ++j) {
                    noc_async_write(l1_v + j * TB16, vT.get_noc_addr(mt * 8u + j), TB16);
                }
                for (uint32_t j = 0; j < 4u; ++j) {
                    noc_async_write(l1_ki + j * TB16, kiT.get_noc_addr(mt * 4u + j), TB16);
                }
                noc_async_write_barrier();
            }
        }
    } else {
        run_pre_tiled_compute_dm<ROLE, MODE, NT, SRC_XT, 4u>();
    }
}

void kernel_main() {
    constexpr uint32_t ROLE   = get_compile_time_arg_val(0);
    constexpr uint32_t MODE   = get_compile_time_arg_val(1);
    constexpr uint32_t NT     = get_compile_time_arg_val(2);
    constexpr uint32_t SRC_XT = get_compile_time_arg_val(3);
    run_pre_tiled_dm<ROLE, MODE, NT, SRC_XT>();
}
