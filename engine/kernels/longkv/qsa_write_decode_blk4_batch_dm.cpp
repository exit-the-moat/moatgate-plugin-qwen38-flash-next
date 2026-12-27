// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_write_decode_blk4_batch_dm.cpp: Multi-stream 1-pass ZERO-TOUCH decode/verify writer for blk4_bf8 store!
//
// Processes W_B streams x R_PER_STR contiguous tokens (W_B * R_PER_STR <= 8) in ONE dispatch on 2*W_B*NKV cores.
// Each core cid owns (lb, is_v, h) where stream_b = base_stream_b + lb:
//   - Reads stream_b's page table (page `stream_b` of pt_all [1,1,B_TOT,PT_COLS]) and pos_wave[lb * R_PER_STR]
//   - Patches ONLY rows mr = lb*R_PER_STR .. lb*R_PER_STR + R_PER_STR - 1 into 1..3 blk4 records in k_store/v_store
//   - Reuses qsa_write_decode_blk4_compute.cpp unmodified!
//
// CTAs: [ROLE, SRC_IS_BF8, R_PER_STR, W_B, NKV, NB_MAX_4, PT_BYTES, acc(ki), acc(vi), acc(pos_w), acc(ks), acc(vs), acc(pt_all)]
// Common RTAs: [ki_a, vi_a, pos_w_a, ks_a, vs_a, pt_all_a, base_stream_b]
// Per-core RTA: [cid]  (0 .. 2*W_B*NKV - 1)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TB16     = 2048;
constexpr uint32_t TB8      = 1088;
constexpr uint32_t DHT      = 8;
constexpr uint32_t POS_PAGE = 64;
constexpr uint32_t SLOT_STR = 1152; // 64-B aligned >= 1088

void kernel_main() {
    constexpr uint32_t ROLE       = get_compile_time_arg_val(0);
    constexpr uint32_t SRC_IS_BF8 = get_compile_time_arg_val(1);
    constexpr uint32_t R_PER_STR  = get_compile_time_arg_val(2);
    constexpr uint32_t W_B        = get_compile_time_arg_val(3);
    constexpr uint32_t NKV        = get_compile_time_arg_val(4);
    constexpr uint32_t NB_MAX_4   = get_compile_time_arg_val(5);
    constexpr uint32_t PT_BYTES   = get_compile_time_arg_val(6);

    constexpr auto ki_a = TensorAccessorArgs<7>();
    constexpr auto vi_a = TensorAccessorArgs<ki_a.next_compile_time_args_offset()>();
    constexpr auto ps_a = TensorAccessorArgs<vi_a.next_compile_time_args_offset()>();
    constexpr auto ks_a = TensorAccessorArgs<ps_a.next_compile_time_args_offset()>();
    constexpr auto vs_a = TensorAccessorArgs<ks_a.next_compile_time_args_offset()>();
    constexpr auto pt_a = TensorAccessorArgs<vs_a.next_compile_time_args_offset()>();

    const uint32_t cid           = get_arg_val<uint32_t>(0);
    const uint32_t ki_addr       = get_common_arg_val<uint32_t>(0);
    const uint32_t vi_addr       = get_common_arg_val<uint32_t>(1);
    const uint32_t ps_addr       = get_common_arg_val<uint32_t>(2);
    const uint32_t ks_addr       = get_common_arg_val<uint32_t>(3);
    const uint32_t vs_addr       = get_common_arg_val<uint32_t>(4);
    const uint32_t pt_addr       = get_common_arg_val<uint32_t>(5);
    const uint32_t base_stream_b = get_common_arg_val<uint32_t>(6);
    (void)W_B;

    const uint32_t per_b = 2u * NKV;
    const uint32_t lb    = cid / per_b;
    const uint32_t rem   = cid - lb * per_b;
    const uint32_t is_v  = (rem >= NKV) ? 1u : 0u;
    const uint32_t h     = is_v ? (rem - NKV) : rem;
    const uint32_t stream_b = base_stream_b + lb;

    constexpr uint32_t cb_in   = 0u;
    constexpr uint32_t cb_pk   = 1u;
    constexpr uint32_t cb_work = 2u; // 3 * 1152 B + 64 B pos_dev = 3520 B
    constexpr uint32_t cb_pt   = 3u;

    if constexpr (ROLE == 0u) {
        constexpr uint32_t SZ = (SRC_IS_BF8 == 1u) ? TB8 : TB16;
        const auto in_acc = is_v
            ? TensorAccessor(vi_a, vi_addr, SZ)
            : TensorAccessor(ki_a, ki_addr, SZ);
        cb_reserve_back(cb_in, DHT);
        const uint32_t wp = get_write_ptr(cb_in);
        for (uint32_t d = 0; d < DHT; ++d) {
            noc_async_read(in_acc.get_noc_addr(h * DHT + d), wp + d * SZ, SZ);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, DHT);
    } else {
        const uint32_t p_work = get_write_ptr(cb_work);
        const uint32_t p_dst  = p_work;
        const uint32_t p_pos  = p_work + 3u * SLOT_STR;

        const auto ps_acc = TensorAccessor(ps_a, ps_addr, POS_PAGE);
        const auto pt_acc = TensorAccessor(pt_a, pt_addr, PT_BYTES);
        noc_async_read(ps_acc.get_noc_addr(0), p_pos, POS_PAGE);
        const uint32_t p_pt = get_write_ptr(cb_pt);
        noc_async_read(pt_acc.get_noc_addr(stream_b), p_pt, PT_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr uint32_t* pos_all = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pos);
        const volatile tt_l1_ptr uint32_t* pt_ptr  = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pt);

        const uint32_t r0    = lb * R_PER_STR;
        const uint32_t p0    = pos_all[r0];
        const uint32_t b0    = p0 >> 2;
        const uint32_t b_end = (p0 + R_PER_STR - 1u) >> 2;
        const uint32_t n_blk = b_end - b0 + 1u; // 1, 2, or 3

        const auto st_acc = is_v
            ? TensorAccessor(vs_a, vs_addr, TB8)
            : TensorAccessor(ks_a, ks_addr, TB8);

        for (uint32_t bi = 0; bi < n_blk; ++bi) {
            const uint32_t b4 = b0 + bi;
            if (b4 < NB_MAX_4) {
                const uint32_t phys_b4 = (pt_ptr[b4 >> 8] << 8) | (b4 & 255u);
                noc_async_read(st_acc.get_noc_addr(h * NB_MAX_4 + phys_b4), p_dst + bi * SLOT_STR, TB8);
            }
        }
        noc_async_read_barrier();

        constexpr uint32_t cb_src = (SRC_IS_BF8 == 1u) ? cb_in : cb_pk;
        cb_wait_front(cb_src, DHT);
        const uint32_t p_src = get_read_ptr(cb_src);
        invalidate_l1_cache();

        for (uint32_t r = 0; r < R_PER_STR; ++r) {
            const uint32_t mr = r0 + r; // 0..7 (< 16 => F0[mr], F1[16+mr])
            const uint32_t pr = p0 + r;
            const uint32_t b4 = pr >> 2;
            if (b4 >= NB_MAX_4) continue;
            const uint32_t bi = b4 - b0;
            const uint32_t sr = pr & 3u;

            volatile tt_l1_ptr uint8_t* dst_b = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(p_dst + bi * SLOT_STR);
            if (sr == 0u) {
                volatile tt_l1_ptr uint32_t* dst_z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_dst + bi * SLOT_STR);
                for (uint32_t z = 0; z < TB8 / 4u; ++z) dst_z[z] = 0u;
            }
            for (uint32_t d = 0; d < DHT; ++d) {
                const volatile tt_l1_ptr uint8_t* src_b =
                    reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(p_src + d * TB8);
                dst_b[(d * 2u + 0u) * 4u + sr] = src_b[mr];
                dst_b[(d * 2u + 1u) * 4u + sr] = src_b[16u + mr];

                const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_b + 64u + mr * 16u);
                const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_b + 320u + mr * 16u);
                volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_b + 64u + (d * 2u + 0u) * 64u + sr * 16u);
                volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_b + 64u + (d * 2u + 1u) * 64u + sr * 16u);
                #pragma GCC unroll 4
                for (uint32_t k = 0; k < 4u; ++k) {
                    d0[k] = s0[k];
                    d1[k] = s1[k];
                }
            }
        }

        asm volatile("fence" ::: "memory");
        for (uint32_t bi = 0; bi < n_blk; ++bi) {
            const uint32_t b4 = b0 + bi;
            if (b4 < NB_MAX_4) {
                const uint32_t phys_b4 = (pt_ptr[b4 >> 8] << 8) | (b4 & 255u);
                noc_async_write(p_dst + bi * SLOT_STR, st_acc.get_noc_addr(h * NB_MAX_4 + phys_b4), TB8);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_src, DHT);
    }
}
