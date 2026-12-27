// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_sparse_gather_blk4_mt_dm.cpp: Fast Dual-NOC blk4 gather for up to R_ACT <= 128 rows!
// Uses non-volatile pipelined copy64_l1 + Knuth-hashed 64-entry L1 phys_b4 dedup cache + optional N_RGRP stream splitting across 110 cores.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t DHT           = 8u;
constexpr uint32_t TB8           = 1088u;
constexpr uint32_t PAGES_PER_ROW = 65u;
constexpr uint32_t BI_PAGE       = 2048u;
constexpr uint32_t CACHE_N       = 64u;
constexpr uint32_t CACHE_MASK    = CACHE_N - 1u;

FORCE_INLINE uint32_t cache_hash(uint32_t phys_b4) {
    return ((phys_b4 * 2654435761u) >> 26) & CACHE_MASK;
}

FORCE_INLINE void copy64_l1(uint32_t dst_addr, uint32_t src_addr) {
    const uint32_t* __restrict s = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* __restrict d       = reinterpret_cast<uint32_t*>(dst_addr);
    uint32_t a0 = s[0],  a1 = s[1],  a2 = s[2],  a3 = s[3];
    uint32_t a4 = s[4],  a5 = s[5],  a6 = s[6],  a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3;
    d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
    uint32_t b0 = s[8],  b1 = s[9],  b2 = s[10], b3 = s[11];
    uint32_t b4 = s[12], b5 = s[13], b6 = s[14], b7 = s[15];
    d[8] = b0; d[9] = b1; d[10] = b2; d[11] = b3;
    d[12] = b4; d[13] = b5; d[14] = b6; d[15] = b7;
}

FORCE_INLINE void zero64_l1(uint32_t dst_addr) {
    uint32_t* __restrict d = reinterpret_cast<uint32_t*>(dst_addr);
    #pragma GCC unroll 16
    for (uint32_t i = 0; i < 16u; ++i) d[i] = 0u;
}

FORCE_INLINE void unpack_blk4_slot(uint32_t p_out, uint32_t blk_addr, uint32_t s) {
    const uint32_t fr  = s >> 2;
    const uint32_t sub = s & 3u;
    const uint32_t r4  = sub << 2;
    const uint32_t f0  = fr << 1;
    const uint32_t f1  = f0 + 1u;
    const uint32_t e0i = f0 * 4u + sub;
    const uint32_t e1i = f1 * 4u + sub;
    const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
    const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

    const uint32_t* b_exp = reinterpret_cast<const uint32_t*>(blk_addr);
    const uint32_t  b_man = blk_addr + 64u;

    for (uint32_t d = 0; d < DHT; ++d) {
        const uint32_t tb = p_out + d * TB8;
        uint32_t* t_exp = reinterpret_cast<uint32_t*>(tb);
        t_exp[e0i] = b_exp[d * 2u + 0u];
        t_exp[e1i] = b_exp[d * 2u + 1u];
        copy64_l1(tb + m0o, b_man + (d * 2u + 0u) * 64u);
        copy64_l1(tb + m1o, b_man + (d * 2u + 1u) * 64u);
    }
}

FORCE_INLINE void zero_blk4_slot(uint32_t p_out, uint32_t s) {
    const uint32_t fr  = s >> 2;
    const uint32_t sub = s & 3u;
    const uint32_t r4  = sub << 2;
    const uint32_t f0  = fr << 1;
    const uint32_t f1  = f0 + 1u;
    const uint32_t e0i = f0 * 4u + sub;
    const uint32_t e1i = f1 * 4u + sub;
    const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
    const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

    for (uint32_t d = 0; d < DHT; ++d) {
        const uint32_t tb = p_out + d * TB8;
        uint32_t* t_exp = reinterpret_cast<uint32_t*>(tb);
        t_exp[e0i] = 0u;
        t_exp[e1i] = 0u;
        zero64_l1(tb + m0o);
        zero64_l1(tb + m1o);
    }
}
} // namespace

void kernel_main() {
    constexpr uint32_t ROLE      = get_compile_time_arg_val(0);
    constexpr uint32_t R_ACT     = get_compile_time_arg_val(1);
    constexpr uint32_t R_PER_STR = get_compile_time_arg_val(2);
    constexpr uint32_t W_B       = get_compile_time_arg_val(3);
    constexpr uint32_t NKV       = get_compile_time_arg_val(4);
    constexpr uint32_t NB_MAX_4  = get_compile_time_arg_val(5);
    constexpr uint32_t N_CORES   = get_compile_time_arg_val(6);
    constexpr uint32_t PT_BYTES  = get_compile_time_arg_val(7);
    constexpr uint32_t POS_BYTES = get_compile_time_arg_val(8);
    constexpr uint32_t N_RGRP    = get_compile_time_arg_val(9);
    constexpr uint32_t PT_COLS   = PT_BYTES >> 2;

    constexpr auto ks_a = TensorAccessorArgs<10>();
    constexpr auto vs_a = TensorAccessorArgs<ks_a.next_compile_time_args_offset()>();
    constexpr auto bi_a = TensorAccessorArgs<vs_a.next_compile_time_args_offset()>();
    constexpr auto ps_a = TensorAccessorArgs<bi_a.next_compile_time_args_offset()>();
    constexpr auto kg_a = TensorAccessorArgs<ps_a.next_compile_time_args_offset()>();
    constexpr auto vg_a = TensorAccessorArgs<kg_a.next_compile_time_args_offset()>();
    constexpr auto pt_a = TensorAccessorArgs<vg_a.next_compile_time_args_offset()>();

    const uint32_t cid           = get_arg_val<uint32_t>(0);
    const uint32_t ks_addr       = get_common_arg_val<uint32_t>(0);
    const uint32_t vs_addr       = get_common_arg_val<uint32_t>(1);
    const uint32_t bi_addr       = get_common_arg_val<uint32_t>(2);
    const uint32_t ps_addr       = get_common_arg_val<uint32_t>(3);
    const uint32_t kg_addr       = get_common_arg_val<uint32_t>(4);
    const uint32_t vg_addr       = get_common_arg_val<uint32_t>(5);
    const uint32_t pt_addr       = get_common_arg_val<uint32_t>(6);
    const uint32_t base_stream_b = get_common_arg_val<uint32_t>(7);
    const uint32_t dst_row0      = get_common_arg_val<uint32_t>(8);
    const uint32_t pos_row0      = get_common_arg_val<uint32_t>(9);
    const uint32_t bi_row0       = get_common_arg_val<uint32_t>(10);

    constexpr uint32_t TOTAL_U = NKV * PAGES_PER_ROW * N_RGRP;
    if (cid >= TOTAL_U) return;

    const auto src_acc = (ROLE == 0u)
        ? TensorAccessor(ks_a, ks_addr, TB8)
        : TensorAccessor(vs_a, vs_addr, TB8);
    const auto dst_acc = (ROLE == 0u)
        ? TensorAccessor(kg_a, kg_addr, TB8)
        : TensorAccessor(vg_a, vg_addr, TB8);
    const auto bi_acc = TensorAccessor(bi_a, bi_addr, BI_PAGE);
    const auto ps_acc = TensorAccessor(ps_a, ps_addr, POS_BYTES);
    const auto pt_acc = TensorAccessor(pt_a, pt_addr, PT_BYTES);

    constexpr uint32_t cb_work  = (ROLE == 0u) ? 0u : 2u;
    constexpr uint32_t cb_meta  = (ROLE == 0u) ? 1u : 3u;
    constexpr uint32_t cb_cache = (ROLE == 0u) ? 4u : 5u;
    constexpr uint32_t cb_pt    = (ROLE == 0u) ? 6u : 7u;

    const uint32_t p_work = get_write_ptr(cb_work);
    const uint32_t p_tmp  = p_work;
    const uint32_t p_out0 = p_work + 8u * TB8;
    const uint32_t p_out1 = p_work + 16u * TB8;

    const uint32_t p_meta = get_write_ptr(cb_meta);
    const uint32_t p_blks = p_meta;
    const uint32_t p_pos  = p_meta + R_ACT * 64u;
    const uint32_t p_pt   = get_write_ptr(cb_pt);

    uint32_t* c_tag = nullptr;
    uint32_t p_cdata = 0u;
    if constexpr (R_ACT > 1u) {
        const uint32_t p_c = get_write_ptr(cb_cache);
        c_tag   = reinterpret_cast<uint32_t*>(p_c);
        p_cdata = p_c + CACHE_N * 4u;
    }

    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    bool has_wr = false;
    uint32_t bank = 0u;

    noc_async_read(ps_acc.get_noc_addr(0), p_pos, POS_BYTES);
    for (uint32_t lb = 0; lb < W_B; ++lb) {
        noc_async_read(pt_acc.get_noc_addr(base_stream_b + lb), p_pt + lb * PT_BYTES, PT_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t* pos_all = reinterpret_cast<const uint32_t*>(p_pos) + pos_row0;
    const uint32_t* pt_base = reinterpret_cast<const uint32_t*>(p_pt);

    constexpr uint32_t SB_PER = W_B / N_RGRP;
    constexpr uint32_t SB_REM = W_B % N_RGRP;

    for (uint32_t u = cid; u < TOTAL_U; u += N_CORES) {
        const uint32_t g     = (N_RGRP == 1u) ? 0u : (u % N_RGRP);
        const uint32_t hp    = (N_RGRP == 1u) ? u  : (u / N_RGRP);
        const uint32_t h     = (NKV == 1u) ? 0u : (hp / PAGES_PER_ROW);
        const uint32_t p_loc = (NKV == 1u) ? hp : (hp - h * PAGES_PER_ROW);
        const uint32_t h_off = h * NB_MAX_4;

        const uint32_t sb0    = (N_RGRP == 1u) ? 0u : (g * SB_PER + ((g < SB_REM) ? g : SB_REM));
        const uint32_t sb_cnt = (N_RGRP == 1u) ? W_B : (SB_PER + ((g < SB_REM) ? 1u : 0u));
        const uint32_t r0     = sb0 * R_PER_STR;
        const uint32_t r1     = (sb0 + sb_cnt) * R_PER_STR;
        if (r0 >= r1) continue;

        if (p_loc < 64u) {
            const uint32_t boff = (p_loc * 32u) & ~63u;
            for (uint32_t r = r0; r < r1; ++r) {
                noc_async_read(bi_acc.get_noc_addr(bi_row0 + r) + boff, p_blks + r * 64u, 64u);
            }
            if constexpr (R_ACT > 1u) {
                for (uint32_t i = 0; i < CACHE_N; ++i) c_tag[i] = 0xFFFFFFFFu;
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }

        const uint32_t woff = (p_loc & 1u) * 8u;

        for (uint32_t r = r0; r < r1; ++r) {
            const uint32_t p_out    = (bank == 0u) ? p_out0 : p_out1;
            const uint32_t p_r_cur  = pos_all[r];
            const bool     is_short = (p_r_cur < 2048u);
            const uint32_t b4_lim   = (p_r_cur >> 2) + 1u;
            const uint32_t lb       = (R_PER_STR == 1u) ? r : (r / R_PER_STR);
            const uint32_t* pt_r    = pt_base + lb * PT_COLS;

            if (p_loc < 64u) {
                const uint32_t* row_blks = reinterpret_cast<const uint32_t*>(p_blks + r * 64u) + woff;

                if constexpr (R_ACT == 1u) {
                    bool valid[8];
                    for (uint32_t s = 0; s < 8u; ++s) {
                        const uint32_t b4 = is_short
                            ? ((p_loc * 8u + s < b4_lim) ? (p_loc * 8u + s) : 0xFFFFFFFFu)
                            : row_blks[s];
                        if (b4 < NB_MAX_4) {
                            valid[s] = true;
                            const uint32_t phys_b4 = (pt_r[b4 >> 8] << 8) | (b4 & 255u);
                            noc_async_read(src_acc.get_noc_addr(h_off + phys_b4), p_tmp + s * TB8, TB8);
                        } else {
                            valid[s] = false;
                        }
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    for (uint32_t s = 0; s < 8u; ++s) {
                        if (valid[s]) unpack_blk4_slot(p_out, p_tmp + s * TB8, s);
                        else          zero_blk4_slot(p_out, s);
                    }
                } else {
                    uint32_t phys_arr[8];
                    uint32_t src_ptr[8];
                    uint8_t  state[8];
                    uint8_t  c_slot[8];
                    uint32_t used_lo = 0u, used_hi = 0u;
                    uint32_t n_miss = 0u;
                    uint32_t n_hit  = 0u;

                    for (uint32_t s = 0; s < 8u; ++s) {
                        const uint32_t b4 = is_short
                            ? ((p_loc * 8u + s < b4_lim) ? (p_loc * 8u + s) : 0xFFFFFFFFu)
                            : row_blks[s];
                        if (b4 >= NB_MAX_4) {
                            phys_arr[s] = 0xFFFFFFFFu;
                            state[s] = 0u;
                            c_slot[s] = 0xFFu;
                        } else {
                            const uint32_t pb4 = (pt_r[b4 >> 8] << 8) | (b4 & 255u);
                            phys_arr[s] = pb4;
                            const uint32_t ci = cache_hash(pb4);
                            if (c_tag[ci] == pb4) {
                                state[s] = 1u;
                                src_ptr[s] = p_cdata + ci * TB8;
                                c_slot[s] = 0xFFu;
                                if (ci < 32u) used_lo |= (1u << ci);
                                else          used_hi |= (1u << (ci - 32u));
                                n_hit++;
                            } else {
                                state[s] = 2u;
                                c_slot[s] = static_cast<uint8_t>(ci);
                            }
                        }
                    }

                    const bool populate = (r + 1u < r1);
                    for (uint32_t s = 0; s < 8u; ++s) {
                        if (state[s] == 2u) {
                            const uint32_t ci = c_slot[s];
                            const bool is_used = (ci < 32u) ? ((used_lo & (1u << ci)) != 0u) : ((used_hi & (1u << (ci - 32u))) != 0u);
                            uint32_t dst_buf;
                            if (populate && !is_used) {
                                if (ci < 32u) used_lo |= (1u << ci);
                                else          used_hi |= (1u << (ci - 32u));
                                dst_buf = p_cdata + ci * TB8;
                            } else {
                                c_slot[s] = 0xFFu;
                                dst_buf = p_tmp + s * TB8;
                            }
                            src_ptr[s] = dst_buf;
                            noc_async_read(src_acc.get_noc_addr(h_off + phys_arr[s]), dst_buf, TB8);
                            n_miss++;
                        }
                    }

                    if (n_hit > 0u) {
                        for (uint32_t s = 0; s < 8u; ++s) {
                            if (state[s] == 1u) unpack_blk4_slot(p_out, src_ptr[s], s);
                        }
                    }

                    if (n_miss > 0u) {
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                    }
                    for (uint32_t s = 0; s < 8u; ++s) {
                        if (state[s] == 2u) {
                            if (c_slot[s] != 0xFFu) c_tag[c_slot[s]] = phys_arr[s];
                            unpack_blk4_slot(p_out, src_ptr[s], s);
                        } else if (state[s] == 0u) {
                            zero_blk4_slot(p_out, s);
                        }
                    }
                }
            } else {
                const uint32_t p_r      = pos_all[r];
                if (p_r < 2048u) continue;
                const uint32_t tail_len = (p_r + 1u) & 3u;
                const uint32_t b4       = (p_r + 1u) >> 2;
                if (tail_len > 0u && b4 < NB_MAX_4) {
                    const uint32_t phys_b4 = (pt_r[b4 >> 8] << 8) | (b4 & 255u);
                    noc_async_read(src_acc.get_noc_addr(h_off + phys_b4), p_tmp, TB8);
                    for (uint32_t d = 0; d < DHT; ++d) {
                        const uint32_t tb = p_out + d * TB8;
                        noc_async_read(zeros, tb,         512u);
                        noc_async_read(zeros, tb + 512u,  512u);
                        noc_async_read(zeros, tb + 1024u,  64u);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    unpack_blk4_slot(p_out, p_tmp, 0u);
                } else {
                    continue;
                }
            }

            asm volatile("fence" ::: "memory");
            if (has_wr) noc_async_write_barrier();
            const uint32_t dst_base = (((dst_row0 + r) * PAGES_PER_ROW + p_loc) * NKV + h) * DHT;
            for (uint32_t d = 0; d < DHT; ++d) {
                noc_async_write(p_out + d * TB8, dst_acc.get_noc_addr(dst_base + d), TB8);
            }
            has_wr = true;
            bank ^= 1u;
        }
    }

    if (has_wr) noc_async_write_barrier();
}
