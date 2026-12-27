// SPDX-License-Identifier: Apache-2.0
// qsa_meta_unpack_rope_dm.cpp: MT-core on-device unpack of coalesced QSA metadata + 100% bit-exact RoPE!
// Core 0 unpacks pos_all, vlen_all, curpos_gather, and sdpa_slices.
// Every core mt = 0..MT-1 reads pos[mt*32 .. mt*32+31] -> fetches [cos_64 | sin_64] from on-device
// cos_sin_tab_d ([TAB_LEN, 128] bf16 RM = 256 B/row) -> writes bcs_all_d AND packs cos256/sin256
// tiles (mt*8 + 0, mt*8 + 1) in exact 32x32 TILE_LAYOUT! (Cols 64..255 stay pre-initialized 1.0/0.0.)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

static FORCE_INLINE void pack_row_to_2tiles(
    volatile tt_l1_ptr uint32_t* t0,
    volatile tt_l1_ptr uint32_t* t1,
    const volatile tt_l1_ptr uint32_t* src32,
    uint32_t r
) {
    const uint32_t f_row = (r >> 4) * 256u + (r & 15u) * 8u;
    volatile tt_l1_ptr uint32_t* d00 = t0 + f_row;
    volatile tt_l1_ptr uint32_t* d01 = t0 + f_row + 128u;
    volatile tt_l1_ptr uint32_t* d10 = t1 + f_row;
    volatile tt_l1_ptr uint32_t* d11 = t1 + f_row + 128u;
    #pragma GCC unroll 8
    for (uint32_t w = 0; w < 8u; w++) {
        d00[w] = src32[w];
        d01[w] = src32[8u + w];
        d10[w] = src32[16u + w];
        d11[w] = src32[24u + w];
    }
}

static FORCE_INLINE void fill_row_const_2tiles(
    volatile tt_l1_ptr uint32_t* t0,
    volatile tt_l1_ptr uint32_t* t1,
    uint32_t val32,
    uint32_t r
) {
    const uint32_t f_row = (r >> 4) * 256u + (r & 15u) * 8u;
    volatile tt_l1_ptr uint32_t* d00 = t0 + f_row;
    volatile tt_l1_ptr uint32_t* d01 = t0 + f_row + 128u;
    volatile tt_l1_ptr uint32_t* d10 = t1 + f_row;
    volatile tt_l1_ptr uint32_t* d11 = t1 + f_row + 128u;
    #pragma GCC unroll 8
    for (uint32_t w = 0; w < 8u; w++) {
        d00[w] = val32;
        d01[w] = val32;
        d10[w] = val32;
        d11[w] = val32;
    }
}

void kernel_main() {
    constexpr uint32_t PACK_BYTES = get_compile_time_arg_val(0);
    constexpr uint32_t POS_BYTES  = get_compile_time_arg_val(1);
    constexpr uint32_t VLEN_BYTES = get_compile_time_arg_val(2);
    constexpr uint32_t CP_BYTES   = get_compile_time_arg_val(3);
    constexpr uint32_t N_SL       = get_compile_time_arg_val(4);
    constexpr uint32_t M_REAL     = get_compile_time_arg_val(5);

    constexpr auto pk_a  = TensorAccessorArgs<6>();
    constexpr auto po_a  = TensorAccessorArgs<pk_a.next_compile_time_args_offset()>();
    constexpr auto vl_a  = TensorAccessorArgs<po_a.next_compile_time_args_offset()>();
    constexpr auto cp_a  = TensorAccessorArgs<vl_a.next_compile_time_args_offset()>();
    constexpr auto tab_a = TensorAccessorArgs<cp_a.next_compile_time_args_offset()>();
    constexpr auto c2_a  = TensorAccessorArgs<tab_a.next_compile_time_args_offset()>();
    constexpr auto s2_a  = TensorAccessorArgs<c2_a.next_compile_time_args_offset()>();
    constexpr auto bcs_a = TensorAccessorArgs<s2_a.next_compile_time_args_offset()>();
    constexpr auto sl_a  = TensorAccessorArgs<bcs_a.next_compile_time_args_offset()>();

    const uint32_t mt = get_arg_val<uint32_t>(0);

    const auto pk  = TensorAccessor(pk_a,  get_common_arg_val<uint32_t>(0), PACK_BYTES);
    const auto po  = TensorAccessor(po_a,  get_common_arg_val<uint32_t>(1), POS_BYTES);
    const auto vl  = TensorAccessor(vl_a,  get_common_arg_val<uint32_t>(2), VLEN_BYTES);
    const auto cp  = TensorAccessor(cp_a,  get_common_arg_val<uint32_t>(3), CP_BYTES);
    const auto tab = TensorAccessor(tab_a, get_common_arg_val<uint32_t>(4), 256u);
    const auto c2  = TensorAccessor(c2_a,  get_common_arg_val<uint32_t>(5), 2048u);
    const auto s2  = TensorAccessor(s2_a,  get_common_arg_val<uint32_t>(6), 2048u);
    const auto bcs = TensorAccessor(bcs_a, get_common_arg_val<uint32_t>(7), 256u);

    // CB0: PACK_BYTES, CB1: 32*256B = 8192B (pos rows), CB2: 32*256B = 8192B (bcs rows), CB3: 4*2048B = 8192B (c0,c1,s0,s1)
    const uint32_t pk_buf  = CircularBuffer(0).get_write_ptr();
    const uint32_t row_buf = CircularBuffer(1).get_write_ptr();
    const uint32_t bcs_buf = CircularBuffer(2).get_write_ptr();
    const uint32_t til_buf = CircularBuffer(3).get_write_ptr();

    noc_async_read(pk.get_noc_addr(0), pk_buf, PACK_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();

    // Core 0 unpacks pos_all, vlen_all, curpos_gather, and sdpa_slices
    if (mt == 0u) {
        const uint32_t off_vlen = POS_BYTES;
        const uint32_t off_cp   = POS_BYTES + VLEN_BYTES;
        noc_async_write(pk_buf,            po.get_noc_addr(0), POS_BYTES);
        noc_async_write(pk_buf + off_vlen, vl.get_noc_addr(0), VLEN_BYTES);
        noc_async_write(pk_buf + off_cp,   cp.get_noc_addr(0), CP_BYTES);
        for (uint32_t s = 0; s < N_SL; s++) {
            const auto sl = TensorAccessor(sl_a, get_common_arg_val<uint32_t>(8u + s), 256u);
            noc_async_write(pk_buf + off_cp + s * 256u, sl.get_noc_addr(0), 256u);
        }
    }

    const volatile tt_l1_ptr uint32_t* pos_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pk_buf);
    const uint32_t r_base = mt * 32u;
    const uint32_t r_valid = (M_REAL > r_base) ? ((M_REAL - r_base < 32u) ? (M_REAL - r_base) : 32u) : 0u;

    // Issue ALL 32 pos reads + 32 blk4-aligned bcs reads in ONE async batch!
    for (uint32_t r = 0; r < r_valid; r++) {
        const uint32_t p = pos_u32[r_base + r];
        const uint32_t jb = p & ~3u;
        noc_async_read(tab.get_noc_addr(p),  row_buf + r * 256u, 256u);
        noc_async_read(tab.get_noc_addr(jb), bcs_buf + r * 256u, 256u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    // Write bcs_all_d rows [r_base .. r_base+r_valid-1] directly from bcs_buf!
    for (uint32_t r = 0; r < r_valid; r++) {
        noc_async_write(bcs_buf + r * 256u, bcs.get_noc_addr(r_base + r), 256u);
    }

    // Pack exact cos256 (t0, t1) and sin256 (s0, s1) tiles in L1
    volatile tt_l1_ptr uint32_t* tc0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(til_buf);
    volatile tt_l1_ptr uint32_t* tc1 = tc0 + 512u;
    volatile tt_l1_ptr uint32_t* ts0 = tc0 + 1024u;
    volatile tt_l1_ptr uint32_t* ts1 = tc0 + 1536u;

    for (uint32_t r = 0; r < r_valid; r++) {
        const volatile tt_l1_ptr uint32_t* rp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(row_buf + r * 256u);
        pack_row_to_2tiles(tc0, tc1, rp,       r);
        pack_row_to_2tiles(ts0, ts1, rp + 32u, r);
    }
    for (uint32_t r = r_valid; r < 32u; r++) {
        fill_row_const_2tiles(tc0, tc1, 0x3F803F80u, r);
        fill_row_const_2tiles(ts0, ts1, 0u,          r);
    }
    asm volatile("fence" ::: "memory");

    const uint32_t t_base = mt * 8u;
    noc_async_write(til_buf,         c2.get_noc_addr(t_base),      2048u);
    noc_async_write(til_buf + 2048u, c2.get_noc_addr(t_base + 1u), 2048u);
    noc_async_write(til_buf + 4096u, s2.get_noc_addr(t_base),      2048u);
    noc_async_write(til_buf + 6144u, s2.get_noc_addr(t_base + 1u), 2048u);
    noc_async_write_barrier();
}
