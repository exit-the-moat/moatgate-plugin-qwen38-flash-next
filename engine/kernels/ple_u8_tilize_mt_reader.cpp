// SPDX-License-Identifier: Apache-2.0
// ple_u8_tilize_mt_reader.cpp: 80/110-core fused u8 -> bf16 LUT decode for MT PLE (HT_BLK=4).
// Each core reads ONLY its own 128-byte u8 strip (32 rows x 128 B = 4 KB) from [1, 1, M, H/2] bf16 RM
// (ROW_B = H bytes/row), decodes via 256-entry bf16 LUT (bit-exact with HostPLE._lut_u16), and feeds
// 4-tile RM strips into cb_in for hardware tilize_block(cb_in, 4, cb_out).
// Trace-safe: calls invalidate_l1_cache() after noc_async_read_barrier() on BOTH LUT and raw u8 strips.
//
// Compile-time args: [NT, HT_BLK, NC] + TensorAccessorArgs(raw_u8) + TensorAccessorArgs(lut_dev)
// Common runtime args: [raw_addr, lut_addr, MT]
// Per-core runtime args: [me]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in  = 0;
constexpr uint32_t cb_lut = 1;
constexpr uint32_t cb_raw = 2;

void kernel_main() {
    constexpr uint32_t NT      = get_compile_time_arg_val(0); // 80 for H=2560
    constexpr uint32_t HT_BLK  = get_compile_time_arg_val(1); // 4
    constexpr uint32_t NC      = get_compile_time_arg_val(2); // grid cores (e.g. 110)
    constexpr uint32_t NSTRIPS = NT / HT_BLK;                 // 20
    constexpr uint32_t ROW_B   = NT * 32u;                    // 2560 B raw u8 per row
    constexpr uint32_t BLK_E   = HT_BLK * 32u;                // 128 B raw u8 per strip row

    constexpr auto raw_a = TensorAccessorArgs<3>();
    constexpr auto lut_a = TensorAccessorArgs<raw_a.next_compile_time_args_offset()>();

    const uint32_t raw_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t lut_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t MT       = get_common_arg_val<uint32_t>(2);
    const uint32_t me       = get_arg_val<uint32_t>(0);

    const uint32_t njobs = MT * NSTRIPS;
    const uint32_t per   = njobs / NC;
    const uint32_t rem   = njobs - per * NC;
    const uint32_t nj    = per + (me < rem ? 1u : 0u);
    const uint32_t j0    = me * per + (me < rem ? me : rem);
    if (nj == 0u) return;

    const auto rawT = TensorAccessor(raw_a, raw_addr, ROW_B);
    const auto lutT = TensorAccessor(lut_a, lut_addr, 512u);

    CircularBuffer cin(cb_in), clut(cb_lut), craw(cb_raw);

    // Load 256-entry bf16 LUT (512 B) once into L1
    clut.reserve_back(1);
    const uint32_t lut_l1 = clut.get_write_ptr();
    noc_async_read(lutT.get_noc_addr(0), lut_l1, 512u);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint16_t* lut = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(lut_l1);

    craw.reserve_back(1);
    const uint32_t raw_l1 = craw.get_write_ptr();

    for (uint32_t j = j0; j < j0 + nj; j++) {
        const uint32_t mt      = j / NSTRIPS;
        const uint32_t st      = j - mt * NSTRIPS;
        const uint32_t rbase   = mt * 32u;
        const uint32_t col_off = st * BLK_E;

        for (uint32_t r = 0u; r < 32u; r++) {
            noc_async_read(rawT.get_noc_addr(rbase + r, col_off), raw_l1 + r * BLK_E, BLK_E);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        cin.reserve_back(HT_BLK);
        const uint32_t dst_base = cin.get_write_ptr();
        for (uint32_t r = 0u; r < 32u; r++) {
            const volatile tt_l1_ptr uint32_t* s32 =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(raw_l1 + r * BLK_E);
            volatile tt_l1_ptr uint32_t* d32 =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base + r * (BLK_E * 2u));
            #pragma GCC unroll 8
            for (uint32_t k = 0u; k < BLK_E / 4u; k++) {
                const uint32_t w = s32[k];
                const uint32_t v0 = static_cast<uint32_t>(lut[w & 0xFFu])
                                  | (static_cast<uint32_t>(lut[(w >> 8) & 0xFFu]) << 16);
                const uint32_t v1 = static_cast<uint32_t>(lut[(w >> 16) & 0xFFu])
                                  | (static_cast<uint32_t>(lut[w >> 24]) << 16);
                d32[2u * k]      = v0;
                d32[2u * k + 1u] = v1;
            }
        }
        asm volatile("fence" ::: "memory");
        cin.push_back(HT_BLK);
    }

    craw.push_back(1);
    craw.wait_front(1);
    craw.pop_front(1);
    clut.push_back(1);
    clut.wait_front(1);
    clut.pop_front(1);
}
