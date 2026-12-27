// SPDX-License-Identifier: Apache-2.0
// attnpo_mt_fast_writer.cpp: 8*MT-core direct-L1 post-SDPA writer (zero local NOC reads!).
// Each core (mt, j) unpacks 32 rows of tile mt into NH contiguous output tiles and writes once to DRAM.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16, cb_build = 2;
constexpr uint32_t rowoff32(uint32_t r, uint32_t c) { return ((r >> 4) * 256u) + (c * 128u) + ((r & 15u) * 8u); }

void kernel_main() {
    constexpr uint32_t NH = get_compile_time_arg_val(0);
    constexpr auto o_a = TensorAccessorArgs<1>();
    const uint32_t j      = get_arg_val<uint32_t>(0);
    const uint32_t mt     = get_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t tb = 2048u;
    const auto o = TensorAccessor(o_a, o_addr, tb);
    CircularBuffer co(cb_out), cb(cb_build);
    cb.reserve_back(NH);
    const uint32_t b0 = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* dst_base = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b0);

    for (uint32_t r = 0; r < 32u; r++) {
        co.wait_front(1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(co.get_read_ptr());
        const uint32_t doff0 = rowoff32(r, 0), doff1 = rowoff32(r, 1);
        for (uint32_t h = 0; h < NH; h++) {
            const uint32_t soff0 = rowoff32(h, 0), soff1 = rowoff32(h, 1);
            volatile tt_l1_ptr uint32_t* d0 = dst_base + h * 512u + doff0;
            volatile tt_l1_ptr uint32_t* d1 = dst_base + h * 512u + doff1;
            const volatile tt_l1_ptr uint32_t* s0 = src + soff0;
            const volatile tt_l1_ptr uint32_t* s1 = src + soff1;
            #pragma GCC unroll 8
            for (uint32_t w = 0; w < 8u; w++) {
                d0[w] = s0[w];
                d1[w] = s1[w];
            }
        }
        co.pop_front(1);
    }
    asm volatile("fence" ::: "memory");
    const uint32_t out_row_base = mt * (NH * 8u);
    for (uint32_t h = 0; h < NH; h++) {
        noc_async_write(b0 + h * tb, o.get_noc_addr(out_row_base + 8u * h + j, 0), tb);
    }
    noc_async_write_barrier();
}
