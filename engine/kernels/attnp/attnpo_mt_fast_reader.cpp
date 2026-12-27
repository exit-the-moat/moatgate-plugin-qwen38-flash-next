// SPDX-License-Identifier: Apache-2.0
// attnpo_mt_fast_reader.cpp: 8*MT-core pipelined post-SDPA reader (1 core per (mt, j), 32 rows/core).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_a = 0, cb_g = 1;

void kernel_main() {
    constexpr auto a_a = TensorAccessorArgs<0>();
    constexpr auto g_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    const uint32_t j      = get_arg_val<uint32_t>(0);
    const uint32_t row0   = get_arg_val<uint32_t>(1);
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t tb = 2048;
    const auto a = TensorAccessor(a_a, a_addr, tb);
    const auto g = TensorAccessor(g_a, g_addr, tb);
    Noc noc;
    CircularBuffer ca(cb_a), cg(cb_g);

    // Pipeline 2 rows at a time to hide DRAM latency (CB depth = 4)
    for (uint32_t r = 0; r < 32u; r += 2u) {
        ca.reserve_back(2);
        cg.reserve_back(2);
        const uint32_t p0 = (row0 + r) * 8u + j;
        const uint32_t p1 = (row0 + r + 1u) * 8u + j;
        noc.async_read(a, ca, tb, {.page_id = p0}, {.offset_bytes = 0});
        noc.async_read(g, cg, tb, {.page_id = p0}, {.offset_bytes = 0});
        noc.async_read(a, ca, tb, {.page_id = p1}, {.offset_bytes = tb});
        noc.async_read(g, cg, tb, {.page_id = p1}, {.offset_bytes = tb});
        noc.async_read_barrier();
        ca.push_back(2);
        cg.push_back(2);
    }
}
