// SPDX-License-Identifier: Apache-2.0
// ple_u8_tilize_mt_writer.cpp: Write tilized bf16 PLE tiles [1, 1, M, H] into persistent DRAM ple_emb.
// Compile-time args: [NT, HT_BLK, NC] + TensorAccessorArgs(out)
// Common runtime args: [out_addr, MT]
// Per-core runtime args: [me]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT      = get_compile_time_arg_val(0);
    constexpr uint32_t HT_BLK  = get_compile_time_arg_val(1);
    constexpr uint32_t NC      = get_compile_time_arg_val(2);
    constexpr uint32_t NSTRIPS = NT / HT_BLK;
    constexpr auto out_a       = TensorAccessorArgs<3>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t MT       = get_common_arg_val<uint32_t>(1);
    const uint32_t me       = get_arg_val<uint32_t>(0);

    const uint32_t njobs = MT * NSTRIPS;
    const uint32_t per   = njobs / NC;
    const uint32_t rem   = njobs - per * NC;
    const uint32_t nj    = per + (me < rem ? 1u : 0u);
    const uint32_t j0    = me * per + (me < rem ? me : rem);
    if (nj == 0u) return;

    const auto outT = TensorAccessor(out_a, out_addr, 2048u);
    CircularBuffer cout(cb_out);

    for (uint32_t j = j0; j < j0 + nj; j++) {
        const uint32_t mt        = j / NSTRIPS;
        const uint32_t st        = j - mt * NSTRIPS;
        const uint32_t base_tile = mt * NT + st * HT_BLK;

        cout.wait_front(HT_BLK);
        const uint32_t src = cout.get_read_ptr();
        for (uint32_t u = 0u; u < HT_BLK; u++) {
            noc_async_write(src + u * 2048u, outT.get_noc_addr(base_tile + u), 2048u);
        }
        noc_async_writes_flushed();
        cout.pop_front(HT_BLK);
    }
    noc_async_write_barrier();
}
