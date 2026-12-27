// SPDX-License-Identifier: Apache-2.0
// df2_attn_pack_batch_dm.cpp: All-core (up to 110c) double-buffered pack oc_dr [B, NH, BLOCK, 128] -> oc_flat [1, 1, 32*NT_M, NH*128].
// Opt-in behind Q4_DF2_BATCH_FAST_V2=1 (default OFF).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 8u
#endif
#ifndef DF2_NH
#define DF2_NH 8u
#endif
#ifndef DF2_NC_PACK
#define DF2_NC_PACK 110u
#endif
constexpr uint32_t cb_buf = 0;

void kernel_main() {
    constexpr uint32_t NT_M = get_compile_time_arg_val(0);
    constexpr auto ia = TensorAccessorArgs<1>();
    constexpr auto oa = TensorAccessorArgs<ia.next_compile_time_args_offset()>();

    constexpr uint32_t NH_TILES  = DF2_NH * 4u;
    constexpr uint32_t TOT_TILES = NT_M * NH_TILES;
    constexpr uint32_t BSZ       = DF2_BLOCK_SZ;
    constexpr uint32_t S_HALF    = 16u / BSZ;
    constexpr uint32_t S_PER_T   = 32u / BSZ;
    constexpr uint32_t ROW_BYTES = BSZ * 32u;

    const uint32_t c = get_arg_val<uint32_t>(0);
    const auto inp = TensorAccessor(ia, get_common_arg_val<uint32_t>(0), 2048);
    const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(1), 2048);

    const uint32_t p_base = CircularBuffer(cb_buf).get_write_ptr();
    uint32_t slot = 0u;
    bool has_write = false;

    for (uint32_t idx = c; idx < TOT_TILES; idx += DF2_NC_PACK) {
        const uint32_t tm  = idx / NH_TILES;
        const uint32_t col = idx - tm * NH_TILES;
        const uint32_t h   = col >> 2;
        const uint32_t tc  = col & 3u;
        const uint32_t p   = p_base + (slot & 1u) * 2048u;

        if (has_write && slot >= 2u) {
            noc_async_writes_flushed();
        }
        for (uint32_t s = 0; s < S_PER_T; s++) {
            const uint32_t b = tm * S_PER_T + s;
            const uint32_t tid = (b * DF2_NH + h) * 4u + tc;
            const uint32_t dst_f0 = p + (s / S_HALF) * 1024u + (s % S_HALF) * ROW_BYTES;
            const uint32_t dst_f1 = dst_f0 + 512u;
            noc_async_read(inp.get_noc_addr(tid, 0),   dst_f0, ROW_BYTES);
            noc_async_read(inp.get_noc_addr(tid, 512), dst_f1, ROW_BYTES);
        }
        noc_async_read_barrier();
        noc_async_write(p, out.get_noc_addr(idx), 2048);
        has_write = true;
        slot++;
    }
    if (has_write) {
        noc_async_write_barrier();
    }
}
