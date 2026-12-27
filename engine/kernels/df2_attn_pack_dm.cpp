// SPDX-License-Identifier: Apache-2.0
// df2_attn_pack_dm.cpp: direct pack oc_dr [B, NH, BLOCK, 128] DRAM -> oc_flat [1, 1, 32*NT_M, NH*128].
// Supports Qwen4 (NH=16 -> 64 tiles, 64c TPC=1), Qwen3.8 (NH=32 -> 128 tiles, 64c TPC=2),
// and TP4-sharded Qwen3.8 (NH_L=8 -> 32 tiles, 32c TPC=1).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 8u
#endif
#ifndef DF2_NH
#define DF2_NH 16u
#endif
#ifndef DF2_NC_PACK
#define DF2_NC_PACK 64u
#endif
constexpr uint32_t cb_buf = 0;

void kernel_main() {
    constexpr uint32_t NT_M = get_compile_time_arg_val(0);
    constexpr auto ia = TensorAccessorArgs<1>();
    constexpr auto oa = TensorAccessorArgs<ia.next_compile_time_args_offset()>();

    constexpr uint32_t NH_TILES = DF2_NH * 4u;
    constexpr uint32_t TPC = NH_TILES / DF2_NC_PACK;
    constexpr uint32_t BSZ = DF2_BLOCK_SZ;
    constexpr uint32_t S_HALF = 16u / BSZ;
    constexpr uint32_t S_PER_T = 32u / BSZ;
    constexpr uint32_t ROW_BYTES = BSZ * 32u;

    const uint32_t c = get_arg_val<uint32_t>(0);
    const auto inp = TensorAccessor(ia, get_common_arg_val<uint32_t>(0), 2048);
    const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(1), 2048);

    CircularBuffer cb(cb_buf);
    const uint32_t p = cb.get_write_ptr();

    for (uint32_t tm = 0; tm < NT_M; tm++) {
        for (uint32_t k = 0; k < TPC; k++) {
            const uint32_t col = c * TPC + k;
            const uint32_t h  = col >> 2;
            const uint32_t tc = col & 3u;
            for (uint32_t s = 0; s < S_PER_T; s++) {
                const uint32_t b = tm * S_PER_T + s;
                const uint32_t tid = (b * DF2_NH + h) * 4u + tc;
                const uint32_t dst_f0 = p + (s / S_HALF) * 1024u + (s % S_HALF) * ROW_BYTES;
                const uint32_t dst_f1 = dst_f0 + 512u;
                noc_async_read(inp.get_noc_addr(tid, 0),   dst_f0, ROW_BYTES);
                noc_async_read(inp.get_noc_addr(tid, 512), dst_f1, ROW_BYTES);
            }
            noc_async_read_barrier();
            noc_async_write(p, out.get_noc_addr(tm * NH_TILES + col), 2048);
            noc_async_write_barrier();
        }
    }
}
