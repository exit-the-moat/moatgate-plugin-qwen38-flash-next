// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// kv_range_copy_dm.cpp: 64-core raw tile-page D2D DMA copy of N_TILES contiguous pages (1088 B for bf8, 2048 B for bf16).
// Used to copy shared-prefix tile32 KV directly from _long_bf8.kv_store.{k,v} into DevicePagedKVPool.{k_pool,v_pool}.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_buf = 0;

void kernel_main() {
    constexpr uint32_t PAGE_B  = get_compile_time_arg_val(0);
    constexpr uint32_t NCORES  = get_compile_time_arg_val(1);
    constexpr auto sa = TensorAccessorArgs<2>();
    constexpr auto da = TensorAccessorArgs<sa.next_compile_time_args_offset()>();

    const uint32_t cid     = get_arg_val<uint32_t>(0);
    const uint32_t s_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t d_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t src_t0  = get_common_arg_val<uint32_t>(2);
    const uint32_t dst_t0  = get_common_arg_val<uint32_t>(3);
    const uint32_t n_tiles = get_common_arg_val<uint32_t>(4);

    const auto src = TensorAccessor(sa, s_addr, PAGE_B);
    const auto dst = TensorAccessor(da, d_addr, PAGE_B);

    const uint32_t p = CircularBuffer(cb_buf).get_write_ptr();
    for (uint32_t t = cid; t < n_tiles; t += NCORES) {
        noc_async_read(src.get_noc_addr(src_t0 + t), p, PAGE_B);
        noc_async_read_barrier();
        noc_async_write(p, dst.get_noc_addr(dst_t0 + t), PAGE_B);
        noc_async_write_barrier();
    }
}
