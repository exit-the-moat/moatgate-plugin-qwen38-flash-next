// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// attnpo_mt_writer.cpp: Multi-tile (M = 32*MT, MT = 1..8) post-SDPA writer (8 cores j = 0..7).
// Unpacks row h of batch (mt*32 + r) into row r of tile (mt * NH + h) * 8 + j of [1, M, NH*256].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_build = 2;
constexpr uint32_t rowoff(uint32_t r, uint32_t c) { return (r >> 4) * 1024 + c * 512 + (r & 15) * 32; }

void kernel_main() {
    constexpr uint32_t M  = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t MT = M >> 5;
    constexpr auto o_a = TensorAccessorArgs<2>();
    const uint32_t j = get_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    constexpr uint32_t tb = 2048;
    const auto o = TensorAccessor(o_a, o_addr, tb);
    CircularBuffer co(cb_out), cb(cb_build);
    cb.reserve_back(NH);
    const uint32_t b0 = cb.get_write_ptr();

    for (uint32_t mt = 0; mt < MT; mt++) {
        for (uint32_t r = 0; r < 32; r++) {
            co.wait_front(1);
            const uint32_t src = co.get_read_ptr();
            const uint32_t doff0 = rowoff(r, 0), doff1 = rowoff(r, 1);
            for (uint32_t h = 0; h < NH; h++) {
                noc_async_read(get_noc_addr(src + rowoff(h, 0)), b0 + h * tb + doff0, 32);
                noc_async_read(get_noc_addr(src + rowoff(h, 1)), b0 + h * tb + doff1, 32);
            }
            noc_async_read_barrier();
            co.pop_front(1);
        }
        const uint32_t out_row_base = mt * (NH * 8u);
        for (uint32_t h = 0; h < NH; h++) {
            noc_async_write(b0 + h * tb, o.get_noc_addr(out_row_base + 8u * h + j, 0), tb);
        }
        noc_async_write_barrier();
    }
}
