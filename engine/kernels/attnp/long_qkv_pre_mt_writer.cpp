// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// long_qkv_pre_mt_writer.cpp: Multi-tile (M = 1..256) direct writer for Q/K/V/gate/qi/ki!
//   WROLE == 0 (Q, gate): writes heads [h0, h0+hs) to pg0 = 8*srow of [1, M, NH, 256].
//   WROLE == 1 (K, V):    writes NKV heads of row `srow` into [1, NKV, M_PAD, 256] (MT tiles/head).
//   WROLE == 2 (QI):      writes 4 heads of row `srow` into subgroup sg=srow>>3, b=srow&7 of [1, N_SG, 32, 128].
//   WROLE == 3 (KI):      writes row 0 of 4 tiles into row `srow` of [1, 1, M_PAD, 128].
//
// Compile-time args: [WROLE, M_ROWS, ROW_STRIDE, MT_TILES, acc(dst)]
// Per-core runtime args: [d_addr, srow0, h0_or_nkv, hs_or_M, last_flag]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16;

constexpr uint32_t rowoff(uint32_t r, uint32_t c) {
    return (r >> 4) * 1024u + c * 512u + (r & 15u) * 32u;
}

void kernel_main() {
    constexpr uint32_t WROLE      = get_compile_time_arg_val(0);
    constexpr uint32_t M_ROWS     = get_compile_time_arg_val(1);
    constexpr uint32_t ROW_STRIDE = get_compile_time_arg_val(2);
    constexpr uint32_t MT_TILES   = get_compile_time_arg_val(3);
    constexpr auto d_a            = TensorAccessorArgs<4>();

    const uint32_t d_addr = get_arg_val<uint32_t>(0);
    const uint32_t srow0  = get_arg_val<uint32_t>(1);
    const uint32_t arg2   = get_arg_val<uint32_t>(2);
    const uint32_t arg3   = get_arg_val<uint32_t>(3);
    const uint32_t arg4   = get_arg_val<uint32_t>(4);
    if (srow0 >= M_ROWS) return;

    constexpr uint32_t tb = 2048u;
    constexpr uint32_t NT = (WROLE >= 2u) ? 4u : 8u;
    const auto d = TensorAccessor(d_a, d_addr, tb);
    CircularBuffer co(cb_out);

    for (uint32_t srow = srow0; srow < M_ROWS; srow += ROW_STRIDE) {
        co.wait_front(NT);
        const uint32_t rp = co.get_read_ptr();

        if constexpr (WROLE == 0u) {
            const uint32_t pg0 = 8u * srow, h0 = arg2, hs = arg3, last = arg4;
            for (uint32_t t = 0; t < 8u; t++) {
                for (uint32_t f = 0; f < 2u; f++) {
                    noc_async_write(rp + t * tb + f * 512u + h0 * 32u, d.get_noc_addr(pg0 + t, f * 512u + h0 * 32u), hs * 32u);
                }
                if (last) {
                    noc_async_write(rp + t * tb + 1024u, d.get_noc_addr(pg0 + t, 1024u), 1024u);
                }
            }
        } else if constexpr (WROLE == 1u) {
            const uint32_t nkv = arg2;
            const uint32_t mt = srow >> 5;
            const uint32_t lr = srow & 31u;
            const uint32_t ro0 = rowoff(lr, 0);
            const uint32_t ro1 = rowoff(lr, 1);
            for (uint32_t h = 0; h < nkv; h++) {
                const uint32_t pg_base = (h * MT_TILES + mt) * 8u;
                for (uint32_t t = 0; t < 8u; t++) {
                    noc_async_write(rp + t * tb + h * 32u,        d.get_noc_addr(pg_base + t, ro0), 32u);
                    noc_async_write(rp + t * tb + 512u + h * 32u, d.get_noc_addr(pg_base + t, ro1), 32u);
                }
            }
        } else if constexpr (WROLE == 2u) {
            const uint32_t sg = srow >> 3;
            const uint32_t b  = srow & 7u;
            const uint32_t pg_base = sg * 4u;
            static constexpr uint32_t f0_off[4] = {0u, 256u, 1024u, 1280u};
            static constexpr uint32_t f1_off[4] = {512u, 768u, 1536u, 1792u};
            for (uint32_t t = 0; t < 4u; t++) {
                for (uint32_t h = 0; h < 4u; h++) {
                    noc_async_write(rp + t * tb + h * 32u,        d.get_noc_addr(pg_base + t, f0_off[h] + b * 32u), 32u);
                    noc_async_write(rp + t * tb + 512u + h * 32u, d.get_noc_addr(pg_base + t, f1_off[h] + b * 32u), 32u);
                }
            }
        } else {
            const uint32_t mt = srow >> 5;
            const uint32_t lr = srow & 31u;
            const uint32_t ro0 = rowoff(lr, 0);
            const uint32_t ro1 = rowoff(lr, 1);
            const uint32_t pg_base = mt * 4u;
            for (uint32_t t = 0; t < 4u; t++) {
                noc_async_write(rp + t * tb,        d.get_noc_addr(pg_base + t, ro0), 32u);
                noc_async_write(rp + t * tb + 512u, d.get_noc_addr(pg_base + t, ro1), 32u);
            }
        }

        noc_async_write_barrier();
        co.pop_front(NT);
    }

    // Zero unused tail rows if M_ROWS is not aligned (done once by srow0 == 0)
    if (srow0 == 0u) {
        if constexpr (WROLE == 2u) {
            const uint32_t tail_r = M_ROWS & 7u;
            if (tail_r > 0u) {
                const uint32_t last_sg = M_ROWS >> 3;
                const uint32_t zbytes = (8u - tail_r) * 32u;
                static constexpr uint32_t f0_off[4] = {0u, 256u, 1024u, 1280u};
                static constexpr uint32_t f1_off[4] = {512u, 768u, 1536u, 1792u};
                for (uint32_t t = 0; t < 4u; t++) {
                    for (uint32_t h = 0; h < 4u; h++) {
                        noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(last_sg * 4u + t, f0_off[h] + tail_r * 32u), zbytes);
                        noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(last_sg * 4u + t, f1_off[h] + tail_r * 32u), zbytes);
                    }
                }
                noc_async_write_barrier();
            }
        }
    }
}
