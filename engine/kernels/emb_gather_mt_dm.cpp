// SPDX-License-Identifier: Apache-2.0
// emb_gather_mt_dm.cpp: 80-110 core Dual-NOC fused embedding gather + hardware tilize (HT_BLK=4) + HC=4 broadcast.
// Reuses already-resident mdl.embed_dev ([V, H] bf16 ROW_MAJOR) -> outputs directly into persistent h_in ([1, HC, M, H] bf16 TILE).
// Trace-safe: calls invalidate_l1_cache() after noc_async_read_barrier() on ids_buf so trace replays never read stale token IDs.
//
// Compile-time args: [ROLE, HT, HT_BLK, HC, NC] + TensorAccessorArgs(emb_rm) + TensorAccessorArgs(ids_rm) + TensorAccessorArgs(h_tile)
// Common runtime args: [emb_addr, ids_addr, h_addr, MT]
// Per-core runtime args: [me]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_rm  = 0;
constexpr uint32_t cb_ids = 1;
constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE        = get_compile_time_arg_val(0);
    constexpr uint32_t HT_         = get_compile_time_arg_val(1); // 80 for H=2560
    constexpr uint32_t HT_BLK      = get_compile_time_arg_val(2); // 4
    constexpr uint32_t HC_         = get_compile_time_arg_val(3); // 4
    constexpr uint32_t NC          = get_compile_time_arg_val(4); // grid cores (e.g. 110)
    constexpr uint32_t NSTRIPS     = HT_ / HT_BLK;                // 20
    constexpr uint32_t ROW_BYTES   = HT_ * 64;                    // 5120 B
    constexpr uint32_t STRIP_BYTES = HT_BLK * 64;                 // 256 B

    constexpr auto e_a = TensorAccessorArgs<5>();
    constexpr auto i_a = TensorAccessorArgs<e_a.next_compile_time_args_offset()>();
    constexpr auto h_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();

    const uint32_t emb_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ids_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t h_addr   = get_common_arg_val<uint32_t>(2);
    const uint32_t MT       = get_common_arg_val<uint32_t>(3);
    const uint32_t me       = get_arg_val<uint32_t>(0);

    const uint32_t njobs = MT * NSTRIPS;
    const uint32_t per   = njobs / NC;
    const uint32_t rem   = njobs - per * NC;
    const uint32_t nj    = per + (me < rem ? 1u : 0u);
    const uint32_t j0    = me * per + (me < rem ? me : rem);
    if (nj == 0u) return;

    if constexpr (ROLE == 0u) {
        const uint32_t ids_bytes = MT * 128u; // M * 4 bytes (single DRAM RM page [1, M] uint32)
        const auto emb_acc = TensorAccessor(e_a, emb_addr, ROW_BYTES);
        const auto ids_acc = TensorAccessor(i_a, ids_addr, ids_bytes);
        CircularBuffer crm(cb_rm), cids(cb_ids);

        cids.reserve_back(1);
        const uint32_t ids_l1 = cids.get_write_ptr();
        noc_async_read(ids_acc.get_noc_addr(0), ids_l1, ids_bytes);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* ids_buf =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1);

        for (uint32_t j = j0; j < j0 + nj; j++) {
            const uint32_t tr       = j / NSTRIPS;
            const uint32_t st       = j - tr * NSTRIPS;
            const uint32_t col_off  = st * STRIP_BYTES;
            const uint32_t row_base = tr * 32u;

            crm.reserve_back(HT_BLK);
            const uint32_t dst = crm.get_write_ptr();
            for (uint32_t r = 0; r < 32u; r++) {
                const uint32_t tok = ids_buf[row_base + r];
                noc_async_read(emb_acc.get_noc_addr(tok, col_off), dst + r * STRIP_BYTES, STRIP_BYTES);
            }
            noc_async_read_barrier();
            crm.push_back(HT_BLK);
        }

        cids.push_back(1);
        cids.wait_front(1);
        cids.pop_front(1);
    } else {
        const auto h_acc = TensorAccessor(h_a, h_addr, 2048);
        const uint32_t stream_tiles = MT * HT_;
        CircularBuffer cout(cb_out);

        for (uint32_t j = j0; j < j0 + nj; j++) {
            const uint32_t tr   = j / NSTRIPS;
            const uint32_t st   = j - tr * NSTRIPS;
            const uint32_t base = tr * HT_ + st * HT_BLK;

            cout.wait_front(HT_BLK);
            const uint32_t src = cout.get_read_ptr();
            for (uint32_t s = 0; s < HC_; s++) {
                const uint32_t sb = s * stream_tiles + base;
                for (uint32_t u = 0; u < HT_BLK; u++) {
                    noc_async_write(src + u * 2048u, h_acc.get_noc_addr(sb + u), 2048u);
                }
            }
            noc_async_writes_flushed();
            cout.pop_front(HT_BLK);
        }
        noc_async_write_barrier();
    }
}
