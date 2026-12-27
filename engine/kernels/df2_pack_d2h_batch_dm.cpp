// SPDX-License-Identifier: Apache-2.0
// df2_pack_d2h_batch_dm.cpp: 1-core (Core 0,0) packer + tile-untilizer for Q4_DF2_BATCH_PACK_D2H=1 (default OFF).
// Packs local L1 topk_ag_buf (TK_BYTES) + active draft rows (r % BLOCK != 0) of hp [1, 1, 32*NT_M, 256] bf16 TILE
// into 1 contiguous RM buffer (Core 0,0 L1 when OUT_IS_L1=1 for M<=128, or DRAM when OUT_IS_L1=0 for M=256 to keep
// Core 0,0 L1 free for df2_lmh MT=8!) for a single Card-0 PCIe D2H transfer.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

FORCE_INLINE void copy8_u32(uint32_t* __restrict__ d, const volatile tt_l1_ptr uint32_t* __restrict__ s) {
    uint32_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3];
    uint32_t a4 = s[4], a5 = s[5], a6 = s[6], a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3;
    d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
}

void kernel_main() {
    constexpr uint32_t NT_M      = get_compile_time_arg_val(0);
    constexpr uint32_t BLOCK     = get_compile_time_arg_val(1);
    constexpr uint32_t TK_BYTES  = get_compile_time_arg_val(2);
    constexpr uint32_t HP_NT_W   = get_compile_time_arg_val(3);  // 8 (256 / 32)
    constexpr uint32_t OUT_IS_L1 = get_compile_time_arg_val(4);  // 1: Core(0,0) L1, 0: DRAM TensorAccessor
    constexpr auto hp_a  = TensorAccessorArgs<5>();
    constexpr auto out_a = TensorAccessorArgs<hp_a.next_compile_time_args_offset()>();

    const uint32_t tk_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t hp_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);

    constexpr uint32_t TB         = 2048u;
    constexpr uint32_t S_PER_T    = 32u / BLOCK;
    constexpr uint32_t N_DRAFT    = BLOCK - 1u;
    constexpr uint32_t HP_ROW_B   = HP_NT_W * 64u;  // 512 B for W=256
    constexpr uint32_t TK_ROWS    = TK_BYTES / HP_ROW_B;

    const auto hp = TensorAccessor(hp_a, hp_addr, TB);
    const auto out_ta = TensorAccessor(out_a, out_addr, HP_ROW_B);
    const uint32_t cb_base = CircularBuffer(0).get_write_ptr();
    const uint32_t stg_base = CircularBuffer(1).get_write_ptr();  // 2 * HP_ROW_B staging when OUT_IS_L1==0

    // 1. Copy topk_ag_buf (already in Core 0,0 local L1!) overlapped with tm=0 hp tile reads!
    if constexpr (OUT_IS_L1 == 1u) {
        for (uint32_t off = 0; off < TK_BYTES; off += 8192u) {
            const uint32_t sz = (off + 8192u <= TK_BYTES) ? 8192u : (TK_BYTES - off);
            noc_async_read(get_noc_addr(tk_addr + off), out_addr + off, sz);
        }
    } else {
        for (uint32_t r = 0; r < TK_ROWS; r++) {
            noc_async_write(tk_addr + r * HP_ROW_B, out_ta.get_noc_addr(r), HP_ROW_B);
        }
    }
    if constexpr (NT_M > 0u) {
        for (uint32_t c = 0; c < HP_NT_W; c++) {
            noc_async_read(hp.get_noc_addr(c), cb_base + c * TB, TB);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    // 2. Double-buffered hp tile read + active-row untilize (skipping anchor row e==0)!
    uint32_t stg_slot = 0u;
    for (uint32_t tm = 0; tm < NT_M; tm++) {
        const uint32_t cur_p = cb_base + (tm & 1u) * (HP_NT_W * TB);
        if (tm + 1u < NT_M) {
            const uint32_t nxt_p = cb_base + ((tm + 1u) & 1u) * (HP_NT_W * TB);
            const uint32_t t0 = (tm + 1u) * HP_NT_W;
            for (uint32_t c = 0; c < HP_NT_W; c++) {
                noc_async_read(hp.get_noc_addr(t0 + c), nxt_p + c * TB, TB);
            }
        }
        for (uint32_t s = 0; s < S_PER_T; s++) {
            const uint32_t b = tm * S_PER_T + s;
            for (uint32_t e = 1u; e < BLOCK; e++) {
                const uint32_t r = s * BLOCK + e;
                const uint32_t f0_off = ((r >> 4) << 10) + ((r & 15u) << 5);
                const uint32_t f1_off = f0_off + 512u;
                const uint32_t out_row = b * N_DRAFT + (e - 1u);
                uint32_t dst_addr;
                if constexpr (OUT_IS_L1 == 1u) {
                    dst_addr = out_addr + TK_BYTES + out_row * HP_ROW_B;
                } else {
                    if (stg_slot >= 2u) {
                        noc_async_writes_flushed();
                    }
                    dst_addr = stg_base + (stg_slot & 1u) * HP_ROW_B;
                }
                uint32_t* dst = reinterpret_cast<uint32_t*>(dst_addr);
                for (uint32_t c = 0; c < HP_NT_W; c++) {
                    const uint32_t tp = cur_p + c * TB;
                    copy8_u32(dst + c * 16u,      reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tp + f0_off));
                    copy8_u32(dst + c * 16u + 8u, reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tp + f1_off));
                }
                if constexpr (OUT_IS_L1 == 0u) {
                    asm volatile("fence" ::: "memory");
                    noc_async_write(dst_addr, out_ta.get_noc_addr(TK_ROWS + out_row), HP_ROW_B);
                    stg_slot++;
                }
            }
        }
        if (tm + 1u < NT_M) {
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
    }
    if constexpr (OUT_IS_L1 == 0u) {
        noc_async_write_barrier();
    } else {
        asm volatile("fence" ::: "memory");
    }
}
