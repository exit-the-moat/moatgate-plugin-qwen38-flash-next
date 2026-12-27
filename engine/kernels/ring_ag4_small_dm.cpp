// SPDX-License-Identifier: Apache-2.0
// ring_ag4_small_dm.cpp: 2-core bidirectional EDM multicast AllGather for small/medium uint32 RM tensors (<= 64 KB).
// Chunks payloads > 2048 B into <= 2048 B packets cleanly; 1 packet when M*ROW_BYTES <= 2048 B!
// Core 0: Fwd link 0 (tx_range = 3 - r), writes local slice + waits gsem == 3.
// Core 1: Bwd link 0 (tx_range = r).
// Out is 1-core L1 HEIGHT_SHARDED on core (0,0) -> contiguous [4, M, W] at out_addr on c0_phys.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#if defined(COMPILE_FOR_BRISC)
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif

void kernel_main() {
    constexpr uint32_t ROLE      = get_compile_time_arg_val(0);
    constexpr uint32_t M         = get_compile_time_arg_val(1);
    constexpr uint32_t ROW_BYTES = get_compile_time_arg_val(2);
    constexpr auto in_args       = TensorAccessorArgs<3>();

    const uint32_t in_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t gsem_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t my_rank   = get_common_arg_val<uint32_t>(3);
    const uint32_t c0_x      = get_common_arg_val<uint32_t>(4);
    const uint32_t c0_y      = get_common_arg_val<uint32_t>(5);

    const uint32_t tx_range = get_arg_val<uint32_t>(0);
    const uint32_t is_fwd   = get_arg_val<uint32_t>(1);
    constexpr uint32_t NBYTES = M * ROW_BYTES;
    const uint32_t slice_off  = my_rank * NBYTES;
    constexpr uint32_t ROWS_PER_PKT = (2048u / ROW_BYTES > 0u) ? (2048u / ROW_BYTES) : 1u;

#if defined(COMPILE_FOR_NCRISC)
    if (tx_range > 0u || is_fwd == 1u) {
        const auto inT = TensorAccessor(in_args, in_addr, ROW_BYTES);
        for (uint32_t r0 = 0; r0 < M; r0 += ROWS_PER_PKT) {
            const uint32_t cnt = (r0 + ROWS_PER_PKT <= M) ? ROWS_PER_PKT : (M - r0);
            const uint32_t cbytes = cnt * ROW_BYTES;
            cb_reserve_back(0, 1);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t i = 0; i < cnt; i++) {
                noc_async_read(inT.get_noc_addr(r0 + i), dst + i * ROW_BYTES, ROW_BYTES);
            }
            noc_async_read_barrier();
            if (is_fwd == 1u) {
                noc_async_write(dst, get_noc_addr(c0_x, c0_y, out_addr + slice_off + r0 * ROW_BYTES), cbytes);
                noc_async_write_barrier();
            }
            if (tx_range > 0u) {
                cb_push_back(0, 1);
            } else {
                cb_push_back(0, 1);
                cb_wait_front(0, 1);
                cb_pop_front(0, 1);
            }
        }
    }
#else
    if (tx_range > 0u) {
        size_t fa_idx = 2;
        auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fa_idx);
        sender.open_start();

        cb_reserve_back(1, 2);
        const uint32_t hdr_base = get_write_ptr(1);
        volatile tt_l1_ptr uint32_t* hclear = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_base);
        for (uint32_t w = 0; w < 64; w++) hclear[w] = 0u;
        auto* pkt_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base);
        auto* sem_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 128u);
        cb_push_back(1, 2);

        const uint64_t remote_sem = safe_get_noc_addr(c0_x, c0_y, gsem_addr, tt::tt_fabric::edm_to_local_chip_noc);
        sender.open_finish();

        for (uint32_t r0 = 0; r0 < M; r0 += ROWS_PER_PKT) {
            const uint32_t cnt = (r0 + ROWS_PER_PKT <= M) ? ROWS_PER_PKT : (M - r0);
            const uint32_t cbytes = cnt * ROW_BYTES;
            const uint64_t remote_dst = safe_get_noc_addr(
                c0_x, c0_y, out_addr + slice_off + r0 * ROW_BYTES, tt::tt_fabric::edm_to_local_chip_noc);
            cb_wait_front(0, 1);
            const uint32_t src = get_read_ptr(0);
            if (tx_range == 1u) {
                tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_write(
                    &sender, pkt_hdr, src, cbytes, tt::tt_fabric::NocUnicastCommandHeader{remote_dst}, 1u);
            } else {
                tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_write(
                    &sender, pkt_hdr, src, cbytes, tt::tt_fabric::NocUnicastCommandHeader{remote_dst}, 1u, static_cast<uint8_t>(tx_range));
            }
            noc_async_writes_flushed();
            cb_pop_front(0, 1);
        }
        if (tx_range == 1u) {
            tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
                &sender, sem_hdr, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem, 1u}, 1u);
        } else {
            tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc(
                &sender, sem_hdr, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem, 1u}, 1u, static_cast<uint8_t>(tx_range));
        }

        sender.close_start();
        if (is_fwd == 1u) {
            volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
            noc_semaphore_wait_min(gsem_ptr, 3u);
            noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-3));
            noc_async_atomic_barrier();
        }
        sender.close_finish();
    } else if (is_fwd == 1u) {
        volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
        noc_semaphore_wait_min(gsem_ptr, 3u);
        noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-3));
        noc_async_atomic_barrier();
    }
#endif
}
