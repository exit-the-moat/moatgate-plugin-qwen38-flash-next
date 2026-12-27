// SPDX-License-Identifier: Apache-2.0
// bcast4_rm_dm.cpp: 2-core ((0,0),(1,0)) 2-link direct-EDM Card-0 -> Cards 1..3 Linear multicast
// broadcast (start=1, range=3) for DRAM interleaved ROW_MAJOR tensors (e.g. raw u8 PLE 320/640 KB).
// Zero local copy on Card 0! Trace-safe per-core global semaphore with atomic decrement back to 0.
//
// Compile-time args:
//   0: ROLE (0 = NCRISC DRAM reader on Card 0, 1 = BRISC direct-EDM mcast sender on Card 0 / gsem wait on Cards 1..3)
//   1: ROW_BYTES (bytes per RM row / page, e.g. 2560 for H=2560 u8)
//   2: MAX_PKT   (max payload bytes per fabric packet, e.g. 4096)
//   3+: TensorAccessorArgs(buf)
//
// Common runtime args: [src_addr, dst_addr, gsem_addr, is_sender]
// Per-core runtime args:
//   ROLE==0: [r_start, r_cnt]
//   ROLE==1: [r_start, r_cnt, sem_noc_x, sem_noc_y, <fabric_conn_args if is_sender==1 && r_cnt>0>]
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
    constexpr uint32_t ROW_BYTES = get_compile_time_arg_val(1);
    constexpr uint32_t MAX_PKT   = get_compile_time_arg_val(2);
    constexpr auto buf_args      = TensorAccessorArgs<3>();

    const uint32_t src_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t gsem_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t is_sender = get_common_arg_val<uint32_t>(3);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_cnt   = get_arg_val<uint32_t>(1);
    if (r_cnt == 0u) return;

#if defined(COMPILE_FOR_NCRISC)
    if (is_sender == 0u) return;
    const auto srcT = TensorAccessor(buf_args, src_addr, ROW_BYTES);
    for (uint32_t r = r_start; r < r_start + r_cnt; r++) {
        for (uint32_t off = 0u; off < ROW_BYTES; off += MAX_PKT) {
            const uint32_t cbytes = (ROW_BYTES - off > MAX_PKT) ? MAX_PKT : (ROW_BYTES - off);
            cb_reserve_back(0, 1);
            const uint32_t l1_dst = get_write_ptr(0);
            noc_async_read(srcT.get_noc_addr(r, off), l1_dst, cbytes);
            noc_async_read_barrier();
            cb_push_back(0, 1);
        }
    }
#else
    const uint32_t sem_noc_x = get_arg_val<uint32_t>(2);
    const uint32_t sem_noc_y = get_arg_val<uint32_t>(3);

    if (is_sender == 1u) {
        size_t fa_idx = 4;
        auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fa_idx);
        sender.open_start();

        cb_reserve_back(1, 3);
        const uint32_t hdr_base = get_write_ptr(1);
        volatile tt_l1_ptr uint32_t* hclear = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_base);
        for (uint32_t w = 0u; w < 96u; w++) hclear[w] = 0u;
        volatile PACKET_HEADER_TYPE* pkt_hdrs[2] = {
            reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base),
            reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 128u),
        };
        auto* sem_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 256u);
        cb_push_back(1, 3);

        const auto dstT = TensorAccessor(buf_args, dst_addr, ROW_BYTES);
        const uint64_t remote_sem_noc =
            safe_get_noc_addr(sem_noc_x, sem_noc_y, gsem_addr, tt::tt_fabric::edm_to_local_chip_noc);

        sender.open_finish();

        uint32_t pkt_i = 0u;
        for (uint32_t r = r_start; r < r_start + r_cnt; r++) {
            for (uint32_t off = 0u; off < ROW_BYTES; off += MAX_PKT, pkt_i++) {
                const uint32_t cbytes = (ROW_BYTES - off > MAX_PKT) ? MAX_PKT : (ROW_BYTES - off);
                volatile PACKET_HEADER_TYPE* pkt_hdr = pkt_hdrs[pkt_i & 1u];
                const uint64_t dst_noc = tt::tt_fabric::linear::addrgen_detail::get_noc_address(dstT, r, off);
                cb_wait_front(0, 1);
                const uint32_t src = get_read_ptr(0);
                tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_write(
                    &sender,
                    pkt_hdr,
                    src,
                    cbytes,
                    tt::tt_fabric::NocUnicastCommandHeader{dst_noc},
                    1u,
                    3u);
                noc_async_writes_flushed();
                cb_pop_front(0, 1);
            }
        }

        tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc(
            &sender,
            sem_hdr,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u, true},
            1u,
            3u);
        noc_async_writes_flushed();

        sender.close_start();
        sender.close_finish();

        cb_wait_front(1, 3);
        cb_pop_front(1, 3);
    } else {
        volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
        noc_semaphore_wait_min(gsem_ptr, 1u);
        noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-1));
        noc_async_atomic_barrier();
        invalidate_l1_cache();
    }
#endif
}
