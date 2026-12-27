// SPDX-License-Identifier: Apache-2.0
// df2_ag4_edm_dm.cpp: Co-scheduled 4-core (9,0)..(9,3) per-tile streaming EDM AllGather for df2_gconv_rmsn_batch!
// ZERO local copy (workers read my_rank directly from ag4_in!).
// Streams mt = 0..MT-1 (80 bf16 tiles/rank = 160 KB/tile) across 4-card ring into L1 o_t[r, mt, 0..79].
// Always uses flush=true on remote NocUnicastAtomicIncCommandHeader + noc_async_writes_flushed() before sender.close_start().
//
// Compile-time args:
//   0: ROLE (0 = NCRISC reader, 1 = BRISC direct-EDM fabric sender + per-tile 2-rect worker notify)
//   1: MT (1..16)
//   2: K_PKT (2 -> 4096 B packets)
//   3: NT_RANK (MT * 80)
//   4: W_SEM_AG (3)
//   5+: TensorAccessorArgs(ag4_in), TensorAccessorArgs(o_t)
//
// Common runtime args:
//   [in_addr, out_addr, my_rank, wa_x0, wa_y0, wa_x1, wa_y1, wb_x0, wb_y0, wb_x1, wb_y1, nA, nB, edm0_x, edm0_y, gsem_0..gsem_{MT-1}]
// Per-core runtime args:
//   ROLE 0: [cid, tx_t0, tx_nt, tx_range]
//   ROLE 1: [cid, tx_t0, tx_nt, tx_range, expected_sem, sem_noc0_x, sem_noc0_y, <fabric_conn_args if tx_range>0>]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#if defined(COMPILE_FOR_BRISC)
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif

void kernel_main() {
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0);
    constexpr uint32_t MT       = get_compile_time_arg_val(1);
    constexpr uint32_t K_PKT    = get_compile_time_arg_val(2);
    constexpr uint32_t NT_RANK  = get_compile_time_arg_val(3);
    constexpr uint32_t W_SEM_AG = get_compile_time_arg_val(4);
    constexpr auto in_args      = TensorAccessorArgs<5>();
    constexpr auto out_args     = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t in_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t my_rank  = get_common_arg_val<uint32_t>(2);
    const uint32_t wa_x0    = get_common_arg_val<uint32_t>(3);
    const uint32_t wa_y0    = get_common_arg_val<uint32_t>(4);
    const uint32_t wa_x1    = get_common_arg_val<uint32_t>(5);
    const uint32_t wa_y1    = get_common_arg_val<uint32_t>(6);
    const uint32_t wb_x0    = get_common_arg_val<uint32_t>(7);
    const uint32_t wb_y0    = get_common_arg_val<uint32_t>(8);
    const uint32_t wb_x1    = get_common_arg_val<uint32_t>(9);
    const uint32_t wb_y1    = get_common_arg_val<uint32_t>(10);
    const uint32_t nA       = get_common_arg_val<uint32_t>(11);
    const uint32_t nB       = get_common_arg_val<uint32_t>(12);
    const uint32_t edm0_x   = get_common_arg_val<uint32_t>(13);
    const uint32_t edm0_y   = get_common_arg_val<uint32_t>(14);

    const uint32_t cid      = get_arg_val<uint32_t>(0);
    const uint32_t tx_t0    = get_arg_val<uint32_t>(1);
    const uint32_t tx_nt    = get_arg_val<uint32_t>(2);
    const uint32_t tx_range = get_arg_val<uint32_t>(3);

    constexpr uint32_t TILE_BYTES = 2048u;

#if defined(COMPILE_FOR_NCRISC)
    if (tx_range == 0u) {
        return;
    }
    const auto inT = TensorAccessor(in_args, in_addr, TILE_BYTES);
    for (uint32_t mt = 0u; mt < MT; ++mt) {
        const uint32_t mt_base = mt * 80u;
        uint32_t off = 0u;
        // Push first 2 packets individually for immediate fabric start, then batch 2 packets (4 tiles) per barrier
        for (uint32_t warm = 0u; warm < 2u && off < tx_nt; ++warm) {
            cb_reserve_back(0, 1);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t k = 0u; k < K_PKT; ++k) {
                noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * TILE_BYTES, TILE_BYTES);
            }
            noc_async_read_barrier();
            cb_push_back(0, 1);
            off += K_PKT;
        }
        while (off + 2u * K_PKT <= tx_nt) {
            cb_reserve_back(0, 2);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t p = 0u; p < 2u; ++p) {
                for (uint32_t k = 0u; k < K_PKT; ++k) {
                    noc_async_read(
                        inT.get_noc_addr(mt_base + tx_t0 + off + p * K_PKT + k),
                        dst + (p * K_PKT + k) * TILE_BYTES,
                        TILE_BYTES);
                }
            }
            noc_async_read_barrier();
            cb_push_back(0, 2);
            off += 2u * K_PKT;
        }
        while (off < tx_nt) {
            cb_reserve_back(0, 1);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t k = 0u; k < K_PKT; ++k) {
                noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * TILE_BYTES, TILE_BYTES);
            }
            noc_async_read_barrier();
            cb_push_back(0, 1);
            off += K_PKT;
        }
    }
#elif defined(COMPILE_FOR_BRISC)
    const auto outT = TensorAccessor(out_args, out_addr, TILE_BYTES);
    const uint32_t expected_sem = get_arg_val<uint32_t>(4);
    const uint32_t sem_noc0_x   = get_arg_val<uint32_t>(5);
    const uint32_t sem_noc0_y   = get_arg_val<uint32_t>(6);

    const uint32_t ax0 = (noc_index == 0) ? wa_x0 : wa_x1;
    const uint32_t ay0 = (noc_index == 0) ? wa_y0 : wa_y1;
    const uint32_t ax1 = (noc_index == 0) ? wa_x1 : wa_x0;
    const uint32_t ay1 = (noc_index == 0) ? wa_y1 : wa_y0;
    const uint32_t bx0 = (noc_index == 0) ? wb_x0 : wb_x1;
    const uint32_t by0 = (noc_index == 0) ? wb_y0 : wb_y1;
    const uint32_t bx1 = (noc_index == 0) ? wb_x1 : wb_x0;
    const uint32_t by1 = (noc_index == 0) ? wb_y1 : wb_y0;
    const uint32_t sem_w_addr = get_semaphore(W_SEM_AG);

    constexpr uint32_t PKT_BYTES = K_PKT * TILE_BYTES;
    constexpr uint8_t NUM_CHUNKS = static_cast<uint8_t>(K_PKT);
    uint16_t chunk_szs[3] = {
        static_cast<uint16_t>(TILE_BYTES),
        static_cast<uint16_t>(TILE_BYTES),
        static_cast<uint16_t>(TILE_BYTES),
    };
    const uint32_t out_slice = my_rank * NT_RANK;

    uint32_t val_addr = 0;
    volatile tt_l1_ptr uint32_t* val_ptr = nullptr;
    volatile PACKET_HEADER_TYPE* pkt_hdrs[2] = {nullptr, nullptr};
    volatile PACKET_HEADER_TYPE* sem_hdr = nullptr;

    auto init_hdrs = [&]() {
        cb_reserve_back(1, 4);
        const uint32_t hdr_base = get_write_ptr(1);
        volatile tt_l1_ptr uint32_t* hclear = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_base);
        for (uint32_t w = 0; w < 128u; ++w) hclear[w] = 0u;
        pkt_hdrs[0] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base);
        pkt_hdrs[1] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 128u);
        sem_hdr     = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 256u);
        val_addr    = hdr_base + 384u;
        val_ptr     = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_addr);
        cb_push_back(1, 4);
    };

    auto signal_workers = [&](uint32_t mt) {
        if (cid > 0u) {
            noc_semaphore_inc(get_noc_addr(edm0_x, edm0_y, get_semaphore(3u + cid)), 1u);
        } else {
            const uint32_t target = mt + 1u;
            volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
            volatile tt_l1_ptr uint32_t* s2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
            volatile tt_l1_ptr uint32_t* s3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
            noc_semaphore_wait_min(s1, target);
            noc_semaphore_wait_min(s2, target);
            noc_semaphore_wait_min(s3, target);

            *val_ptr = target;
            asm volatile("fence" ::: "memory");
            noc_semaphore_set_multicast(val_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, sem_w_addr), nA);
            if (nB > 0u) {
                noc_semaphore_set_multicast(val_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, sem_w_addr), nB);
            }
            noc_async_write_barrier();
        }
    };

    if (tx_range > 0u) {
        size_t fa_idx = 7;
        auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fa_idx);
        sender.open_start();
        init_hdrs();
        sender.open_finish();

        uint32_t pkt_i = 0u;
        const uint32_t cb0_base = get_read_ptr(0);
        const uint32_t look_lim = (tx_nt >= 4u * K_PKT) ? (4u * K_PKT) : tx_nt;

        auto send_tx_range = [&](uint32_t mt_idx, uint32_t off_start, uint32_t off_end) {
            const uint32_t mt_b = mt_idx * 80u;
            bool has_prev = false;
            for (uint32_t off = off_start; off < off_end; off += K_PKT, ++pkt_i) {
                volatile PACKET_HEADER_TYPE* pkt_hdr = pkt_hdrs[pkt_i & 1u];
                uint64_t dst_noc[4] = {0, 0, 0, 0};
                for (uint32_t k = 0u; k < K_PKT; ++k) {
                    dst_noc[k] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                        outT, out_slice + mt_b + tx_t0 + off + k, 0);
                }
                if (!has_prev) {
                    cb_wait_front(0, 1);
                } else {
                    cb_wait_front(0, 2);
                    noc_async_writes_flushed();
                    cb_pop_front(0, 1);
                }
                const uint32_t src = cb0_base + (pkt_i & 3u) * PKT_BYTES;
                if (tx_range == 1u) {
                    tt::tt_fabric::linear::experimental::fabric_unicast_noc_scatter_write(
                        &sender,
                        pkt_hdr,
                        src,
                        PKT_BYTES,
                        tt::tt_fabric::NocUnicastScatterCommandHeader(dst_noc, chunk_szs, NUM_CHUNKS),
                        1u);
                } else {
                    tt::tt_fabric::linear::experimental::fabric_multicast_noc_scatter_write(
                        &sender,
                        pkt_hdr,
                        src,
                        PKT_BYTES,
                        tt::tt_fabric::NocUnicastScatterCommandHeader(dst_noc, chunk_szs, NUM_CHUNKS),
                        1u,
                        static_cast<uint8_t>(tx_range));
                }
                has_prev = true;
            }
            if (has_prev) {
                noc_async_writes_flushed();
                cb_pop_front(0, 1);
            }
        };

        for (uint32_t mt = 0u; mt < MT; ++mt) {
            const uint32_t gsem_mt = get_common_arg_val<uint32_t>(15u + mt);
            const uint32_t off0 = (mt == 0u) ? 0u : look_lim;
            send_tx_range(mt, off0, tx_nt);

            const uint64_t remote_sem_noc =
                safe_get_noc_addr(sem_noc0_x, sem_noc0_y, gsem_mt, tt::tt_fabric::edm_to_local_chip_noc);
            if (tx_range == 1u) {
                tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
                    &sender,
                    sem_hdr,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u, true},
                    1u);
            } else {
                tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc(
                    &sender,
                    sem_hdr,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u, true},
                    1u,
                    static_cast<uint8_t>(tx_range));
            }
            noc_async_writes_flushed();

            if (mt + 1u < MT) {
                send_tx_range(mt + 1u, 0u, look_lim);
            } else {
                sender.close_start();
            }

            if (expected_sem > 0u) {
                volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_mt);
                noc_semaphore_wait_min(gsem_ptr, expected_sem);
                noc_semaphore_inc(get_noc_addr(gsem_mt), static_cast<uint32_t>(-static_cast<int32_t>(expected_sem)));
            }

            signal_workers(mt);
        }
        sender.close_finish();
    } else {
        if (cid == 0u) {
            init_hdrs();
        }
        for (uint32_t mt = 0u; mt < MT; ++mt) {
            const uint32_t gsem_mt = get_common_arg_val<uint32_t>(15u + mt);
            if (expected_sem > 0u) {
                volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_mt);
                noc_semaphore_wait_min(gsem_ptr, expected_sem);
                noc_semaphore_inc(get_noc_addr(gsem_mt), static_cast<uint32_t>(-static_cast<int32_t>(expected_sem)));
            }
            signal_workers(mt);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#endif
}
