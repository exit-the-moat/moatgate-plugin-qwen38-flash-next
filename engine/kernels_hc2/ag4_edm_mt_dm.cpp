// SPDX-License-Identifier: Apache-2.0
// ag4_edm_mt_dm.cpp: Q4_HC2MT_FUSE_AG4=1 fused 4-core per-tile streaming EDM AllGather on (9,0)..(9,3) inside hc2mt_h2560.
//
// Opens EDM fabric connections ONCE, then streams mt = 0..MT-1 (80 tiles/rank = 32 rows x 2560 per tile):
//   - Transfers tile mt across 4-card ring into o_t[r, mt, 0..79] using 2 links x 4KB packets (K_PKT=2, CHUNK_B=2048).
//   - Uses a dedicated global semaphore gsem[slot][mt] per tile mt (eliminates cross-tile fast-neighbor races).
//   - Uses dedicated per-EDM local barrier semaphores (sem 4,5,6 on EDM0) so fast TX-only cores cannot overtake RX cores.
//   - After each tile mt finishes AllGather + local copy on all 4 EDM cores, EDM0 hardware-multicasts W_SEM_AG = mt + 1
//     to all 80 HC2MT workers so tile mt HC compute overlaps tile mt+1 Ethernet AllGather!
//   - Opt-in -DHC2MT_FAST=1: hides sender.open_start() behind header init, uses 4-slot CB0 read-ahead + 8-tile
//     double-buffered CB2 pipelined local copy (eliminates 4 serial write barriers per mt!).
//
// Compile-time args:
//   0: ROLE (0 = NCRISC reader + local copy, 1 = BRISC direct-EDM fabric sender + per-tile worker notify)
//   1: MT (1..8)
//   2: K_PKT (2 -> 4096 B packets)
//   3: NT_RANK (MT * 80)
//   4: W_SEM_AG (3)
//   5+: TensorAccessorArgs(in), TensorAccessorArgs(ag_out)
//
// Common runtime args:
//   [in_addr, out_addr, my_rank, wa_x0, wa_y0, wa_x1, wa_y1, wb_x0, wb_y0, wb_x1, wb_y1, edm0_x, edm0_y, gsem_0..gsem_{MT-1}]
// Per-core runtime args:
//   [cid, tx_t0, tx_nt, loc_t0, loc_nt, tx_range, (ROLE==1 only: expected_sem, sem_noc0_x, sem_noc0_y, <fabric_conn_args if tx_range>0>)]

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
    const uint32_t edm0_x   = get_common_arg_val<uint32_t>(11);
    const uint32_t edm0_y   = get_common_arg_val<uint32_t>(12);
#ifdef HC2MT_V3_EDM_DB
    const uint32_t edm1_x   = get_common_arg_val<uint32_t>(13);
    const uint32_t edm1_y   = get_common_arg_val<uint32_t>(14);
    constexpr uint32_t GSEM_CR_BASE = 15u;
    constexpr uint32_t W_SEM_AG_R   = 4u;
#else
    constexpr uint32_t GSEM_CR_BASE = 13u;
#endif

    const uint32_t cid      = get_arg_val<uint32_t>(0);
    const uint32_t tx_t0    = get_arg_val<uint32_t>(1);
    const uint32_t tx_nt    = get_arg_val<uint32_t>(2);
    const uint32_t loc_t0   = get_arg_val<uint32_t>(3);
    const uint32_t loc_nt   = get_arg_val<uint32_t>(4);
    const uint32_t tx_range = get_arg_val<uint32_t>(5);

#ifdef HC2MT_V3_AG4_BF8
    constexpr uint32_t TILE_BYTES = 1088u;
#else
    constexpr uint32_t TILE_BYTES = 2048u;
#endif
    const auto outT = TensorAccessor(out_args, out_addr, TILE_BYTES);

#if defined(COMPILE_FOR_NCRISC)
    const auto inT = TensorAccessor(in_args, in_addr, 2048);
#ifdef HC2MT_V3_AG4_BF8
    // Feed bf16 tiles into CB0 for idle EDM TRISC bf16->bf8 packing into CB3 (zero local re-read!).
    if (tx_range == 0u) {
        return;
    }
#ifdef HC2MT_V3_EDM_DB
    // Double-buffered 16-tile CB0: first two 4-tile batches (0..3, 4..7 -> wr_ptr aligned to 8!),
    // then four 8-tile batches (8..15, 0..7, 8..15, 0..7 -> ZERO mid-batch ring wrap-around!).
    for (uint32_t mt = 0u; mt < MT; mt++) {
        const uint32_t mt_base = mt * 80u;
        uint32_t off = 0u;
        for (uint32_t warm = 0u; warm < 2u && off < tx_nt; warm++) {
            cb_reserve_back(0, 4);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t k = 0u; k < 4u; k++) {
                noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * 2048u, 2048u);
            }
            noc_async_read_barrier();
            cb_push_back(0, 4);
            off += 4u;
        }
        while (off + 8u <= tx_nt) {
            cb_reserve_back(0, 8);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t k = 0u; k < 8u; k++) {
                noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * 2048u, 2048u);
            }
            noc_async_read_barrier();
            cb_push_back(0, 8);
            off += 8u;
        }
        if (off < tx_nt) {
            cb_reserve_back(0, 4);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t k = 0u; k < 4u; k++) {
                noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * 2048u, 2048u);
            }
            noc_async_read_barrier();
            cb_push_back(0, 4);
        }
    }
#else
    for (uint32_t mt = 0u; mt < MT; mt++) {
        const uint32_t mt_base = mt * 80u;
        for (uint32_t off = 0u; off < tx_nt; off += 4u) {
            cb_reserve_back(0, 4);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t k = 0u; k < 4u; k++) {
                noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * 2048u, 2048u);
            }
            noc_async_read_barrier();
            cb_push_back(0, 4);
        }
    }
#endif
    return;
#endif
    for (uint32_t mt = 0; mt < MT; mt++) {
        const uint32_t mt_base = mt * 80u;
        if (tx_range > 0u) {
#ifdef HC2MT_V3
            // V3: push first LOOK=4 packets (slots 0..3) BEFORE cb_reserve_back(2, 8) so BRISC can send
            // mt+1's first 4 packets while waiting on gsem_mt (zero deadlock, zero Ethernet bubble!),
            // then interleave local copy (20 tiles) inside the remaining TX batches!
            const uint32_t look_lim = (tx_nt >= 4u * K_PKT) ? (4u * K_PKT) : tx_nt;
            uint32_t off = 0u;
            for (uint32_t warm = 0u; warm < 2u && off < look_lim; warm++) {
                cb_reserve_back(0, 1);
                const uint32_t dst = get_write_ptr(0);
                for (uint32_t k = 0; k < K_PKT; k++) {
                    noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * 2048u, 2048u);
                }
                noc_async_read_barrier();
                cb_push_back(0, 1);
                off += K_PKT;
            }
            while (off + 2u * K_PKT <= look_lim) {
                cb_reserve_back(0, 2);
                const uint32_t dst = get_write_ptr(0);
                for (uint32_t p = 0; p < 2u; p++) {
                    for (uint32_t k = 0; k < K_PKT; k++) {
                        noc_async_read(
                            inT.get_noc_addr(mt_base + tx_t0 + off + p * K_PKT + k),
                            dst + (p * K_PKT + k) * 2048u,
                            2048u);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(0, 2);
                off += 2u * K_PKT;
            }
            while (off < look_lim) {
                cb_reserve_back(0, 1);
                const uint32_t dst = get_write_ptr(0);
                for (uint32_t k = 0; k < K_PKT; k++) {
                    noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * 2048u, 2048u);
                }
                noc_async_read_barrier();
                cb_push_back(0, 1);
                off += K_PKT;
            }

            cb_reserve_back(2, 8);
            const uint32_t lbuf = get_write_ptr(2);
            const uint32_t out_base = my_rank * NT_RANK + mt_base + loc_t0;
            uint32_t loc_off = 0u;
            uint32_t b_idx = 0u;
            auto do_loc_step = [&]() {
                const uint32_t n = (loc_nt - loc_off >= 4u) ? 4u : (loc_nt - loc_off);
                const uint32_t hbuf = lbuf + (b_idx & 1u) * (4u * 2048u);
                if (b_idx >= 2u) {
                    noc_async_writes_flushed();
                }
                for (uint32_t k = 0; k < n; k++) {
                    noc_async_read(inT.get_noc_addr(mt_base + loc_t0 + loc_off + k), hbuf + k * 2048u, 2048u);
                }
                noc_async_read_barrier();
                for (uint32_t k = 0; k < n; k++) {
                    noc_async_write(hbuf + k * 2048u, outT.get_noc_addr(out_base + loc_off + k), 2048u);
                }
                loc_off += n;
                b_idx++;
            };

            while (off + 2u * K_PKT <= tx_nt) {
                cb_reserve_back(0, 2);
                const uint32_t dst = get_write_ptr(0);
                for (uint32_t p = 0; p < 2u; p++) {
                    for (uint32_t k = 0; k < K_PKT; k++) {
                        noc_async_read(
                            inT.get_noc_addr(mt_base + tx_t0 + off + p * K_PKT + k),
                            dst + (p * K_PKT + k) * 2048u,
                            2048u);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(0, 2);
                off += 2u * K_PKT;
                if (loc_off < loc_nt) {
                    do_loc_step();
                }
            }
            while (off < tx_nt) {
                cb_reserve_back(0, 1);
                const uint32_t dst = get_write_ptr(0);
                for (uint32_t k = 0; k < K_PKT; k++) {
                    noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * 2048u, 2048u);
                }
                noc_async_read_barrier();
                cb_push_back(0, 1);
                off += K_PKT;
            }
            while (loc_off < loc_nt) {
                do_loc_step();
            }
            noc_async_write_barrier();
            cb_push_back(2, 8);
            continue;
#elif defined(HC2MT_V2)
            // Low-latency first 2 packets (slots 0, 1 -> wr_ptr becomes 2, EVEN!),
            // then 2-packet (4-tile = 8KB) batched reads on even slots (2..3, 0..1) so CB0 NEVER wraps mid-batch!
            uint32_t off = 0u;
            for (uint32_t warm = 0u; warm < 2u && off < tx_nt; warm++) {
                cb_reserve_back(0, 1);
                const uint32_t dst = get_write_ptr(0);
                for (uint32_t k = 0; k < K_PKT; k++) {
                    noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * 2048u, 2048u);
                }
                noc_async_read_barrier();
                cb_push_back(0, 1);
                off += K_PKT;
            }
            while (off + 2u * K_PKT <= tx_nt) {
                cb_reserve_back(0, 2);
                const uint32_t dst = get_write_ptr(0);
                for (uint32_t p = 0; p < 2u; p++) {
                    for (uint32_t k = 0; k < K_PKT; k++) {
                        noc_async_read(
                            inT.get_noc_addr(mt_base + tx_t0 + off + p * K_PKT + k),
                            dst + (p * K_PKT + k) * 2048u,
                            2048u);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(0, 2);
                off += 2u * K_PKT;
            }
            while (off < tx_nt) {
                cb_reserve_back(0, 1);
                const uint32_t dst = get_write_ptr(0);
                for (uint32_t k = 0; k < K_PKT; k++) {
                    noc_async_read(inT.get_noc_addr(mt_base + tx_t0 + off + k), dst + k * 2048u, 2048u);
                }
                noc_async_read_barrier();
                cb_push_back(0, 1);
                off += K_PKT;
            }
#else
            for (uint32_t off = 0; off < tx_nt; off += K_PKT) {
                cb_reserve_back(0, 1);
                const uint32_t dst = get_write_ptr(0);
                for (uint32_t k = 0; k < K_PKT; k++) {
                    const uint64_t src = inT.get_noc_addr(mt_base + tx_t0 + off + k);
                    noc_async_read(src, dst + k * 2048u, 2048u);
                }
                noc_async_read_barrier();
                cb_push_back(0, 1);
            }
#endif
        }
#ifdef HC2MT_FAST
        // Double-buffered 8-tile CB2 local copy: overlaps read(batch b) with write(batch b-1), 1 write barrier/mt!
        cb_reserve_back(2, 8);
        const uint32_t lbuf = get_write_ptr(2);
        const uint32_t out_base = my_rank * NT_RANK + mt_base + loc_t0;
        uint32_t b_idx = 0;
        for (uint32_t off = 0; off < loc_nt; off += 4u, b_idx++) {
            const uint32_t n = (loc_nt - off >= 4u) ? 4u : (loc_nt - off);
            const uint32_t hbuf = lbuf + (b_idx & 1u) * (4u * 2048u);
            if (b_idx >= 2u) {
                noc_async_writes_flushed();
            }
            for (uint32_t k = 0; k < n; k++) {
                noc_async_read(inT.get_noc_addr(mt_base + loc_t0 + off + k), hbuf + k * 2048u, 2048u);
            }
            noc_async_read_barrier();
            for (uint32_t k = 0; k < n; k++) {
                noc_async_write(hbuf + k * 2048u, outT.get_noc_addr(out_base + off + k), 2048u);
            }
        }
        noc_async_write_barrier();
        cb_push_back(2, 8);
#else
        cb_reserve_back(2, 4);
        const uint32_t lbuf = get_write_ptr(2);
        const uint32_t out_base = my_rank * NT_RANK + mt_base + loc_t0;
        for (uint32_t off = 0; off < loc_nt; off += 4u) {
            const uint32_t n = (loc_nt - off >= 4u) ? 4u : (loc_nt - off);
            for (uint32_t k = 0; k < n; k++) {
                noc_async_read(inT.get_noc_addr(mt_base + loc_t0 + off + k), lbuf + k * 2048u, 2048u);
            }
            noc_async_read_barrier();
            for (uint32_t k = 0; k < n; k++) {
                noc_async_write(lbuf + k * 2048u, outT.get_noc_addr(out_base + off + k), 2048u);
            }
            noc_async_write_barrier();
        }
        cb_push_back(2, 4);
#endif
    }
#else
    {
        const uint32_t expected_sem = get_arg_val<uint32_t>(6);
        const uint32_t sem_noc0_x   = get_arg_val<uint32_t>(7);
        const uint32_t sem_noc0_y   = get_arg_val<uint32_t>(8);

        const uint32_t wa_n = (wa_x1 - wa_x0 + 1u) * (wa_y1 - wa_y0 + 1u);
        const uint32_t wb_n = (wb_x1 - wb_x0 + 1u) * (wb_y1 - wb_y0 + 1u);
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
#ifdef HC2MT_V3_AG4_BF8
        constexpr uint32_t CB_TX = 3u;
        constexpr uint32_t POP_N = 4u;
        const bool do_loc = (my_rank < 3u) ? (cid < 2u) : (cid >= 2u);
#else
        constexpr uint32_t CB_TX = 0u;
        constexpr uint32_t POP_N = 1u;
#endif
#ifdef HC2MT_FAST
        constexpr uint32_t LOC_CB_N = 8u;
#else
        constexpr uint32_t LOC_CB_N = 4u;
#endif

        auto init_hdrs = [&](uint32_t& val_addr, volatile tt_l1_ptr uint32_t*& val_ptr,
                             volatile PACKET_HEADER_TYPE* pkt_hdrs[2], volatile PACKET_HEADER_TYPE*& sem_hdr) {
            cb_reserve_back(1, 4);
            const uint32_t hdr_base = get_write_ptr(1);
            volatile tt_l1_ptr uint32_t* hclear = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_base);
            for (uint32_t w = 0; w < 128u; w++) hclear[w] = 0u;
            pkt_hdrs[0] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base);
            pkt_hdrs[1] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 128u);
            sem_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 256u);
            val_addr = hdr_base + 384u;
            val_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_addr);
            cb_push_back(1, 4);
        };

        uint32_t val_addr = 0;
        volatile tt_l1_ptr uint32_t* val_ptr = nullptr;
        volatile PACKET_HEADER_TYPE* pkt_hdrs[2] = {nullptr, nullptr};
        volatile PACKET_HEADER_TYPE* sem_hdr = nullptr;

        auto signal_workers = [&](uint32_t mt) {
#ifdef HC2MT_V3_AG4_BF8
#ifndef HC2MT_V3_NOLOC
            if (do_loc) {
                noc_async_write_barrier();
            }
#endif
#else
            // Wait for local slice copy of tile mt to finish
            cb_wait_front(2, LOC_CB_N);
            cb_pop_front(2, LOC_CB_N);
#endif

#ifdef HC2MT_V3_EDM_DB
            // Split half-tile notify: cid 0+2 wake left half (cols 0..39 -> W_SEM_AG=3),
            // cid 1+3 wake right half (cols 40..79 -> W_SEM_AG_R=4) independently in parallel!
            const uint32_t target = mt + 1u;
            if (cid == 2u) {
                noc_semaphore_inc(get_noc_addr(edm0_x, edm0_y, get_semaphore(5)), 1u);
            } else if (cid == 3u) {
                noc_semaphore_inc(get_noc_addr(edm1_x, edm1_y, get_semaphore(6)), 1u);
            } else if (cid == 0u) {
                volatile tt_l1_ptr uint32_t* s2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
                noc_semaphore_wait_min(s2, target);
                *val_ptr = target;
                asm volatile("fence" ::: "memory");
                noc_semaphore_set_multicast(val_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, sem_w_addr), wa_n);
                noc_semaphore_set_multicast(val_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, sem_w_addr), wb_n);
                noc_async_write_barrier();
            } else {
                volatile tt_l1_ptr uint32_t* s3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
                noc_semaphore_wait_min(s3, target);
                *val_ptr = target;
                asm volatile("fence" ::: "memory");
                const uint32_t sem_r_addr = get_semaphore(W_SEM_AG_R);
                noc_semaphore_set_multicast(val_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, sem_r_addr), wa_n);
                noc_semaphore_set_multicast(val_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, sem_r_addr), wb_n);
                noc_async_write_barrier();
            }
#else
            if (cid > 0u) {
                // Dedicated semaphore per EDM core: cid=1 -> sem 4, cid=2 -> sem 5, cid=3 -> sem 6
                noc_semaphore_inc(get_noc_addr(edm0_x, edm0_y, get_semaphore(3u + cid)), 1u);
#ifndef HC2MT_V2
                noc_async_atomic_barrier();
#endif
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
                noc_semaphore_set_multicast(val_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, sem_w_addr), wa_n);
                noc_semaphore_set_multicast(val_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, sem_w_addr), wb_n);
                noc_async_write_barrier();
            }
#endif
        };

        if (tx_range > 0u) {
            size_t fa_idx = 9;
            auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fa_idx);
#ifdef HC2MT_FAST
            // Overlap EDM open handshake with L1 packet-header zeroing!
            sender.open_start();
            init_hdrs(val_addr, val_ptr, pkt_hdrs, sem_hdr);
            sender.open_finish();
#else
            init_hdrs(val_addr, val_ptr, pkt_hdrs, sem_hdr);
            sender.open_start();
            sender.open_finish();
#endif

            uint32_t pkt_i = 0;
#ifdef HC2MT_V2
            const uint32_t cb0_base = get_read_ptr(CB_TX);
#endif
#ifdef HC2MT_V3
            const uint32_t look_lim = (tx_nt >= 4u * K_PKT) ? (4u * K_PKT) : tx_nt;
            auto send_tx_range = [&](uint32_t mt_idx, uint32_t off_start, uint32_t off_end) {
                const uint32_t mt_b = mt_idx * 80u;
                bool has_prev = false;
                for (uint32_t off = off_start; off < off_end; off += K_PKT, pkt_i++) {
                    volatile PACKET_HEADER_TYPE* pkt_hdr = pkt_hdrs[pkt_i & 1u];
                    uint64_t dst_noc[4] = {0, 0, 0, 0};
                    for (uint32_t k = 0; k < K_PKT; k++) {
                        dst_noc[k] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            outT, out_slice + mt_b + tx_t0 + off + k, 0);
                    }
                    if (!has_prev) {
                        cb_wait_front(CB_TX, POP_N);
                    } else {
                        cb_wait_front(CB_TX, 2u * POP_N);
                        noc_async_writes_flushed();
                        cb_pop_front(CB_TX, POP_N);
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
#if defined(HC2MT_V3_AG4_BF8) && !defined(HC2MT_V3_NOLOC)
                    if (do_loc) {
                        // Write identical bfloat8_b tiles into local o_t (0 extra DRAM reads, rdiff == 0.0 across all 4 ranks!)
                        for (uint32_t k = 0u; k < K_PKT; k++) {
                            noc_async_write(src + k * TILE_BYTES, outT.get_noc_addr(out_slice + mt_b + tx_t0 + off + k), TILE_BYTES);
                        }
                    }
#endif
                    has_prev = true;
                }
                if (has_prev) {
                    noc_async_writes_flushed();
                    cb_pop_front(CB_TX, POP_N);
                }
            };
            for (uint32_t mt = 0; mt < MT; mt++) {
                const uint32_t gsem_mt = get_common_arg_val<uint32_t>(GSEM_CR_BASE + mt);
                const uint32_t off0 = (mt == 0u) ? 0u : look_lim;
                send_tx_range(mt, off0, tx_nt);

                const uint64_t remote_sem_noc =
                    safe_get_noc_addr(sem_noc0_x, sem_noc0_y, gsem_mt, tt::tt_fabric::edm_to_local_chip_noc);
                if (tx_range == 1u) {
                    tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
                        &sender,
                        sem_hdr,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u},
                        1u);
                } else {
                    tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc(
                        &sender,
                        sem_hdr,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u},
                        1u,
                        static_cast<uint8_t>(tx_range));
                }
                noc_async_writes_flushed();

                if (mt + 1u < MT) {
                    // Overlap 3-hop gsem_mt RTT with first 4 packets of mt+1 (zero Ethernet stop-and-wait bubble!)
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
#else
            for (uint32_t mt = 0; mt < MT; mt++) {
                const uint32_t mt_base = mt * 80u;
                const uint32_t gsem_mt = get_common_arg_val<uint32_t>(GSEM_CR_BASE + mt);

#ifdef HC2MT_V2
                // 1-packet in-flight overlap: compute dst_noc[j] while packet j-1 flushes to EDM!
                bool has_prev = false;
                for (uint32_t off = 0; off < tx_nt; off += K_PKT, pkt_i++) {
                    volatile PACKET_HEADER_TYPE* pkt_hdr = pkt_hdrs[pkt_i & 1u];
                    uint64_t dst_noc[4] = {0, 0, 0, 0};
                    for (uint32_t k = 0; k < K_PKT; k++) {
                        dst_noc[k] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            outT, out_slice + mt_base + tx_t0 + off + k, 0);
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
#else
                for (uint32_t off = 0; off < tx_nt; off += K_PKT, pkt_i++) {
                    volatile PACKET_HEADER_TYPE* pkt_hdr = pkt_hdrs[pkt_i & 1u];
                    uint64_t dst_noc[4] = {0, 0, 0, 0};
                    for (uint32_t k = 0; k < K_PKT; k++) {
                        dst_noc[k] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            outT, out_slice + mt_base + tx_t0 + off + k, 0);
                    }
                    cb_wait_front(0, 1);
                    const uint32_t src = get_read_ptr(0);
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
                    noc_async_writes_flushed();
                    cb_pop_front(0, 1);
                }
#endif

                const uint64_t remote_sem_noc =
                    safe_get_noc_addr(sem_noc0_x, sem_noc0_y, gsem_mt, tt::tt_fabric::edm_to_local_chip_noc);
                if (tx_range == 1u) {
                    tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
                        &sender,
                        sem_hdr,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u},
                        1u);
                } else {
                    tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc(
                        &sender,
                        sem_hdr,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u},
                        1u,
                        static_cast<uint8_t>(tx_range));
                }
                noc_async_writes_flushed();

                if (mt + 1u == MT) {
                    sender.close_start();
                }

                if (expected_sem > 0u) {
                    volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_mt);
                    noc_semaphore_wait_min(gsem_ptr, expected_sem);
                    noc_semaphore_inc(get_noc_addr(gsem_mt), static_cast<uint32_t>(-static_cast<int32_t>(expected_sem)));
#ifndef HC2MT_V2
                    noc_async_atomic_barrier();
#endif
                }

                signal_workers(mt);
            }
#endif
#ifdef HC2MT_V2
            noc_async_atomic_barrier();
#endif
            sender.close_finish();
        } else {
            init_hdrs(val_addr, val_ptr, pkt_hdrs, sem_hdr);
            for (uint32_t mt = 0; mt < MT; mt++) {
                const uint32_t gsem_mt = get_common_arg_val<uint32_t>(GSEM_CR_BASE + mt);
                if (expected_sem > 0u) {
                    volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_mt);
                    noc_semaphore_wait_min(gsem_ptr, expected_sem);
                    noc_semaphore_inc(get_noc_addr(gsem_mt), static_cast<uint32_t>(-static_cast<int32_t>(expected_sem)));
#ifndef HC2MT_V2
                    noc_async_atomic_barrier();
#endif
                }
                signal_workers(mt);
            }
#ifdef HC2MT_V2
            noc_async_atomic_barrier();
#endif
        }
    }
#endif
}
