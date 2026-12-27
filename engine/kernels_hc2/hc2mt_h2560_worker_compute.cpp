// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hc2mt_h2560_worker_compute.cpp: Multi-Tile (MT = 1..8) H=2560 HC worker compute!
// Keeps w1a/w1b/w2a/w2b/nw/ones 100% L1-resident across all MT tiles (ZERO DRAM reloads after mt==0)!
// Opt-in -DHC2MT_FAST=1: sq->ss pushed BEFORE hm, early hmr hidden in reducer wait,
// SR_B-first pipelined mm2 (k=6..9 on cb_zl[0..3] then k=0..5 on cb_zl[5..10] + sigmoid)!
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#ifdef HC2MT_TAP_OUT
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#endif
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_n = 1, cb_ones = 2, cb_w1a = 3, cb_w1b = 4;
constexpr uint32_t cb_hm = 5, cb_sq = 6, cb_p1 = 7;
constexpr uint32_t cb_zl = 16, cb_rb = 17, cb_w2a = 18, cb_w2b = 19;
constexpr uint32_t cb_hmr = 20, cb_g = 21, cb_p2 = 22, cb_rp = 23, cb_mix = 24;
constexpr uint32_t cb_o = 26, cb_injs = 27, cb_hnew = 28, cb_hw = 29;
#ifdef HC2MT_V2
constexpr uint32_t cb_p1a = 32;
#endif
#ifdef HC2MT_V3
constexpr uint32_t cb_hm_odd = 33, cb_osum = 34;
#ifdef HC2MT_V3_AG4_BF8
constexpr uint32_t cb_oloc = 35;
#endif
#ifdef HC2MT_TAP_OUT
constexpr uint32_t cb_tap_rp = 36, cb_tap_out = 37, cb_tap_s0 = 38;
#endif
#endif

void kernel_main() {
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(0);
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(1);
    constexpr uint32_t MT       = get_compile_time_arg_val(2);
    const uint32_t m = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_a, cb_n, cb_hm);
    CircularBuffer ca(cb_a), cn(cb_n), c1(cb_ones), cw1a(cb_w1a), cw1b(cb_w1b);
    CircularBuffer chm(cb_hm), csq(cb_sq), cp1(cb_p1);
    CircularBuffer cz(cb_zl), cw2a(cb_w2a), cw2b(cb_w2b), cg(cb_g);
    CircularBuffer crb(cb_rb), chmr(cb_hmr), cp2(cb_p2);

    constexpr uint32_t cb_hcur = (FUSE_INJ >= 1) ? cb_hnew : cb_a;

#ifdef HC2MT_V3
    // V3: 1-tile-ahead cross-mt software pipelining (overlaps worker Phase1(p+1) + Phase2(p) with Reducer(p)!)
    // plus s==0 single-read o_sum fanout (4x less o_t DRAM reads + 4x fewer 4-rank adds!).
    auto run_phase1 = [&](uint32_t mt) {
        const uint32_t cb_hm_cur = (mt & 1u) ? cb_hm_odd : cb_hm;
        CircularBuffer chm_cur(cb_hm_cur);

        if constexpr (FUSE_INJ >= 1) {
            CircularBuffer co(cb_o), cinjs(cb_injs), chn(cb_hnew);
            ca.wait_front(4);
            if constexpr (FUSE_INJ >= 2) {
                if (m < 20u) {
#ifdef HC2MT_V3_NOLOC
                    constexpr uint32_t NO = 4u * (FUSE_INJ - 1u);
                    CircularBuffer col(cb_oloc), cosum(cb_osum);
                    co.wait_front(NO);
                    col.wait_front(4);
                    chm_cur.reserve_back(4);
                    cosum.reserve_back(4);
                    reconfig_data_format(cb_o, cb_o);
                    pack_reconfig_data_format(cb_hm_cur);
                    add_tiles_init(cb_o, cb_o, true);
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 4; k++) add_tiles(cb_o, cb_o, k, 4u + k, k);
                    reconfig_data_format_srca(cb_o);
                    reconfig_data_format_srcb(cb_oloc);
                    add_tiles_init(cb_o, cb_oloc, true);
                    for (uint32_t k = 0; k < 4; k++) add_tiles(cb_o, cb_oloc, 8u + k, k, k);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hm_cur);
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_osum);
                    tile_regs_release();
                    chm_cur.push_back(4);
                    cosum.push_back(4);
                    co.pop_front(NO);
                    col.pop_front(4);
#else
                    constexpr uint32_t NO = 4u * FUSE_INJ;
                    CircularBuffer cosum(cb_osum);
                    co.wait_front(NO);
                    chm_cur.reserve_back(4);
                    cosum.reserve_back(4);
                    reconfig_data_format(cb_o, cb_o);
                    pack_reconfig_data_format(cb_hm_cur);
                    add_tiles_init(cb_o, cb_o, FUSE_INJ > 2);
                    tile_regs_acquire();
                    for (uint32_t p = 0; p < FUSE_INJ; p += 2) {
                        for (uint32_t k = 0; k < 4; k++) add_tiles(cb_o, cb_o, p * 4u + k, (p + 1u) * 4u + k, k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hm_cur);
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_osum);
                    tile_regs_release();
                    chm_cur.push_back(4);
                    cosum.push_back(4);
                    co.pop_front(NO);
#endif

                    chm_cur.wait_front(4);
                    cinjs.wait_front(1);
                    csq.reserve_back(4);
#ifdef HC2MT_V3_AG4_BF8
                    reconfig_data_format(cb_injs, cb_hm_cur);
#endif
                    mul_tiles_init(cb_hm_cur, cb_injs);
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hm_cur, cb_injs, k, 0, k);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                    tile_regs_release();
                    csq.push_back(4);
                    chm_cur.pop_front(4);
                    cinjs.pop_front(1);
                } else {
#ifdef HC2MT_V3_AG4_BF8
                    constexpr uint32_t CB_OSRC = cb_oloc;
#else
                    constexpr uint32_t CB_OSRC = cb_o;
#endif
                    CircularBuffer cosrc(CB_OSRC);
                    cosrc.wait_front(4);
                    cinjs.wait_front(1);
                    csq.reserve_back(4);
                    reconfig_data_format(cb_injs, CB_OSRC);
                    pack_reconfig_data_format(cb_sq);
                    mul_tiles_init(CB_OSRC, cb_injs);
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 4; k++) mul_tiles(CB_OSRC, cb_injs, k, 0, k);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                    tile_regs_release();
                    csq.push_back(4);
                    cosrc.pop_front(4);
                    cinjs.pop_front(1);
                }
            } else {
                co.wait_front(4);
                cinjs.wait_front(1);
                csq.reserve_back(4);
                reconfig_data_format(cb_injs, cb_o);
                pack_reconfig_data_format(cb_sq);
                mul_tiles_init(cb_o, cb_injs);
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_o, cb_injs, k, 0, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                tile_regs_release();
                csq.push_back(4);
                co.pop_front(4);
                cinjs.pop_front(1);
            }

            csq.wait_front(4);
            chn.reserve_back(4);
            if constexpr (WRITE_H == 1) {
                CircularBuffer(cb_hw).reserve_back(4);
#ifdef HC2MT_TAP_OUT
                if (m < 20u) CircularBuffer(cb_tap_s0).reserve_back(4);
#endif
            }
            add_tiles_init(cb_a, cb_sq, false);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) add_tiles(cb_a, cb_sq, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hnew);
            if constexpr (WRITE_H == 1) {
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hw);
#ifdef HC2MT_TAP_OUT
                if (m < 20u) {
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_tap_s0);
                }
#endif
            }
            tile_regs_release();
            chn.push_back(4);
            if constexpr (WRITE_H == 1) {
                CircularBuffer(cb_hw).push_back(4);
#ifdef HC2MT_TAP_OUT
                if (m < 20u) CircularBuffer(cb_tap_s0).push_back(4);
#endif
            }
            ca.pop_front(4);
            csq.pop_front(4);
        }

        CircularBuffer ch(cb_hcur);
        ch.wait_front(4);
        if constexpr (FUSE_INJ == 0) {
            reconfig_data_format(cb_hcur, cb_hcur);
            pack_reconfig_data_format(cb_sq);
        }
        {
            csq.reserve_back(4);
            mul_tiles_init(cb_hcur, cb_hcur);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hcur, cb_hcur, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
            tile_regs_release();
            csq.push_back(4);
        }

        csq.wait_front(4);
        if (mt == 0u) c1.wait_front(1);
        {
            cp1.reserve_back(1);
            matmul_init(cb_sq, cb_ones, 0);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_sq, cb_ones, k, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p1);
            tile_regs_release();
            cp1.push_back(1);
        }
        csq.pop_front(4);

        if (mt == 0u) cn.wait_front(4);
        {
            chm_cur.reserve_back(4);
            mul_tiles_init(cb_hcur, cb_n);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hcur, cb_n, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hm_cur);
            tile_regs_release();
            chm_cur.push_back(4);
        }
        ch.pop_front(4);

        chm_cur.wait_front(4);
        {
            CircularBuffer cp1a(cb_p1a);
            if (mt == 0u) cw1a.wait_front(24);
            cp1a.reserve_back(4);
            reconfig_data_format(cb_w1a, cb_hm_cur);
            matmul_init(cb_hm_cur, cb_w1a, 0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm_cur, cb_w1a, k, j * 4u + k, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p1a);
            tile_regs_release();
            cp1a.push_back(4);

            if (mt == 0u) cw1b.wait_front(20);
            cp1.reserve_back(4);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm_cur, cb_w1b, k, j * 4u + k, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p1);
            tile_regs_release();
            cp1.push_back(4);

            cp1a.reserve_back(2);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm_cur, cb_w1a, k, (4u + j) * 4u + k, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 2; j++) pack_tile(j, cb_p1a);
            tile_regs_release();
            cp1a.push_back(2);

            cp1.reserve_back(1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm_cur, cb_w1b, k, 16u + k, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p1);
            tile_regs_release();
            cp1.push_back(1);
        }
    };

    auto run_phase2 = [&](uint32_t mt) {
        const uint32_t cb_hm_cur = (mt & 1u) ? cb_hm_odd : cb_hm;
        CircularBuffer chm_cur(cb_hm_cur);

        crb.wait_front(1);
        {
            chmr.reserve_back(4);
            reconfig_data_format(cb_rb, cb_hm_cur);
            pack_reconfig_data_format(cb_hmr);
            mul_tiles_init(cb_hm_cur, cb_rb);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) mul_tiles(cb_hm_cur, cb_rb, j, 0, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_hmr);
            tile_regs_release();
            chmr.push_back(4);
        }
        chm_cur.pop_front(4);
        crb.pop_front(1);

        cz.wait_front(5);
        if (mt == 0u) {
            cw2a.wait_front(20);
            cw2b.wait_front(20);
        }
        {
            cg.reserve_back(4);
            reconfig_data_format(cb_w2a, cb_zl);
            matmul_init(cb_zl, cb_w2a, 0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_zl, cb_w2a, k, j * 10u + 6u + k, j);
            }
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_zl, cb_w2b, k, j * 10u + 6u + k, 2u + j);
            }
            cz.wait_front(11);
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 6; k++) matmul_tiles(cb_zl, cb_w2a, 5u + k, j * 10u + k, j);
            }
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 6; k++) matmul_tiles(cb_zl, cb_w2b, 5u + k, j * 10u + k, 2u + j);
            }
#ifdef HC2MT_V3_APPROX
            sigmoid_tile_init<true>();
            for (uint32_t j = 0; j < 4; j++) sigmoid_tile<VectorMode::RC, true>(j);
#else
            sigmoid_tile_init();
            for (uint32_t j = 0; j < 4; j++) sigmoid_tile(j);
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_g);
            tile_regs_release();
            cg.push_back(4);
        }
        cz.pop_front(11);

        cg.wait_front(4);
        chmr.wait_front(4);
        {
            cp2.reserve_back(4);
            reconfig_data_format(cb_hmr, cb_g);
            mul_tiles_init(cb_g, cb_hmr);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) mul_tiles(cb_g, cb_hmr, j, j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p2);
            tile_regs_release();
            cp2.push_back(4);
        }
        cg.pop_front(4);
        chmr.pop_front(4);

        if (m < 20u) {
            CircularBuffer crp(cb_rp), cm(cb_mix);
            cp2.wait_front(4);
            crp.wait_front(12);
            {
                cm.reserve_back(4);
                add_tiles_init(cb_p2, cb_rp, true);
                pack_reconfig_data_format(cb_mix);
                tile_regs_acquire();
                for (uint32_t i = 0; i < 4; i++) add_tiles(cb_p2, cb_rp, i, i, i);
                for (uint32_t i = 0; i < 4; i++) add_tiles(cb_rp, cb_rp, 4u + i, 8u + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 4; i++) pack_tile(i, cb_mix);
                tile_regs_release();
                cm.push_back(4);
            }
            cp2.pop_front(4);
            crp.pop_front(12);
        }
    };

#ifdef HC2MT_TAP_OUT
    auto run_tap_mean = [&]() {
        if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
            if (m < 20u) {
                CircularBuffer cs0(cb_tap_s0), crpt(cb_tap_rp), ctout(cb_tap_out);
                cs0.wait_front(4);
                crpt.wait_front(12);
                ctout.reserve_back(4);
                reconfig_data_format(cb_tap_rp, cb_tap_s0);
                pack_reconfig_data_format(cb_tap_out);
                add_tiles_init(cb_tap_s0, cb_tap_rp, true);
                tile_regs_acquire();
                for (uint32_t i = 0; i < 4; i++) add_tiles(cb_tap_s0, cb_tap_rp, i, i, i);
                for (uint32_t i = 0; i < 4; i++) add_tiles(cb_tap_rp, cb_tap_rp, 4u + i, 8u + i, i);
                binop_with_scalar_tile_init();
                for (uint32_t i = 0; i < 4; i++) mul_unary_tile(i, 0x3E800000u);  // * 0.25f exact
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 4; i++) pack_tile(i, cb_tap_out);
                tile_regs_release();
                ctout.push_back(4);
                cs0.pop_front(4);
                crpt.pop_front(12);
            }
        }
    };
#endif

    run_phase1(0u);
#ifdef HC2MT_TAP_OUT
    run_tap_mean();
#endif
    for (uint32_t p = 0; p + 1u < MT; p++) {
        run_phase1(p + 1u);
        run_phase2(p);
#ifdef HC2MT_TAP_OUT
        run_tap_mean();
#endif
    }
    run_phase2(MT - 1u);
#else
    for (uint32_t mt = 0; mt < MT; mt++) {
        if constexpr (FUSE_INJ >= 1) {
            CircularBuffer co(cb_o), cinjs(cb_injs), chn(cb_hnew);
            ca.wait_front(4);
            if constexpr (FUSE_INJ >= 2) {
                constexpr uint32_t NO = 4u * FUSE_INJ;
                co.wait_front(NO);
                chm.reserve_back(4);
                reconfig_data_format(cb_o, cb_o);
                pack_reconfig_data_format(cb_hm);
                add_tiles_init(cb_o, cb_o, FUSE_INJ > 2);
                tile_regs_acquire();
                for (uint32_t p = 0; p < FUSE_INJ; p += 2) {
                    for (uint32_t k = 0; k < 4; k++) add_tiles(cb_o, cb_o, p * 4u + k, (p + 1u) * 4u + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hm);
                tile_regs_release();
                chm.push_back(4);
                co.pop_front(NO);

                chm.wait_front(4);
                cinjs.wait_front(1);
                csq.reserve_back(4);
#ifndef HC2MT_FAST
                reconfig_data_format(cb_injs, cb_hm);
                pack_reconfig_data_format(cb_sq);
#endif
                mul_tiles_init(cb_hm, cb_injs);
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hm, cb_injs, k, 0, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                tile_regs_release();
                csq.push_back(4);
                chm.pop_front(4);
                cinjs.pop_front(1);
            } else {
                co.wait_front(4);
                cinjs.wait_front(1);
                csq.reserve_back(4);
                reconfig_data_format(cb_injs, cb_o);
                pack_reconfig_data_format(cb_sq);
                mul_tiles_init(cb_o, cb_injs);
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_o, cb_injs, k, 0, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                tile_regs_release();
                csq.push_back(4);
                co.pop_front(4);
                cinjs.pop_front(1);
            }

            csq.wait_front(4);
            chn.reserve_back(4);
            if constexpr (WRITE_H == 1) {
                CircularBuffer(cb_hw).reserve_back(4);
            }
#ifndef HC2MT_FAST
            reconfig_data_format(cb_sq, cb_a);
            pack_reconfig_data_format(cb_hnew);
#endif
            add_tiles_init(cb_a, cb_sq, false);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) add_tiles(cb_a, cb_sq, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hnew);
            if constexpr (WRITE_H == 1) {
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hw);
            }
            tile_regs_release();
            chn.push_back(4);
            if constexpr (WRITE_H == 1) {
                CircularBuffer(cb_hw).push_back(4);
            }
            ca.pop_front(4);
            csq.pop_front(4);
        }

        CircularBuffer ch(cb_hcur);
        ch.wait_front(4);
#ifdef HC2MT_FAST
        // Compute sq -> ss FIRST so SR_A/SR_B start rsqrt immediately while TRISC computes hm!
        if constexpr (FUSE_INJ == 0) {
            reconfig_data_format(cb_hcur, cb_hcur);
            pack_reconfig_data_format(cb_sq);
        }
        {
            csq.reserve_back(4);
            mul_tiles_init(cb_hcur, cb_hcur);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hcur, cb_hcur, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
            tile_regs_release();
            csq.push_back(4);
        }

        csq.wait_front(4);
        if (mt == 0u) c1.wait_front(1);
        {
            cp1.reserve_back(1);
            matmul_init(cb_sq, cb_ones, 0);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_sq, cb_ones, k, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p1);
            tile_regs_release();
            cp1.push_back(1);
        }
        csq.pop_front(4);

        if (mt == 0u) cn.wait_front(4);
        {
            chm.reserve_back(4);
            mul_tiles_init(cb_hcur, cb_n);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hcur, cb_n, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hm);
            tile_regs_release();
            chm.push_back(4);
        }
        ch.pop_front(4);
#else
        if (mt == 0u) cn.wait_front(4);
        {
            chm.reserve_back(4);
            reconfig_data_format(cb_n, cb_hcur);
            pack_reconfig_data_format(cb_hm);
            mul_tiles_init(cb_hcur, cb_n);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hcur, cb_n, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hm);
            tile_regs_release();
            chm.push_back(4);

            csq.reserve_back(4);
            mul_tiles_init(cb_hcur, cb_hcur);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hcur, cb_hcur, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
            tile_regs_release();
            csq.push_back(4);
        }
        ch.pop_front(4);

        csq.wait_front(4);
        if (mt == 0u) c1.wait_front(1);
        {
            cp1.reserve_back(1);
            reconfig_data_format(cb_ones, cb_sq);
            matmul_init(cb_sq, cb_ones, 0);
            pack_reconfig_data_format(cb_p1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_sq, cb_ones, k, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p1);
            tile_regs_release();
            cp1.push_back(1);
        }
        csq.pop_front(4);
#endif

        chm.wait_front(4);
#ifdef HC2MT_V2
        // Interleaved dual-NoC mm1: start with already-resident cw1a (A0 -> cb_p1a on NOC_0),
        // then B0 -> cb_p1 on NOC_1, then A1 -> cb_p1a, then B1 -> cb_p1!
        {
            CircularBuffer cp1a(cb_p1a);
            if (mt == 0u) cw1a.wait_front(24);
            cp1a.reserve_back(4);
            reconfig_data_format(cb_w1a, cb_hm);
            matmul_init(cb_hm, cb_w1a, 0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1a, k, j * 4u + k, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p1a);
            tile_regs_release();
            cp1a.push_back(4);

            if (mt == 0u) cw1b.wait_front(20);
            cp1.reserve_back(4);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1b, k, j * 4u + k, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p1);
            tile_regs_release();
            cp1.push_back(4);

            cp1a.reserve_back(2);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1a, k, (4u + j) * 4u + k, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 2; j++) pack_tile(j, cb_p1a);
            tile_regs_release();
            cp1a.push_back(2);

            cp1.reserve_back(1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1b, k, 16u + k, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p1);
            tile_regs_release();
            cp1.push_back(1);
        }
#else
        if (mt == 0u) cw1b.wait_front(20);
        {
            cp1.reserve_back(4);
            reconfig_data_format(cb_w1b, cb_hm);
            matmul_init(cb_hm, cb_w1b, 0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1b, k, j * 4u + k, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p1);
            tile_regs_release();
            cp1.push_back(4);

            cp1.reserve_back(1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1b, k, 16u + k, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p1);
            tile_regs_release();
            cp1.push_back(1);
        }

        if (mt == 0u) cw1a.wait_front(24);
        {
            cp1.reserve_back(4);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1a, k, j * 4u + k, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p1);
            tile_regs_release();
            cp1.push_back(4);

            cp1.reserve_back(2);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1a, k, (4u + j) * 4u + k, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 2; j++) pack_tile(j, cb_p1);
            tile_regs_release();
            cp1.push_back(2);
        }
#endif

#ifdef HC2MT_FAST
        // HIDDEN IN zl_wait: hmr[0..3] = hm[0..3] * rb (rq arrived early from SR_B[0]!)
        crb.wait_front(1);
        {
            chmr.reserve_back(4);
            reconfig_data_format(cb_rb, cb_hm);
            mul_tiles_init(cb_hm, cb_rb);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) mul_tiles(cb_hm, cb_rb, j, 0, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_hmr);
            tile_regs_release();
            chmr.push_back(4);
        }
        chm.pop_front(4);
        crb.pop_front(1);

        // Pipelined mm2: SR_B[0] (zl[6..9] in cb_zl[0..3]) arrives FIRST -> k=6..9 overlapped with SR_A[0]!
        cz.wait_front(5);
        if (mt == 0u) {
            cw2a.wait_front(20);
            cw2b.wait_front(20);
        }
        {
            cg.reserve_back(4);
            reconfig_data_format(cb_w2a, cb_zl);
            matmul_init(cb_zl, cb_w2a, 0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_zl, cb_w2a, k, j * 10u + 6u + k, j);
            }
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_zl, cb_w2b, k, j * 10u + 6u + k, 2u + j);
            }
            cz.wait_front(11);  // SR_A[0] (zl[0..5] in cb_zl[5..10])
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 6; k++) matmul_tiles(cb_zl, cb_w2a, 5u + k, j * 10u + k, j);
            }
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 6; k++) matmul_tiles(cb_zl, cb_w2b, 5u + k, j * 10u + k, 2u + j);
            }
#ifdef HC2MT_V3_APPROX
            sigmoid_tile_init<true>();
            for (uint32_t j = 0; j < 4; j++) sigmoid_tile<VectorMode::RC, true>(j);
#else
            sigmoid_tile_init();
            for (uint32_t j = 0; j < 4; j++) sigmoid_tile(j);
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_g);
            tile_regs_release();
            cg.push_back(4);
        }
        cz.pop_front(11);

        cg.wait_front(4);
        chmr.wait_front(4);
        {
            cp2.reserve_back(4);
            reconfig_data_format(cb_hmr, cb_g);
            mul_tiles_init(cb_g, cb_hmr);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) mul_tiles(cb_g, cb_hmr, j, j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p2);
            tile_regs_release();
            cp2.push_back(4);
        }
        cg.pop_front(4);
        chmr.pop_front(4);
#else
        cz.wait_front(11);
        if (mt == 0u) {
            cw2a.wait_front(20);
            cw2b.wait_front(20);
        }
        {
            cg.reserve_back(4);
            reconfig_data_format(cb_w2a, cb_zl);
            matmul_init(cb_zl, cb_w2a, 0);
            pack_reconfig_data_format(cb_g);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 10; k++) matmul_tiles(cb_zl, cb_w2a, k, j * 10u + k, j);
            }
            for (uint32_t j = 0; j < 2; j++) {
                for (uint32_t k = 0; k < 10; k++) matmul_tiles(cb_zl, cb_w2b, k, j * 10u + k, 2u + j);
            }
#ifdef HC2MT_V3_APPROX
            sigmoid_tile_init<true>();
            for (uint32_t j = 0; j < 4; j++) sigmoid_tile<VectorMode::RC, true>(j);
#else
            sigmoid_tile_init();
            for (uint32_t j = 0; j < 4; j++) sigmoid_tile(j);
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_g);
            tile_regs_release();
            cg.push_back(4);
        }
        cz.pop_front(11);

        crb.wait_front(1);
        {
            chmr.reserve_back(4);
            reconfig_data_format(cb_rb, cb_hm);
            mul_tiles_init(cb_hm, cb_rb);
            pack_reconfig_data_format(cb_hmr);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) mul_tiles(cb_hm, cb_rb, j, 0, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_hmr);
            tile_regs_release();
            chmr.push_back(4);
        }
        chm.pop_front(4);
        crb.pop_front(1);

        cg.wait_front(4);
        chmr.wait_front(4);
        {
            cp2.reserve_back(4);
            mul_tiles_init(cb_g, cb_hmr);
            pack_reconfig_data_format(cb_p2);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) mul_tiles(cb_g, cb_hmr, j, j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p2);
            tile_regs_release();
            cp2.push_back(4);
        }
        cg.pop_front(4);
        chmr.pop_front(4);
#endif

        if (m < 20u) {
            CircularBuffer crp(cb_rp), cm(cb_mix);
            cp2.wait_front(4);
            crp.wait_front(12);
            {
                cm.reserve_back(4);
#ifndef HC2MT_FAST
                reconfig_data_format(cb_rp, cb_p2);
#endif
                add_tiles_init(cb_p2, cb_rp, true);
                pack_reconfig_data_format(cb_mix);
                tile_regs_acquire();
                for (uint32_t i = 0; i < 4; i++) add_tiles(cb_p2, cb_rp, i, i, i);
                for (uint32_t i = 0; i < 4; i++) add_tiles(cb_rp, cb_rp, 4u + i, 8u + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 4; i++) pack_tile(i, cb_mix);
                tile_regs_release();
                cm.push_back(4);
            }
            cp2.pop_front(4);
            crp.pop_front(12);
        }
    }
#endif

    cn.pop_front(4);
    c1.pop_front(1);
    cw1b.pop_front(20);
    cw1a.pop_front(24);
    cw2a.pop_front(20);
    cw2b.pop_front(20);
}
