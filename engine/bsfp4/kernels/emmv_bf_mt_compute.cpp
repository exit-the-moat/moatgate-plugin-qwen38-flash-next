// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// emmv_bf_mt_compute.cpp (v2): Multi-Tile Single-Copy Native BF4/BF8 ExpertMMV Compute (MT=2,3,4,8; M=64..256).
// v2 optimizations:
//   1. Batched Phase-1 compute: run ALL active mt matmuls + SiLU*up for job j under ONE reconfig/mmfb_init,
//      then ALL active mt ELWMUL weight push-downs under ONE reconfig/ELWMUL init (4-8x fewer reconfigs!).
//   2. Dynamic greedy Phase-2 block packing (BU_U_MAX=8, MAX_SLOTS_BLK=16): 2-3x larger W_dn DRAM bursts
//      and 2-3x fewer NOC_1 multicast barriers at MT=4/8 with zero extra cb_mid2 L1!
//   3. Cached 4-expert tile_mask word reads in Phase 2 (4x fewer TRISC mailbox syncs).
//
// CTAs: [HAS_SH]
// Defines: EMMV_BF_LOFI, EMMV_KT_GU, EMMV_NP_GU, EMMV_IT_DN, EMMV_BU_U_MAX, EMMV_MAX_SLOTS_BLK, EMMV_MT
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

template <MathFidelity F, uint32_t TR = 0>
inline void mmfb_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t rt, uint32_t kt) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR, ct, rt)));
}

template <MathFidelity F>
inline void mmfb(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, ct, rt)));
}

static inline uint32_t popcnt8(uint32_t x) {
    x = (x & 0x55u) + ((x >> 1) & 0x55u);
    x = (x & 0x33u) + ((x >> 2) & 0x33u);
    return (x + (x >> 4)) & 0x0Fu;
}

constexpr uint32_t cb_a    = 0;
constexpr uint32_t cb_w1   = 1;
constexpr uint32_t cb_w2   = 2;
constexpr uint32_t cb_wm1  = 3;
constexpr uint32_t cb_tmp  = 4;
constexpr uint32_t cb_mid1 = 5;
constexpr uint32_t cb_mid2 = 6;
constexpr uint32_t cb_sh   = 7;
constexpr uint32_t cb_ctl  = 8;
constexpr uint32_t cb_out  = 16;

inline uint32_t ctl_get(uint32_t idx) {
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[idx];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    return v;
}

#ifdef EMMV_BF_LOFI
constexpr MathFidelity MF = MathFidelity::LoFi;
#else
constexpr MathFidelity MF = MathFidelity::HiFi2;
#endif

void kernel_main() {
    constexpr uint32_t HAS_SH = get_compile_time_arg_val(0);
#ifndef EMMV_KT_GU
#define EMMV_KT_GU 80u
#endif
#ifndef EMMV_NP_GU
#define EMMV_NP_GU 4u
#endif
#ifndef EMMV_IT_DN
#define EMMV_IT_DN 4u
#endif
#ifndef EMMV_BU_U_MAX
#define EMMV_BU_U_MAX 8u
#endif
#ifndef EMMV_MAX_SLOTS_BLK
#define EMMV_MAX_SLOTS_BLK 16u
#endif
#ifndef EMMV_MT
#define EMMV_MT 4u
#endif
    constexpr uint32_t KT_GU         = EMMV_KT_GU;
    constexpr uint32_t NP_GU         = EMMV_NP_GU;
    constexpr uint32_t PAIR_T        = 2u * KT_GU;
    constexpr uint32_t IT_DN         = EMMV_IT_DN;
    constexpr uint32_t BU_U_MAX      = EMMV_BU_U_MAX;
    constexpr uint32_t MAX_SLOTS_BLK = EMMV_MAX_SLOTS_BLK;
    constexpr uint32_t MT            = EMMV_MT;
    constexpr uint32_t BU_IT_W       = BU_U_MAX * IT_DN;
    constexpr uint32_t BU_IT_MID     = MAX_SLOTS_BLK * IT_DN;

    CircularBuffer ca(cb_a), cw1(cb_w1), cw2(cb_w2), cwm(cb_wm1), ctmp(cb_tmp),
                   cm1(cb_mid1), cm2(cb_mid2), csh(cb_sh), cctl(cb_ctl), co(cb_out);

    compute_kernel_hw_startup(cb_a, cb_w1);

    cctl.wait_front(1);
    const uint32_t ctl   = ctl_get(0);
    const uint32_t j0_p1 = ctl_get(1);
    const uint32_t nj_p1 = ctl & 0xFFFu;
    const uint32_t U     = (ctl >> 12) & 0xFFFu;
    const uint32_t is_p2 = (ctl >> 24) & 1u;

    // =========================================================================
    // PHASE 1: Batched per-job matmuls + SiLU*up -> batched ELWMUL -> mid_w!
    // =========================================================================
    if (nj_p1 > 0) {
        ca.wait_front(MT * KT_GU);
        uint32_t cached_widx = 0xFFFFFFFFu;
        uint32_t cached_mword = 0u;
        for (uint32_t j = 0; j < nj_p1; j++) {
            const uint32_t u = (j0_p1 + j) / NP_GU;
            const uint32_t widx = 2u + (u >> 2);
            if (widx != cached_widx) {
                cached_widx = widx;
                cached_mword = ctl_get(widx);
            }
            const uint32_t mask = (cached_mword >> ((u & 3u) << 3)) & 0xFFu;
            const uint32_t n_act = popcnt8(mask);

            cw1.wait_front(PAIR_T);
            // Pass 1a: ONE reconfig/init for all n_act active mt tiles of job j!
            reconfig_data_format(cb_w1, cb_a);
            mmfb_init<MF, 1>(cb_a, cb_w1, 2, 1, 1);
#ifdef EMMV_MT_FAST
            pack_reconfig_data_format(cb_tmp);
            uint32_t act_mts[MT];
            uint32_t n_act_i = 0u;
            for (uint32_t mt = 0; mt < MT; mt++) {
                if ((mask >> mt) & 1u) act_mts[n_act_i++] = mt;
            }
            for (uint32_t ai = 0; ai < n_act_i; ) {
                if (ai + 1u < n_act_i) {
                    const uint32_t a_off0 = act_mts[ai] * KT_GU;
                    const uint32_t a_off1 = act_mts[ai + 1u] * KT_GU;
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < KT_GU; k++) {
                        mmfb<MF>(cb_a, cb_w1, a_off0 + k, 2u * k, 0, 2, 1, 1);
                        mmfb<MF>(cb_a, cb_w1, a_off1 + k, 2u * k, 2, 2, 1, 1);
                    }
                    silu_tile_init();
                    silu_tile(0);
                    silu_tile(2);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    mul_binary_tile(2, 3, 2);
                    tile_regs_commit();
                    tile_regs_wait();
                    ctmp.reserve_back(1);
                    pack_tile(0, cb_tmp);
                    ctmp.push_back(1);
                    ctmp.reserve_back(1);
                    pack_tile(2, cb_tmp);
                    ctmp.push_back(1);
                    tile_regs_release();
                    ai += 2u;
                } else {
                    const uint32_t a_off = act_mts[ai] * KT_GU;
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < KT_GU; k++) {
                        mmfb<MF>(cb_a, cb_w1, a_off + k, 2u * k, 0, 2, 1, 1);
                    }
                    silu_tile_init();
                    silu_tile(0);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    ctmp.reserve_back(1);
                    pack_tile(0, cb_tmp);
                    ctmp.push_back(1);
                    tile_regs_release();
                    ai += 1u;
                }
            }
#else
            for (uint32_t mt = 0; mt < MT; mt++) {
                if (!((mask >> mt) & 1u)) continue;
                const uint32_t a_off = mt * KT_GU;
                tile_regs_acquire();
                for (uint32_t k = 0; k < KT_GU; k++) {
                    mmfb<MF>(cb_a, cb_w1, a_off + k, 2u * k, 0, 2, 1, 1);
                }
                silu_tile_init();
                silu_tile(0);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                tile_regs_commit();
                ctmp.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_tmp);
                pack_tile(0, cb_tmp);
                tile_regs_release();
                ctmp.push_back(1);
            }
#endif
            cw1.pop_front(PAIR_T);

            // Pass 1b: ONE reconfig/init for all n_act ELWMUL weight push-downs (wrap-safe 1-tile pops)!
            for (uint32_t ka = 0; ka < n_act; ka++) {
                ctmp.wait_front(1);
                cwm.wait_front(1);
                if (ka == 0u) {
                    reconfig_data_format(cb_tmp, cb_wm1);
                    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(cb_tmp, cb_wm1)));
                    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MF>(cb_tmp, cb_wm1, 1)));
#ifdef EMMV_MT_FAST
                    pack_reconfig_data_format(cb_mid1);
#endif
                }
                tile_regs_acquire();
                UNPACK((llk_unpack_AB<BroadcastType::COL>(cb_tmp, cb_wm1, 0, 0)));
                MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::COL, true, MF>(cb_tmp, cb_wm1, 0, false)));
                tile_regs_commit();
                cm1.reserve_back(1);
                tile_regs_wait();
#ifndef EMMV_MT_FAST
                pack_reconfig_data_format(cb_mid1);
#endif
                pack_tile(0, cb_mid1);
                tile_regs_release();
                cm1.push_back(1);
                ctmp.pop_front(1);
                cwm.pop_front(1);
            }
        }
        ca.pop_front(MT * KT_GU);
    }

    // =========================================================================
    // PHASE 2 (80 cores): Dynamic greedy block packing (<=BU_U_MAX, <=MAX_SLOTS_BLK)
    // =========================================================================
    if (is_p2) {
        if (U > 0) {
            reconfig_data_format(cb_w2, cb_mid2);
            mmfb_init<MF, 1>(cb_mid2, cb_w2, 1, 1, 1);
            tile_regs_acquire();

            // Zero-stack streaming block reader (only 8B of masks cached per block!)
            uint32_t cached_widx = 0xFFFFFFFFu;
            uint32_t cached_mword = 0u;
            auto get_mask = [&](uint32_t u_idx) -> uint32_t {
                const uint32_t widx = 2u + (u_idx >> 2);
                if (widx != cached_widx) {
                    cached_widx = widx;
                    cached_mword = ctl_get(widx);
                }
                return (cached_mword >> ((u_idx & 3u) << 3)) & 0xFFu;
            };

            uint8_t blk_masks[BU_U_MAX];
            uint32_t u0 = 0u;
            uint32_t peek_u = 0u;
            uint32_t peek_m = get_mask(0u);
            while (u0 < U) {
                uint32_t cnt = 0u;
                uint32_t n_act = 0u;
                while (u0 + cnt < U && cnt < BU_U_MAX) {
                    const uint32_t u_cur = u0 + cnt;
                    const uint32_t m_cur = (u_cur == peek_u) ? peek_m : get_mask(u_cur);
                    const uint32_t pc = popcnt8(m_cur);
                    if (cnt > 0u && n_act + pc > MAX_SLOTS_BLK) {
                        peek_u = u_cur;
                        peek_m = m_cur;
                        break;
                    }
                    blk_masks[cnt] = static_cast<uint8_t>(m_cur);
                    n_act += pc;
                    cnt++;
                }

                cm2.wait_front(BU_IT_MID);
                cw2.wait_front(BU_IT_W);
                uint32_t mid_idx = 0u;
                for (uint32_t b = 0; b < cnt; b++) {
                    const uint32_t mask = blk_masks[b];
                    const uint32_t w_base = b * IT_DN;
                    for (uint32_t mt = 0; mt < MT; mt++) {
                        if (!((mask >> mt) & 1u)) continue;
                        for (uint32_t k = 0; k < IT_DN; k++) {
                            mmfb<MF>(cb_mid2, cb_w2, mid_idx + k, w_base + k, mt, 1, 1, 1);
                        }
                        mid_idx += IT_DN;
                    }
                }
                cm2.pop_front(BU_IT_MID);
                cw2.pop_front(BU_IT_W);
                u0 += cnt;
            }
            tile_regs_commit();

            if constexpr (HAS_SH == 0) {
                co.reserve_back(MT);
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                for (uint32_t mt = 0; mt < MT; mt++) {
                    pack_tile(mt, cb_out);
                }
                tile_regs_release();
                co.push_back(MT);
            } else {
#ifdef EMMV_MT_FAST
                // Wrap-safe 1-tile push/pop on cb_tmp + hoisted pack_reconfig_data_format(cb_out)
                tile_regs_wait();
                pack_reconfig_data_format(cb_tmp);
                for (uint32_t mt = 0; mt < MT; mt++) {
                    ctmp.reserve_back(1);
                    pack_tile(mt, cb_tmp);
                    ctmp.push_back(1);
                }
                tile_regs_release();

                csh.wait_front(MT);
                reconfig_data_format(cb_tmp, cb_sh);
                add_tiles_init(cb_tmp, cb_sh);
                pack_reconfig_data_format(cb_out);
                co.reserve_back(MT);
                for (uint32_t mt = 0; mt < MT; mt++) {
                    ctmp.wait_front(1);
                    tile_regs_acquire();
                    add_tiles(cb_tmp, cb_sh, 0, mt, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_out);
                    tile_regs_release();
                    ctmp.pop_front(1);
                }
                co.push_back(MT);
                csh.pop_front(MT);
#else
                ctmp.reserve_back(MT);
                tile_regs_wait();
                pack_reconfig_data_format(cb_tmp);
                for (uint32_t mt = 0; mt < MT; mt++) {
                    pack_tile(mt, cb_tmp);
                }
                tile_regs_release();
                ctmp.push_back(MT);

                ctmp.wait_front(MT);
                csh.wait_front(MT);
                reconfig_data_format(cb_tmp, cb_sh);
                add_tiles_init(cb_tmp, cb_sh);
                co.reserve_back(MT);
                for (uint32_t mt = 0; mt < MT; mt++) {
                    tile_regs_acquire();
                    add_tiles(cb_tmp, cb_sh, mt, mt, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_out);
                    pack_tile(0, cb_out);
                    tile_regs_release();
                }
                co.push_back(MT);
                ctmp.pop_front(MT);
                csh.pop_front(MT);
#endif
            }
        } else {
            if constexpr (HAS_SH == 1) {
                csh.wait_front(MT);
                reconfig_data_format_srca(cb_sh);
                copy_tile_to_dst_init_short(cb_sh);
                co.reserve_back(MT);
                for (uint32_t mt = 0; mt < MT; mt++) {
                    tile_regs_acquire();
                    copy_tile(cb_sh, mt, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_out);
                    pack_tile(0, cb_out);
                    tile_regs_release();
                }
                co.push_back(MT);
                csh.pop_front(MT);
            } else {
                co.reserve_back(MT);
                tile_regs_acquire();
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                for (uint32_t mt = 0; mt < MT; mt++) {
                    pack_tile(0, cb_out);
                }
                tile_regs_release();
                co.push_back(MT);
            }
        }
    }

    cctl.pop_front(1);
}
