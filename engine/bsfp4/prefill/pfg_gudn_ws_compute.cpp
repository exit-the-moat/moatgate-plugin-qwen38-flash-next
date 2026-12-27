// SPDX-License-Identifier: Apache-2.0
// pfg_gudn_ws_compute.cpp: Fused 1-Kernel Work-Stealing GU (SwiGLU) + DN (pack_untilize) Compute.
//   - Stage 1: Hardware tilize cb_rm (bf16 RM) -> cb_a (bf8 TILE)
//   - Stage 2: GU 2xc matmul (cb_a x cb_wgu) + in-DEST SwiGLU -> cb_mid (stays 100% in L1!)
//   - Stage 3: DN 1xc matmul (cb_mid x cb_wdn -> cb_strip) + pack_untilize -> cb_out (bf16 RM)
// All helpers marked FORCE_INLINE to prevent GCC -mtt-tensix-optimize-replay slot clobbering.
//
// CTAs: [KT_GU, NP, NT_DN, SW, PB, K_STEP, CMAX]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

#ifndef FORCE_INLINE
#define FORCE_INLINE __attribute__((always_inline)) inline
#endif

template <MathFidelity F, uint32_t TR = 0>
FORCE_INLINE void mmfb_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t rt, uint32_t kt) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR, ct, rt)));
}

template <MathFidelity F>
FORCE_INLINE void mmfb(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, ct, rt)));
}

constexpr uint32_t cb_wgu     = 0;
constexpr uint32_t cb_wdn     = 1;
constexpr uint32_t cb_a       = 2;
constexpr uint32_t cb_mid     = 3;
constexpr uint32_t cb_wgu_1   = 4;
constexpr uint32_t cb_ctl     = 5;
constexpr uint32_t cb_wdn_1   = 8;
constexpr uint32_t cb_out     = 16;
constexpr uint32_t cb_urm_in  = 17;
constexpr uint32_t cb_urm_out = 18;
constexpr uint32_t cb_strip   = 28;
constexpr uint32_t cb_rm      = 29;

FORCE_INLINE uint32_t ctl_pop_word(CircularBuffer& cct) {
    cct.wait_front(1);
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[0];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    cct.pop_front(1);
    return v;
}

#ifdef PFG_HIFI2
constexpr MathFidelity MF = MathFidelity::HiFi2;
#else
constexpr MathFidelity MF = MathFidelity::LoFi;
#endif

void kernel_main() {
    constexpr uint32_t KT_GU      = get_compile_time_arg_val(0); // 80 or 64
    constexpr uint32_t NP         = get_compile_time_arg_val(1); // 5 or 4 (== KT_DN)
    constexpr uint32_t NT_DN      = get_compile_time_arg_val(2); // 80 or 64
    constexpr uint32_t SW         = get_compile_time_arg_val(3); // 16 or 8
    constexpr uint32_t PB         = get_compile_time_arg_val(4); // 8 or 4
    constexpr uint32_t K_STEP     = get_compile_time_arg_val(5); // 16 or 8
    constexpr uint32_t CMAX       = get_compile_time_arg_val(6); // 2 (1..4)

    constexpr uint32_t NK_CHUNKS  = KT_GU / K_STEP;
    constexpr uint32_t NSTRIPS_DN = NT_DN / SW;
    constexpr uint32_t UBLK       = (SW >= 8u) ? 8u : 4u;
#ifdef PFG_2NOC_W
    constexpr uint32_t K_HALF     = K_STEP >> 1;
    constexpr uint32_t PB_HALF    = PB >> 1;
#endif

    CircularBuffer cct(cb_ctl), cwgu(cb_wgu), cwdn(cb_wdn), ca(cb_a);
    CircularBuffer cmid(cb_mid), co(cb_out), cst(cb_strip), crm(cb_rm);
#ifdef PFG_2NOC_W
    CircularBuffer cwgu1(cb_wgu_1), cwdn1(cb_wdn_1);
#endif

    compute_kernel_hw_startup(cb_a, cb_wgu);

#ifdef PFG_FUSE_URM
    {
        constexpr uint32_t NC_URM      = PFG_NC;
        constexpr uint32_t SW_URM      = 4u;
        constexpr uint32_t NSTRIPS_URM = KT_GU / SW_URM;
        const uint32_t MT_urm          = get_common_arg_val<uint32_t>(0);
        const uint32_t me              = get_arg_val<uint32_t>(0);
        const uint32_t njobs_urm       = MT_urm * NSTRIPS_URM;
        const uint32_t per_u           = njobs_urm / NC_URM;
        const uint32_t rem_u           = njobs_urm - per_u * NC_URM;
        const uint32_t nj_urm          = per_u + (me < rem_u ? 1u : 0u);
        if (nj_urm > 0u) {
            CircularBuffer curm_in(cb_urm_in), curm_out(cb_urm_out);
            reconfig_data_format_srca(cb_urm_in);
            pack_reconfig_data_format(cb_urm_out);
            pack_untilize_init<SW_URM, SW_URM>(cb_urm_in, cb_urm_out);
            for (uint32_t j = 0; j < nj_urm; j++) {
                curm_in.wait_front(SW_URM);
                curm_out.reserve_back(SW_URM);
                pack_untilize_block<SW_URM, SW_URM>(cb_urm_in, 1, cb_urm_out, 0);
                curm_out.push_back(SW_URM);
                curm_in.pop_front(SW_URM);
            }
            pack_untilize_uninit(cb_urm_out);
        }
    }
#endif

    while (true) {
        const uint32_t mt = ctl_pop_word(cct);
        if (mt == 0u) break;

        const uint32_t c = (mt >> 12) & 0xFu;

        // =====================================================================
        // STAGE 1: Tilize c M-tiles of x_rm (cb_rm bf16 -> cb_a bf8)
        // =====================================================================
        reconfig_data_format_srca(cb_rm);
        pack_reconfig_data_format(cb_a);
        tilize_init(cb_rm, KT_GU, cb_a);
        for (uint32_t r = 0; r < c; r++) {
            crm.wait_front(KT_GU);
            ca.reserve_back(KT_GU);
            tilize_block(cb_rm, KT_GU, cb_a);
            ca.push_back(KT_GU);
            crm.pop_front(KT_GU);
        }
        if (c < CMAX) {
            ca.reserve_back((CMAX - c) * KT_GU);
            ca.push_back((CMAX - c) * KT_GU);
        }
        tilize_uninit(cb_rm, cb_a);
        ca.wait_front(CMAX * KT_GU);

        // =====================================================================
        // STAGE 2: GU Matmul + In-DEST SwiGLU -> cb_mid (100% L1-resident!)
        //   c <= 4 => 2*c <= 8 BF16 DEST regs
        // =====================================================================
        cmid.reserve_back(CMAX * NP);
        reconfig_data_format(cb_wgu, cb_a);
        pack_reconfig_data_format(cb_mid);
        mmfb_init<MF, 1>(cb_a, cb_wgu, 2, c, KT_GU);
        for (uint32_t p = 0; p < NP; p++) {
            tile_regs_acquire();
#ifdef PFG_2NOC_W
            for (uint32_t kch = 0; kch < NK_CHUNKS; kch++) {
                const uint32_t kbase0 = kch * K_STEP;
                cwgu.wait_front(2u * K_HALF);
                for (uint32_t dk = 0; dk < K_HALF; dk++) {
                    mmfb<MF>(cb_a, cb_wgu, kbase0 + dk, 2u * dk, 0, 2, c, KT_GU);
                }
                cwgu.pop_front(2u * K_HALF);
                const uint32_t kbase1 = kbase0 + K_HALF;
                cwgu1.wait_front(2u * K_HALF);
                for (uint32_t dk = 0; dk < K_HALF; dk++) {
                    mmfb<MF>(cb_a, cb_wgu_1, kbase1 + dk, 2u * dk, 0, 2, c, KT_GU);
                }
                cwgu1.pop_front(2u * K_HALF);
            }
#else
            for (uint32_t kch = 0; kch < NK_CHUNKS; kch++) {
                cwgu.wait_front(2u * K_STEP);
                const uint32_t kbase = kch * K_STEP;
                for (uint32_t dk = 0; dk < K_STEP; dk++) {
                    mmfb<MF>(cb_a, cb_wgu, kbase + dk, 2u * dk, 0, 2, c, KT_GU);
                }
                cwgu.pop_front(2u * K_STEP);
            }
#endif
            silu_tile_init();
            for (uint32_t j = 0; j < c; j++) {
                silu_tile(2u * j);
            }
            mul_binary_tile_init();
            for (uint32_t j = 0; j < c; j++) {
                mul_binary_tile(2u * j, 2u * j + 1u, 2u * j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < c; j++) {
                pack_tile<true>(2u * j, cb_mid, j * NP + p);
            }
            tile_regs_release();
        }
        ca.pop_front(CMAX * KT_GU);
        cmid.push_back(CMAX * NP);

        // =====================================================================
        // STAGE 3: DN Matmul (cb_mid x cb_wdn -> cb_strip) + pack_untilize -> cb_out
        // =====================================================================
        cmid.wait_front(CMAX * NP);
        const uint32_t max_dc = (c == 1u) ? 8u : ((c == 2u) ? 4u : 2u);
        for (uint32_t st = 0; st < NSTRIPS_DN; st++) {
            cst.reserve_back(CMAX * SW);
            reconfig_data_format(cb_wdn, cb_mid);
            pack_reconfig_data_format(cb_strip);
            mmfb_init<MF, 1>(cb_mid, cb_wdn, 1, c, NP);
            for (uint32_t dp0 = 0; dp0 < SW; dp0 += PB) {
#ifdef PFG_2NOC_W
                cwdn.wait_front(PB_HALF * NP);
                for (uint32_t d0 = 0; d0 < PB_HALF; d0 += max_dc) {
                    const uint32_t dc = (PB_HALF - d0) < max_dc ? (PB_HALF - d0) : max_dc;
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < dc; d++) {
                        const uint32_t wbase = (d0 + d) * NP;
                        const uint32_t dbase = d * c;
                        for (uint32_t k = 0; k < NP; k++) {
                            mmfb<MF>(cb_mid, cb_wdn, k, wbase + k, dbase, 1, c, NP);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t d = 0; d < dc; d++) {
                        const uint32_t dbase = d * c;
                        const uint32_t col = dp0 + d0 + d;
                        for (uint32_t j = 0; j < c; j++) {
                            pack_tile<true>(dbase + j, cb_strip, j * SW + col);
                        }
                    }
                    tile_regs_release();
                }
                cwdn.pop_front(PB_HALF * NP);

                cwdn1.wait_front(PB_HALF * NP);
                for (uint32_t d0 = 0; d0 < PB_HALF; d0 += max_dc) {
                    const uint32_t dc = (PB_HALF - d0) < max_dc ? (PB_HALF - d0) : max_dc;
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < dc; d++) {
                        const uint32_t wbase = (d0 + d) * NP;
                        const uint32_t dbase = d * c;
                        for (uint32_t k = 0; k < NP; k++) {
                            mmfb<MF>(cb_mid, cb_wdn_1, k, wbase + k, dbase, 1, c, NP);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t d = 0; d < dc; d++) {
                        const uint32_t dbase = d * c;
                        const uint32_t col = dp0 + PB_HALF + d0 + d;
                        for (uint32_t j = 0; j < c; j++) {
                            pack_tile<true>(dbase + j, cb_strip, j * SW + col);
                        }
                    }
                    tile_regs_release();
                }
                cwdn1.pop_front(PB_HALF * NP);
#else
                cwdn.wait_front(PB * NP);
                for (uint32_t d0 = 0; d0 < PB; d0 += max_dc) {
                    const uint32_t dc = (PB - d0) < max_dc ? (PB - d0) : max_dc;
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < dc; d++) {
                        const uint32_t wbase = (d0 + d) * NP;
                        const uint32_t dbase = d * c;
                        for (uint32_t k = 0; k < NP; k++) {
                            mmfb<MF>(cb_mid, cb_wdn, k, wbase + k, dbase, 1, c, NP);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t d = 0; d < dc; d++) {
                        const uint32_t dbase = d * c;
                        const uint32_t col = dp0 + d0 + d;
                        for (uint32_t j = 0; j < c; j++) {
                            pack_tile<true>(dbase + j, cb_strip, j * SW + col);
                        }
                    }
                    tile_regs_release();
                }
                cwdn.pop_front(PB * NP);
#endif
            }
            cst.push_back(CMAX * SW);

            reconfig_data_format_srca(cb_strip);
            pack_reconfig_data_format(cb_out);
            pack_untilize_init<UBLK, SW>(cb_strip, cb_out);
            for (uint32_t r = 0; r < c; r++) {
                co.reserve_back(SW);
                for (uint32_t b = 0; b < SW / UBLK; b++) {
                    cst.wait_front(UBLK);
                    pack_untilize_block<UBLK, SW>(cb_strip, 1, cb_out, b);
                    cst.pop_front(UBLK);
                }
                co.push_back(SW);
            }
            if (c < CMAX) {
                cst.wait_front((CMAX - c) * SW);
                cst.pop_front((CMAX - c) * SW);
            }
            pack_untilize_uninit(cb_out);
        }
        cmid.pop_front(CMAX * NP);
    }
}
