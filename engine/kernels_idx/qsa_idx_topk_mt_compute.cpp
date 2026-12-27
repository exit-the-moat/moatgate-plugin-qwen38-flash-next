// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_topk_mt_compute.cpp: Dual-RISC split-output (cb_sc_lo=16 for ROLE 1, cb_sc_hi=17 for ROLE 0)
// 1-pass multi-subgroup (N_SG = 1..8 -> 8..64 rows) QSA Indexer Compute!
// Compile-time args: [SCALE_BITS, N_SG]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#if defined(IDX_ANYHIT) && !defined(IDX_FPU_FAST)
#define IDX_FPU_FAST 1
#endif
#ifdef IDX_FPU_FAST
#include "api/compute/eltwise_binary_sfpu.h"
#endif
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
FORCE_INLINE void qsa_relu_sum4_mt() {
    sfpi::vFloat zero = 0.0f;
    sfpi::vFloat sc   = 0.08838834764831845f; // 1.0f / sqrt(128.0f)
#pragma GCC unroll 4
    for (int s = 0; s < 4; s++) {
        sfpi::vFloat a0 = sfpi::dst_reg[s];      v_if(a0 < zero) { a0 = zero; } v_endif;
        sfpi::vFloat a1 = sfpi::dst_reg[4 + s];  v_if(a1 < zero) { a1 = zero; } v_endif;
        sfpi::vFloat a2 = sfpi::dst_reg[16 + s]; v_if(a2 < zero) { a2 = zero; } v_endif;
        sfpi::vFloat a3 = sfpi::dst_reg[20 + s]; v_if(a3 < zero) { a3 = zero; } v_endif;
        sfpi::dst_reg[s] = ((a0 + a1) + (a2 + a3)) * sc + zero;

        sfpi::vFloat b0 = sfpi::dst_reg[8 + s];  v_if(b0 < zero) { b0 = zero; } v_endif;
        sfpi::vFloat b1 = sfpi::dst_reg[12 + s]; v_if(b1 < zero) { b1 = zero; } v_endif;
        sfpi::vFloat b2 = sfpi::dst_reg[24 + s]; v_if(b2 < zero) { b2 = zero; } v_endif;
        sfpi::vFloat b3 = sfpi::dst_reg[28 + s]; v_if(b3 < zero) { b3 = zero; } v_endif;
        sfpi::dst_reg[8 + s] = ((b0 + b1) + (b2 + b3)) * sc + zero;
    }
}

#ifdef IDX_FPU_FAST
#ifdef IDX_ANYHIT
// 12-insn bit-exact any-hit detector for rows 0..7 against live per-row thresh in DEST[4] (offset TH_OFF).
// Computes exact row-max across all 32 cols (4-way SFPSWAP + 3-stage subvec_shflror1 SFPSWAP) and writes
// 1.0f (0x3F80) iff max > th else 0.0f (0x0000) into rows 8..15 col 0 (1-load zero-skip on RISC-V!).
// MUST stay FORCE_INLINE so GCC -mtt-tensix-optimize-replay never outlines and clobbers matmul_init replay slots!
template <int TH_OFF>
FORCE_INLINE void qsa_anyhit_from_th4_mt() {
#pragma GCC unroll 2
    for (int rb = 0; rb < 4; rb += 2) {
        const int f0 = rb;      // Face 0 even cols (rows 0..3 or 4..7)
        const int f1 = rb + 1;  // Face 0 odd cols
        const int f2 = 8 + rb;  // Face 1 even cols
        const int f3 = 9 + rb;  // Face 1 odd cols

        sfpi::vFloat m = sfpi::dst_reg[f0];
        sfpi::vFloat v = sfpi::dst_reg[f1];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[f2];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[f3];
        v_if(v > m) { m = v; } v_endif;

        v = sfpi::vFloat(sfpi::subvec_shflror1(m));
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::vFloat(sfpi::subvec_shflror1(m));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::vFloat(sfpi::subvec_shflror1(m));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v_if(v > m) { m = v; } v_endif;

        sfpi::vFloat flag = 0.0f;
        const sfpi::vFloat th = sfpi::dst_reg[TH_OFF + f0];
        v_if(m > th) { flag = 1.0f; } v_endif;
        sfpi::dst_reg[4 + f0] = flag;
    }
}
#else
// Hardware SFPU 32-bit hit bitmask for rows 0..7 against live per-row thresh in DEST[4] (relative offset TH_OFF).
// Stores 4 encoded mask bytes in-place into unused rows 8..15 (cols 0,2,4,6) of the SAME tile (zero extra CB/pack!).
// Col 0 is 0x0000 iff ALL 32 scores <= thresh (1-load zero-skip on RISC-V), else (0x3F00 | byte) << 16!
template <int TH_OFF>
FORCE_INLINE void qsa_mask_from_th4_mt() {
    sfpi::vInt col = (sfpi::vConstTileId >> 1) & 7;
    sfpi::vUInt bit_w = 1u;
    v_if(col >= 4)       { bit_w = bit_w << 4; } v_endif;
    v_if((col & 2) != 0) { bit_w = bit_w << 2; } v_endif;
    v_if((col & 1) != 0) { bit_w = bit_w << 1; } v_endif;

#pragma GCC unroll 2
    for (int rb = 0; rb < 4; rb += 2) {
        const int f0 = rb;      // Face 0 even cols (rows 0..3 or 4..7)
        const int f1 = rb + 1;  // Face 0 odd cols
        const int f2 = 8 + rb;  // Face 1 even cols
        const int f3 = 9 + rb;  // Face 1 odd cols

        sfpi::vUInt comb = 0u;
        {
            const sfpi::vFloat th = sfpi::dst_reg[TH_OFF + f0];
            sfpi::vFloat s = sfpi::dst_reg[f3];
            v_if(s > th) { comb = bit_w; } v_endif;
            comb = comb << 8;
            s = sfpi::dst_reg[f2];
            v_if(s > th) { comb = comb | bit_w; } v_endif;
            comb = comb << 8;
            s = sfpi::dst_reg[f1];
            v_if(s > th) { comb = comb | bit_w; } v_endif;
            comb = comb << 8;
            s = sfpi::dst_reg[f0];
            v_if(s > th) { comb = comb | bit_w; } v_endif;
        }

        // 3-stage OR-reduce across all 8 columns within each 4-row sub-vector!
        sfpi::vUInt r = sfpi::vUInt(sfpi::subvec_shflror1(comb));
        comb = comb | r;
        r = sfpi::vUInt(sfpi::subvec_shflror1(comb));
        r = sfpi::vUInt(sfpi::subvec_shflror1(r));
        comb = comb | r;
        r = sfpi::vUInt(sfpi::subvec_shflror1(comb));
        r = sfpi::vUInt(sfpi::subvec_shflror1(r));
        r = sfpi::vUInt(sfpi::subvec_shflror1(r));
        r = sfpi::vUInt(sfpi::subvec_shflror1(r));
        comb = comb | r;

        r = 0u;
        v_if(col == 0) {
            v_if(comb != 0u) { r = ((comb & 0xFFu) | 0x3F00u) << 16; } v_endif;
        } v_endif;
        v_if(col == 1) {
            r = (comb >> 8) & 0xFFu;
            v_if(r != 0u) { r = (r | 0x3F00u) << 16; } v_endif;
        } v_endif;
        v_if(col == 2) {
            r = (comb >> 16) & 0xFFu;
            v_if(r != 0u) { r = (r | 0x3F00u) << 16; } v_endif;
        } v_endif;
        v_if(col == 3) {
            r = (comb >> 24) & 0xFFu;
            v_if(r != 0u) { r = (r | 0x3F00u) << 16; } v_endif;
        } v_endif;

        sfpi::dst_reg[4 + f0] = sfpi::as<sfpi::vFloat>(r); // rows 8..15 cols 0,2,4,6
    }
}
#endif
#endif
} // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_q     = 0;
constexpr uint32_t cb_k     = 1;
constexpr uint32_t cb_ctl   = 2;
#ifdef IDX_FPU_FAST
constexpr uint32_t cb_th    = 9;   // N_SG tiles bf16: col 0 rows 0..7 = live per-row thresh_bf16
constexpr uint32_t cb_eye   = 10;  // 1 tile bf8: eye[0..15, 0] = 1.0f
#endif
constexpr uint32_t cb_sc_lo = 16;
constexpr uint32_t cb_sc_hi = 17;

inline uint32_t ctl_pop_word(CircularBuffer& cct) {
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

void kernel_main() {
    constexpr uint32_t N_SG    = get_compile_time_arg_val(1);
    constexpr uint32_t N_SG_LO = (N_SG + 1u) >> 1;
    constexpr uint32_t N_SG_HI = N_SG - N_SG_LO;
    constexpr uint32_t NQ_T    = N_SG * 4u;
    CircularBuffer cq(cb_q), ck(cb_k), cctl(cb_ctl), csc_lo(cb_sc_lo), csc_hi(cb_sc_hi);
    compute_kernel_hw_startup(cb_k, cb_q, cb_sc_lo);
    matmul_init(cb_q, cb_k, /*transpose=*/1);

    const uint32_t my_n = ctl_pop_word(cctl);
    if (my_n == 0u) return;

#ifdef IDX_FPU_FAST
#if defined(IDX_FPU_MIN_K_OV)
    constexpr uint32_t FPU_FAST_MIN_K = IDX_FPU_MIN_K_OV;
#elif defined(IDX_OPT3)
    constexpr uint32_t FPU_FAST_MIN_K = 4u;
#elif defined(IDX_ANYHIT) || defined(IDX_QMCAST)
    constexpr uint32_t FPU_FAST_MIN_K = 6u;
#else
    constexpr uint32_t FPU_FAST_MIN_K = 4u;
#endif
    const bool use_mask = (my_n > FPU_FAST_MIN_K);
    CircularBuffer cth(cb_th), ceye(cb_eye);
    if (use_mask) {
        ceye.wait_front(1);
        cth.wait_front(N_SG);
    }
    cq.wait_front(NQ_T);

    // IMPORTANT: Keep matmul_tiles + SFPU directly inside kernel_main() (NO outlined lambda!)
    // because matmul_init() uses manual replay buffer slots 16..31; an outlined function without
    // explicit ttreplay allows GCC -mtt-tensix-optimize-replay to clobber slots 16..31 and deadlock!
    for (uint32_t i = 0; i < my_n; i += 4u) {
        const uint32_t nb = (my_n - i < 4u) ? (my_n - i) : 4u;
        const bool do_mask = use_mask && (i > 0u);
        ck.wait_front(16);

        // Interleave lo/hi subgroups so ROLE 1 and ROLE 0 run 100% in parallel from sgi=0!
        for (uint32_t sgi = 0; sgi < N_SG_LO; sgi++) {
            const uint32_t n_halves = (sgi < N_SG_HI) ? 2u : 1u;
            for (uint32_t h = 0; h < n_halves; h++) {
                const uint32_t sg     = (h == 0u) ? sgi : (N_SG_LO + sgi);
                const uint32_t cb_dst = (h == 0u) ? cb_sc_lo : cb_sc_hi;
                CircularBuffer& csc   = (h == 0u) ? csc_lo : csc_hi;
                const uint32_t qb     = sg * 4u;

                csc.reserve_back(4);
                tile_regs_acquire();
                if (do_mask) {
                    // Broadcast live per-row thresh[0..7] into DEST[4] cols 0..7 in 16 FPU cycles (ZERO reconfig!)
                    matmul_tiles(cb_th, cb_eye, sg, 0, 4);
                }
                for (uint32_t j = 0; j < nb; j++) {
                    const uint32_t kb = j * 4u;
                    matmul_tiles(cb_q, cb_k, qb,      kb,     j);
                    matmul_tiles(cb_q, cb_k, qb + 1u, kb + 1, j);
                    matmul_tiles(cb_q, cb_k, qb + 2u, kb + 2, j);
                    matmul_tiles(cb_q, cb_k, qb + 3u, kb + 3, j);
                }
                if (do_mask) {
                    // add_binary_tile_init() sets SFPCONFIG + ADDR_MOD_7 for subvec_shflror1!
                    add_binary_tile_init();
                }
                for (uint32_t j = 0; j < nb; j++) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_relu_sum4_mt, j, VectorMode::RC_custom)));
                }
                if (do_mask) {
#ifdef IDX_ANYHIT
                    if (nb >= 1u) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_anyhit_from_th4_mt<128>, 0, VectorMode::RC_custom)));
                    if (nb >= 2u) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_anyhit_from_th4_mt<96>,  1, VectorMode::RC_custom)));
                    if (nb >= 3u) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_anyhit_from_th4_mt<64>,  2, VectorMode::RC_custom)));
                    if (nb >= 4u) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_anyhit_from_th4_mt<32>,  3, VectorMode::RC_custom)));
#else
                    if (nb >= 1u) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_mask_from_th4_mt<128>, 0, VectorMode::RC_custom)));
                    if (nb >= 2u) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_mask_from_th4_mt<96>,  1, VectorMode::RC_custom)));
                    if (nb >= 3u) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_mask_from_th4_mt<64>,  2, VectorMode::RC_custom)));
                    if (nb >= 4u) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_mask_from_th4_mt<32>,  3, VectorMode::RC_custom)));
#endif
                }
                tile_regs_commit();

                tile_regs_wait();
                for (uint32_t j = 0; j < nb; j++) {
                    pack_tile(j, cb_dst, j);
                }
                tile_regs_release();
                csc.push_back(4);
            }
        }

        ck.pop_front(16);
    }
    cq.pop_front(NQ_T);
    if (use_mask) {
        cth.pop_front(N_SG);
        ceye.pop_front(1);
    }
#else
    cq.wait_front(NQ_T);
    for (uint32_t i = 0; i < my_n; i += 4u) {
        const uint32_t nb = (my_n - i < 4u) ? (my_n - i) : 4u;
        ck.wait_front(16);

        for (uint32_t sg = 0; sg < N_SG; sg++) {
            const uint32_t qb = sg * 4u;
            const bool is_hi = (sg >= N_SG_LO);
            const uint32_t cb_dst = is_hi ? cb_sc_hi : cb_sc_lo;
            CircularBuffer& csc = is_hi ? csc_hi : csc_lo;

            csc.reserve_back(4);
            tile_regs_acquire();
            for (uint32_t j = 0; j < nb; j++) {
                const uint32_t kb = j * 4u;
                matmul_tiles(cb_q, cb_k, qb,      kb,     j);
                matmul_tiles(cb_q, cb_k, qb + 1u, kb + 1, j);
                matmul_tiles(cb_q, cb_k, qb + 2u, kb + 2, j);
                matmul_tiles(cb_q, cb_k, qb + 3u, kb + 3, j);
            }
            for (uint32_t j = 0; j < nb; j++) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_relu_sum4_mt, j, VectorMode::RC_custom)));
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < nb; j++) {
                pack_tile(j, cb_dst, j);
            }
            tile_regs_release();
            csc.push_back(4);
        }

        ck.pop_front(16);
    }
    cq.pop_front(NQ_T);
#endif
}
