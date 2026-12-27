// SPDX-License-Identifier: Apache-2.0
// ink2-small: LM head compute: per output tile n, dst = sum_k x_k @ W(k, n)
// (tile (k, n) of head as stored); fp32 accumulation in DEST), the first KT/2 weight tiles from cb_w, the rest from cb_w2.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#ifdef LMH_SFPU_AMAX
#include "api/compute/eltwise_unary/eltwise_unary.h"
#endif
#include "api/dataflow/circular_buffer.h"

#if defined(LMH_SFPU_AMAX) && defined(TRISC_MATH)
namespace ckernel::sfpu {

// Exact 32-column FP32 row-argmax on a single tile (relative to tile_index passed to _llk_math_eltwise_unary_sfpu_params_).
// Runs with VectorMode::C (Face 0+1 for rows 0..15, Face 2+3 for rows 16..31).
// GCC-15 rvtt_synth_renumber safe: FORCE_INLINE, compile-time constant dst_reg indices,
// pure vFloat max/min (NO sfpi::max, NO vUInt, NO v_elseif, NO nested v_if, NO sfpi::as!).
// Writes row max FP32 to col 0 (dst_reg[rb]) and exact FP32 col index (0.0f..31.0f) to col 1 (dst_reg[rb+1]).
FORCE_INLINE void lmh_rowargmax_tile_sfpi() {
    sfpi::vInt col = (sfpi::vConstTileId >> 1) & 7;
    sfpi::vFloat c_even = 0.0f;
    v_if((col & 1) != 0) { c_even = c_even + 2.0f; } v_endif;
    v_if((col & 2) != 0) { c_even = c_even + 4.0f; } v_endif;
    v_if((col & 4) != 0) { c_even = c_even + 8.0f; } v_endif;

#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat m = sfpi::dst_reg[rb];
        sfpi::vFloat v = sfpi::dst_reg[rb + 1];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[8 + rb];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[9 + rb];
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

        // Exact lower-column tie-break: scan f3 -> f2 -> f1 -> f0, then min-reduce best_c across 8 lanes!
        sfpi::vFloat best_c = 64.0f;
        v = sfpi::dst_reg[9 + rb];
        v_if(v == m) { best_c = c_even + 17.0f; } v_endif;
        v = sfpi::dst_reg[8 + rb];
        v_if(v == m) { best_c = c_even + 16.0f; } v_endif;
        v = sfpi::dst_reg[rb + 1];
        v_if(v == m) { best_c = c_even + 1.0f; } v_endif;
        v = sfpi::dst_reg[rb];
        v_if(v == m) { best_c = c_even; } v_endif;

        v = sfpi::vFloat(sfpi::subvec_shflror1(best_c));
        v_if(v < best_c) { best_c = v; } v_endif;
        v = sfpi::vFloat(sfpi::subvec_shflror1(best_c));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v_if(v < best_c) { best_c = v; } v_endif;
        v = sfpi::vFloat(sfpi::subvec_shflror1(best_c));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v_if(v < best_c) { best_c = v; } v_endif;

        sfpi::dst_reg[rb]     = m;
        sfpi::dst_reg[rb + 1] = best_c;
    }
}

}  // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_out = 16;

#ifndef LMH_AF
#define LMH_AF 56
#endif
#ifndef LMH_MT
#define LMH_MT 1
#endif
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t BK = get_compile_time_arg_val(1);
    const uint32_t nn = get_arg_val<uint32_t>(0);
    constexpr uint32_t HALF = KT / 2;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    CircularBuffer cx(cb_x), cw(cb_w), cw2(cb_w2), co(cb_out);
    cx.wait_front(KT * LMH_MT);
    reconfig_data_format(cb_w, cb_x);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_x, cb_w, 0);
#ifdef LMH_OWN
    const uint32_t na = (((nn * LMH_AF + 50) / 100) > (nn + 1) / 2 ? ((nn * LMH_AF + 50) / 100) : (nn + 1) / 2);
    const uint32_t nb = nn - na;
#ifdef LMH_SFPU_AMAX
    const uint32_t n0 = get_arg_val<uint32_t>(1);
#endif
    constexpr uint32_t CHUNK = (LMH_MT > 4) ? 4u : LMH_MT;
    constexpr uint32_t NPASS = (LMH_MT > 4) ? 2u : 1u;
    for (uint32_t m = 0; m < nn; m++) {   // A0, B0, ..., A(nb-1), B(nb-1), then the remaining A (cb_w = reader)
        const bool fromB = m < 2 * nb && m % 2 == 1;
#ifdef LMH_SFPU_AMAX
        const uint32_t qx = (m < 2u * nb) ? ((m % 2u == 0u) ? (m / 2u) : (na + m / 2u)) : (nb + (m - 2u * nb));
        const uint32_t c0 = (n0 + qx) * 32u;
        const uint32_t lim = (c0 + 32u <= LMH_VALID) ? 32u : ((c0 < LMH_VALID) ? (LMH_VALID - c0) : 0u);
#endif
#ifdef LMH_BANK
        {
            constexpr uint32_t J = KT / 8;
            CircularBuffer& c = fromB ? cw2 : cw;
            const uint32_t cid = fromB ? cb_w2 : cb_w;
            c.wait_front(KT);
            for (uint32_t pass = 0; pass < NPASS; pass++) {
                tile_regs_acquire();
#ifndef LMH_NOMM
                for (uint32_t mt = 0; mt < CHUNK; mt++) {
                    const uint32_t x_off = (pass * CHUNK + mt) * KT;
                    for (uint32_t k = 0; k < KT; k++) matmul_tiles(cb_x, cid, x_off + k, (k % 8) * J + k / 8, mt);
                }
#endif
#ifdef LMH_SFPU_AMAX
                if (lim == 32u) {
                    for (uint32_t mt = 0; mt < CHUNK; mt++) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::lmh_rowargmax_tile_sfpi, mt, VectorMode::C)));
                    }
                }
#endif
                tile_regs_commit();
                co.reserve_back(CHUNK);
                tile_regs_wait();
                for (uint32_t mt = 0; mt < CHUNK; mt++) pack_tile(mt, cb_out);
                tile_regs_release();
                co.push_back(CHUNK);
            }
            c.pop_front(KT);
        }
        if (false)
#endif
        {
            tile_regs_acquire();
            for (uint32_t b = 0; b < KT; b += BK) {
                CircularBuffer& c = fromB ? cw2 : cw;
                const uint32_t cid = fromB ? cb_w2 : cb_w;
                c.wait_front(BK);
#ifndef LMH_NOMM
                for (uint32_t mt = 0; mt < LMH_MT; mt++) {
                    const uint32_t x_off = mt * KT + b;
                    for (uint32_t i = 0; i < BK; i++) matmul_tiles(cb_x, cid, x_off + i, i, mt);
                }
#endif
                c.pop_front(BK);
            }
#ifdef LMH_SFPU_AMAX
            if (lim == 32u) {
                for (uint32_t mt = 0; mt < LMH_MT; mt++) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::lmh_rowargmax_tile_sfpi, mt, VectorMode::C)));
                }
            }
#endif
            tile_regs_commit();
            co.reserve_back(LMH_MT);
            tile_regs_wait();
            for (uint32_t mt = 0; mt < LMH_MT; mt++) pack_tile(mt, cb_out);
            tile_regs_release();
            co.push_back(LMH_MT);
        }
    }
    if (false)
#endif
    for (uint32_t q = 0; q < nn; q++) {
        tile_regs_acquire();
        for (uint32_t b = 0; b < KT; b += BK) {
            const bool hi = b >= HALF;
            CircularBuffer& c = hi ? cw2 : cw;
            const uint32_t cid = hi ? cb_w2 : cb_w;
            c.wait_front(BK);
#ifndef LMH_NOMM
            for (uint32_t i = 0; i < BK; i++) matmul_tiles(cb_x, cid, b + i, i, 0);
#endif
            c.pop_front(BK);
        }
        tile_regs_commit();
        co.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
    }
}
