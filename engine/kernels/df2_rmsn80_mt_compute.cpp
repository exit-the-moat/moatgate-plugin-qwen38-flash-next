// SPDX-License-Identifier: Apache-2.0
// df2_rmsn80_mt_compute.cpp: 80-core (0,0)..(7,9) harvesting-safe multi-tile 23-bit IEEE FP32 RMSNorm compute kernel (H=2560, M=32*NT_M).
// Direct FP32 DEST SFPI rowsum(x^2) + UnpackToDestFp32 SFPU 2-stage reduction & final normalize (ZERO 7-bit FPU truncation!).
// Zero sfpi::max (Blackhole A0 safe).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Full 23-bit IEEE FP32 row-sum across all 32 columns of DEST[0], broadcast to all 32 columns.
// Invoked with VectorMode::C (Face 0+1 then Face 2+3). FORCE_INLINE to prevent replay-slot clobber.
FORCE_INLINE void rowsum_dst0_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat s = (sfpi::vFloat(sfpi::dst_reg[rb]) + sfpi::vFloat(sfpi::dst_reg[rb + 1]))
                       + (sfpi::vFloat(sfpi::dst_reg[8 + rb]) + sfpi::vFloat(sfpi::dst_reg[9 + rb]));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(s));
        sfpi::vFloat t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        sfpi::dst_reg[rb]     = s;
        sfpi::dst_reg[rb + 1] = s;
        sfpi::dst_reg[8 + rb] = s;
        sfpi::dst_reg[9 + rb] = s;
    }
}
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t CB_X         = 0;   // bf16 (Default)
constexpr uint32_t CB_NW        = 1;   // bf16 (Default)
constexpr uint32_t CB_PART      = 4;   // fp32 (Default; pack-only)
constexpr uint32_t CB_ROW_G     = 5;   // fp32 (UnpackToDestFp32!)
constexpr uint32_t CB_RSUM      = 6;   // fp32 (Default; pack-only)
constexpr uint32_t CB_COL_G     = 7;   // fp32 (UnpackToDestFp32!)
constexpr uint32_t CB_RSQRT_SRC = 8;   // fp32 (Default; pack-only)
constexpr uint32_t CB_RSQRT     = 9;   // fp32 (UnpackToDestFp32!)
constexpr uint32_t CB_XNW       = 10;  // fp32 (UnpackToDestFp32!)
constexpr uint32_t CB_OUT       = 16;  // bf16 (Default; pack-only)

void kernel_main() {
    constexpr uint32_t NT_M       = get_compile_time_arg_val(0);
    constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_BITS   = get_compile_time_arg_val(2);

    const uint32_t c = get_arg_val<uint32_t>(0);
    const bool is_rl   = ((c & 7u) == 0u);
    const bool is_root = (c == 0u);

    compute_kernel_hw_startup(CB_X, CB_NW, CB_OUT);
    cb_wait_front(CB_NW, 1);

    for (uint32_t tm = 0; tm < NT_M; ++tm) {
        cb_wait_front(CB_X, 1);

        // 1. Exact 23-bit FP32 rowsum(x^2) directly in DEST[0] -> CB_PART (fp32)
        cb_reserve_back(CB_PART, 1);
        reconfig_data_format(CB_X, CB_X);
        pack_reconfig_data_format(CB_PART);
        mul_tiles_init(CB_X, CB_X);
        tile_regs_acquire();
        mul_tiles(CB_X, CB_X, 0, 0, 0);
        add_binary_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_dst0_sfpi, 0, VectorMode::C)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_PART);
        tile_regs_release();
        cb_push_back(CB_PART, 1);

        // 2. Overlap exact xnw = x * nw -> CB_XNW (fp32) while 2-stage NOC reduction runs!
        cb_reserve_back(CB_XNW, 1);
        reconfig_data_format(CB_X, CB_NW);
        pack_reconfig_data_format(CB_XNW);
        mul_tiles_init(CB_X, CB_NW);
        tile_regs_acquire();
        mul_tiles(CB_X, CB_NW, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_XNW);
        tile_regs_release();
        cb_push_back(CB_XNW, 1);
        cb_pop_front(CB_X, 1);

        // 3. 2-stage 23-bit IEEE FP32 reduction via UnpackToDestFp32 + SFPU add_binary_tile!
        if (is_rl) {
            cb_wait_front(CB_ROW_G, 8);
            cb_reserve_back(CB_RSUM, 1);
            reconfig_data_format_srca(CB_ROW_G);
            pack_reconfig_data_format(CB_RSUM);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(CB_ROW_G);
            copy_tile(CB_ROW_G, 0, 0);
            for (uint32_t i = 1u; i < 8u; ++i) {
                copy_tile_to_dst_init_short(CB_ROW_G);
                copy_tile(CB_ROW_G, i, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_RSUM);
            tile_regs_release();
            cb_push_back(CB_RSUM, 1);
            cb_pop_front(CB_ROW_G, 8);
        }
        if (is_root) {
            cb_wait_front(CB_COL_G, 10);
            cb_reserve_back(CB_RSQRT_SRC, 1);
            reconfig_data_format_srca(CB_COL_G);
            pack_reconfig_data_format(CB_RSQRT_SRC);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(CB_COL_G);
            copy_tile(CB_COL_G, 0, 0);
            for (uint32_t i = 1u; i < 10u; ++i) {
                copy_tile_to_dst_init_short(CB_COL_G);
                copy_tile(CB_COL_G, i, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_H_BITS);
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_RSQRT_SRC);
            tile_regs_release();
            cb_push_back(CB_RSQRT_SRC, 1);
            cb_pop_front(CB_COL_G, 10);
        }

        // 4. Final 23-bit IEEE FP32 normalize via UnpackToDestFp32 + SFPU mul_binary_tile -> CB_OUT (bf16)
        cb_wait_front(CB_XNW, 1);
        cb_wait_front(CB_RSQRT, 1);
        cb_reserve_back(CB_OUT, 1);
        pack_reconfig_data_format(CB_OUT);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_XNW);
        copy_tile_to_dst_init_short(CB_XNW);
        copy_tile(CB_XNW, 0, 0);
        reconfig_data_format_srca(CB_RSQRT);
        copy_tile_to_dst_init_short(CB_RSQRT);
        copy_tile(CB_RSQRT, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1);
        cb_pop_front(CB_RSQRT, 1);
        cb_pop_front(CB_XNW, 1);
    }

    cb_pop_front(CB_NW, 1);
}
