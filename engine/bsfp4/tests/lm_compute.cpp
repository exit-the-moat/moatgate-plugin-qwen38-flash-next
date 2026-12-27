// bsfp4 probe: SFPLOADMACRO LUT variants on one forced-exponent Bfp4 tile
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#ifdef TRISC_MATH
#include "sfpi.h"
#ifdef TRISC_MATH
#ifndef Q4_SFPI_LUT16_COMPAT_DEFINED
#define Q4_SFPI_LUT16_COMPAT_DEFINED
namespace q4_sfpi_compat {
inline uint16_t f32_to_lut16(float v) {
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    uint32_t sgn = bits >> 31;
    int exp = (bits >> 23) & 0xff;
    uint32_t man = bits & ((1u << 23) - 1u);
    man += (1u << 12);
    if (man >> 23) {
        exp++;
        man = 0;
    }
    man >>= 13;
    exp -= 112;
    return static_cast<uint16_t>(
        (sgn << 15) | (exp < 0 ? 0x7c00u : (exp >= 31 ? 0x7bffu : ((static_cast<uint32_t>(exp) << 10) | man))));
}
inline sfpi::vUInt vlut16_pair(float a0, float a1) {
    uint32_t packed = static_cast<uint32_t>(f32_to_lut16(a0)) | (static_cast<uint32_t>(f32_to_lut16(a1)) << 16);
    return sfpi::vUInt(packed);
}
inline sfpi::vFloat lut16x6_retain(
    const sfpi::vFloat v,
    const sfpi::vUInt s01, const sfpi::vUInt i01,
    const sfpi::vUInt s23, const sfpi::vUInt i23,
    const sfpi::vUInt s45, const sfpi::vUInt i45) {
    return __builtin_rvtt_sfplutfp32_6r(
        s01.get(), s23.get(), s45.get(),
        i01.get(), i23.get(), i45.get(),
        v.get(), SFPLUTFP32_MOD0_FP16_6ENTRY_TABLE1 | SFPLUTFP32_MOD0_SGN_RETAIN);
}
}  // namespace q4_sfpi_compat
#endif
#endif

namespace ckernel::sfpu {
template <uint32_t MODE, uint32_t MADB, uint32_t STB, uint32_t MISC, uint32_t VD>
inline void lm() {
    if constexpr (MODE == 0) {
        sfpi::vUInt s01 = q4_sfpi_compat::vlut16_pair(1.0f, 1.0f), s23 = q4_sfpi_compat::vlut16_pair(1.0f, 1.0f), s45 = q4_sfpi_compat::vlut16_pair(2.0f, 4.0f);
        sfpi::vUInt i01 = q4_sfpi_compat::vlut16_pair(0.0f, 0.0f), i23 = q4_sfpi_compat::vlut16_pair(0.0f, 0.0f), i45 = q4_sfpi_compat::vlut16_pair(-2.0f, -8.0f);
        for (int s = 0; s < 32; s++) {
            sfpi::vFloat x = sfpi::dst_reg[s];
            sfpi::dst_reg[s] = q4_sfpi_compat::lut16x6_retain(x, s01, i01, s23, i23, s45, i45);
        }
        return;
    }
    TTI_SFPLUTFP32(12, 6);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (MADB << 8) | 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (STB << 8) | 0);
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPCONFIG(MISC, 8, 1);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    sfpi::l_reg[sfpi::LRegs::LReg0] = q4_sfpi_compat::vlut16_pair(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = q4_sfpi_compat::vlut16_pair(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = q4_sfpi_compat::vlut16_pair(2.0f, 4.0f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = q4_sfpi_compat::vlut16_pair(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = q4_sfpi_compat::vlut16_pair(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = q4_sfpi_compat::vlut16_pair(-2.0f, -8.0f);
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        TTI_SFPLOADMACRO((0 << 2) | (VD & 3), 0, ADDR_MOD_6, (VD >> 2));
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}
}  // namespace ckernel::sfpu
#endif
void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0), MADB = get_compile_time_arg_val(1), STB = get_compile_time_arg_val(2);
    constexpr uint32_t MISC = get_compile_time_arg_val(3), VD = get_compile_time_arg_val(4);
    compute_kernel_hw_startup(0, 16);
    copy_tile_to_dst_init_short(0);
    UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1)));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));
    abs_tile_init();
    CircularBuffer ci(0), co(16);
    ci.wait_front(1);
    co.reserve_back(1);
    tile_regs_acquire();
    copy_tile(0, 0, 0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::lm<MODE, MADB, STB, MISC, VD>, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    ci.pop_front(1);
    co.push_back(1);
}
