// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_direct_blk4_sdpa_v2_compute.cpp: Wave 9D Exact Online FlashAttention + Tree Merge + Fused Sigmoid-Gate!
//   - All SFPU helpers marked FORCE_INLINE so GCC never outlines them and never clobbers matmul_init replay slots 16..31!
//   - Fused K_CHUNK_T==2 single-DEST Q@K^T+mask+rowmax+max_and_diff+sub+exp+alpha pass (zero cb_s round-trip!).
//   - Deferred cv.wait_front right before P@V (overlaps V fetch/unpack with Q@K^T+softmax!).
//   - Fused root finalization O_final = (O_prev * inv_l) * sigmoid(G) in FP32 DEST (eliminates attnpo completely!).
// Compile-time args: [SQ_T, K_CHUNK_T, SCALE_BITS]
// Runtime args: [p_id]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <uint32_t K_CHUNK_T>
FORCE_INLINE void rowmax_kchunk_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat m = sfpi::dst_reg[rb];
        sfpi::vFloat v = sfpi::dst_reg[rb + 1];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[8 + rb];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[9 + rb];
        v_if(v > m) { m = v; } v_endif;
        for (uint32_t kt = 1u; kt < K_CHUNK_T; kt++) {
            const int base = static_cast<int>(kt * 32u);
            v = sfpi::dst_reg[base + rb];
            v_if(v > m) { m = v; } v_endif;
            v = sfpi::dst_reg[base + rb + 1];
            v_if(v > m) { m = v; } v_endif;
            v = sfpi::dst_reg[base + 8 + rb];
            v_if(v > m) { m = v; } v_endif;
            v = sfpi::dst_reg[base + 9 + rb];
            v_if(v > m) { m = v; } v_endif;
        }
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
        sfpi::dst_reg[rb]     = m;
        sfpi::dst_reg[rb + 1] = m;
        sfpi::dst_reg[8 + rb] = m;
        sfpi::dst_reg[9 + rb] = m;
    }
}

template <uint32_t K_CHUNK_T>
FORCE_INLINE void rowsum_kchunk_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat s = (sfpi::vFloat(sfpi::dst_reg[rb]) + sfpi::vFloat(sfpi::dst_reg[rb + 1]))
                       + (sfpi::vFloat(sfpi::dst_reg[8 + rb]) + sfpi::vFloat(sfpi::dst_reg[9 + rb]));
        for (uint32_t kt = 1u; kt < K_CHUNK_T; kt++) {
            const int base = static_cast<int>(kt * 32u);
            s = s + ((sfpi::vFloat(sfpi::dst_reg[base + rb]) + sfpi::vFloat(sfpi::dst_reg[base + rb + 1]))
                  +  (sfpi::vFloat(sfpi::dst_reg[base + 8 + rb]) + sfpi::vFloat(sfpi::dst_reg[base + 9 + rb])));
        }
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

FORCE_INLINE void sdpa_max_sfpi(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat a = sfpi::dst_reg[in0 * dst_tile_size_sfpi];
        const sfpi::vFloat b = sfpi::dst_reg[in1 * dst_tile_size_sfpi];
        v_if(b > a) { a = b; } v_endif;
        sfpi::dst_reg[out * dst_tile_size_sfpi] = a;
        sfpi::dst_reg++;
    }
}

FORCE_INLINE void sdpa_max_and_diff_sfpi(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat m = sfpi::dst_reg[in0 * dst_tile_size_sfpi];
        const sfpi::vFloat mp = sfpi::dst_reg[in1 * dst_tile_size_sfpi];
        v_if(mp > m) { m = mp; } v_endif;
        sfpi::dst_reg[out * dst_tile_size_sfpi] = m;
        sfpi::dst_reg[in1 * dst_tile_size_sfpi] = mp - m;
        sfpi::dst_reg++;
    }
}

FORCE_INLINE void rowmax_kchunk2_to_dst2_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat m = sfpi::dst_reg[rb];
        sfpi::vFloat v = sfpi::dst_reg[rb + 1];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[8 + rb];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[9 + rb];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[32 + rb];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[32 + rb + 1];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[32 + 8 + rb];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[32 + 9 + rb];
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
        sfpi::dst_reg[64 + rb]     = m;
        sfpi::dst_reg[64 + rb + 1] = m;
        sfpi::dst_reg[64 + 8 + rb] = m;
        sfpi::dst_reg[64 + 9 + rb] = m;
    }
}

FORCE_INLINE void rowsum_kchunk2_to_dst3_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat s = (sfpi::vFloat(sfpi::dst_reg[rb]) + sfpi::vFloat(sfpi::dst_reg[rb + 1]))
                       + (sfpi::vFloat(sfpi::dst_reg[8 + rb]) + sfpi::vFloat(sfpi::dst_reg[9 + rb]));
        s = s + ((sfpi::vFloat(sfpi::dst_reg[32 + rb]) + sfpi::vFloat(sfpi::dst_reg[32 + rb + 1]))
              +  (sfpi::vFloat(sfpi::dst_reg[32 + 8 + rb]) + sfpi::vFloat(sfpi::dst_reg[32 + 9 + rb])));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(s));
        sfpi::vFloat t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        sfpi::dst_reg[96 + rb]     = s;
        sfpi::dst_reg[96 + rb + 1] = s;
        sfpi::dst_reg[96 + 8 + rb] = s;
        sfpi::dst_reg[96 + 9 + rb] = s;
    }
}

FORCE_INLINE void sdpa_sub_sfpi(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::dst_reg[out * dst_tile_size_sfpi] = sfpi::vFloat(sfpi::dst_reg[in0 * dst_tile_size_sfpi])
                                                - sfpi::vFloat(sfpi::dst_reg[in1 * dst_tile_size_sfpi]);
        sfpi::dst_reg++;
    }
}

#ifdef SDPA_V2_FAST
FORCE_INLINE void rowmax_kchunk4_to_dst4_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat m = sfpi::dst_reg[rb];
        sfpi::vFloat v = sfpi::dst_reg[rb + 1];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[8 + rb];
        v_if(v > m) { m = v; } v_endif;
        v = sfpi::dst_reg[9 + rb];
        v_if(v > m) { m = v; } v_endif;
#pragma GCC unroll 3
        for (int kt = 1; kt < 4; ++kt) {
            const int base = kt * 32;
            v = sfpi::dst_reg[base + rb];
            v_if(v > m) { m = v; } v_endif;
            v = sfpi::dst_reg[base + rb + 1];
            v_if(v > m) { m = v; } v_endif;
            v = sfpi::dst_reg[base + 8 + rb];
            v_if(v > m) { m = v; } v_endif;
            v = sfpi::dst_reg[base + 9 + rb];
            v_if(v > m) { m = v; } v_endif;
        }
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
        sfpi::dst_reg[128 + rb]     = m;
        sfpi::dst_reg[128 + rb + 1] = m;
        sfpi::dst_reg[128 + 8 + rb] = m;
        sfpi::dst_reg[128 + 9 + rb] = m;
    }
}

FORCE_INLINE void rowsum_kchunk4_to_dst6_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat s = (sfpi::vFloat(sfpi::dst_reg[rb]) + sfpi::vFloat(sfpi::dst_reg[rb + 1]))
                       + (sfpi::vFloat(sfpi::dst_reg[8 + rb]) + sfpi::vFloat(sfpi::dst_reg[9 + rb]));
#pragma GCC unroll 3
        for (int kt = 1; kt < 4; ++kt) {
            const int base = kt * 32;
            s = s + ((sfpi::vFloat(sfpi::dst_reg[base + rb]) + sfpi::vFloat(sfpi::dst_reg[base + rb + 1]))
                  +  (sfpi::vFloat(sfpi::dst_reg[base + 8 + rb]) + sfpi::vFloat(sfpi::dst_reg[base + 9 + rb])));
        }
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(s));
        sfpi::vFloat t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        sfpi::dst_reg[192 + rb]     = s;
        sfpi::dst_reg[192 + rb + 1] = s;
        sfpi::dst_reg[192 + 8 + rb] = s;
        sfpi::dst_reg[192 + 9 + rb] = s;
    }
}

FORCE_INLINE void sdpa_fma_sfpi(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t inout) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat acc = sfpi::dst_reg[inout * dst_tile_size_sfpi];
        sfpi::vFloat a   = sfpi::dst_reg[in0 * dst_tile_size_sfpi];
        sfpi::vFloat b   = sfpi::dst_reg[in1 * dst_tile_size_sfpi];
        sfpi::dst_reg[inout * dst_tile_size_sfpi] = acc + a * b;
        sfpi::dst_reg++;
    }
}
#endif

#ifdef SDPA_V2_OPT2
// Column-vector (VectorMode::C) max-and-diff: writes m to BOTH Face 0/2 and Face 1/3 (+8 regs)
// so downstream full-tile sdpa_sub_sfpi(VectorMode::RC) sees exact row-max on all 4 faces,
// while writing diff = mp - m to Face 0/2 only (2x fewer SFPU cycles!).
// Avoid sfpswap hazard on Blackhole A0; always use v_if/v_endif!
FORCE_INLINE void sdpa_max_and_diff_c_sfpi(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat m = sfpi::dst_reg[in0 * dst_tile_size_sfpi];
        const sfpi::vFloat mp = sfpi::dst_reg[in1 * dst_tile_size_sfpi];
        v_if(mp > m) { m = mp; } v_endif;
        sfpi::dst_reg[out * dst_tile_size_sfpi]     = m;
        sfpi::dst_reg[out * dst_tile_size_sfpi + 8] = m;
        sfpi::dst_reg[in1 * dst_tile_size_sfpi]     = mp - m;
        sfpi::dst_reg++;
    }
}
#endif

} // namespace ckernel::sfpu
#endif

namespace {
constexpr uint32_t cb_q     = 0u;
constexpr uint32_t cb_q_sc  = 1u;
constexpr uint32_t cb_k     = 2u;
constexpr uint32_t cb_v     = 3u;
constexpr uint32_t cb_mask  = 4u;
constexpr uint32_t cb_zero  = 5u;
constexpr uint32_t cb_ctl   = 6u;

constexpr uint32_t cb_s     = 16u;
constexpr uint32_t cb_p     = 17u;
constexpr uint32_t cb_m0    = 18u;
constexpr uint32_t cb_m1    = 19u;
constexpr uint32_t cb_l0    = 20u;
constexpr uint32_t cb_l1    = 21u;
constexpr uint32_t cb_lsum  = 22u;
constexpr uint32_t cb_alpha = 23u;
constexpr uint32_t cb_o0    = 24u;
constexpr uint32_t cb_o1    = 25u;
constexpr uint32_t cb_rx    = 26u;
constexpr uint32_t cb_tx    = 27u;

#ifdef SDPA_V2_EXP_APPROX
constexpr bool EXP_APPROX = true;
#else
constexpr bool EXP_APPROX = false;
#endif

FORCE_INLINE void ctl_pop_2words(CircularBuffer& cct, uint32_t& w0, uint32_t& w1) {
    cct.wait_front(1);
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        w0 = p[0];
        w1 = p[1];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, w0);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, w0);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, w1);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, w1);
    }));
    MATH(({
        w0 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        w1 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
    }));
    PACK(({
        w0 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        w1 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
    }));
    cct.pop_front(1);
}

#ifdef SDPA_V2_OPT2
template <uint32_t SQ_T>
FORCE_INLINE void ctl_pop_opt2(CircularBuffer& cct, uint32_t& w0, uint32_t& w1, uint32_t unm_bits[12]) {
    for (uint32_t i = 0u; i < 12u; ++i) unm_bits[i] = 0u;
    cct.wait_front(1);
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        w0 = p[0];
        w1 = p[1];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, w0);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, w0);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, w1);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, w1);
        uint32_t nw = (w0 * SQ_T + 31u) >> 5;
        if (nw > 12u) nw = 12u;
        for (uint32_t i = 0u; i < nw; ++i) {
            const uint32_t u = p[2u + i];
            unm_bits[i] = u;
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, u);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, u);
        }
    }));
    MATH(({
        w0 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        w1 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        uint32_t nw = (w0 * SQ_T + 31u) >> 5;
        if (nw > 12u) nw = 12u;
        for (uint32_t i = 0u; i < nw; ++i) {
            unm_bits[i] = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        }
    }));
    PACK(({
        w0 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        w1 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        uint32_t nw = (w0 * SQ_T + 31u) >> 5;
        if (nw > 12u) nw = 12u;
        for (uint32_t i = 0u; i < nw; ++i) {
            unm_bits[i] = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        }
    }));
    cct.pop_front(1);
}
#endif
} // namespace

void kernel_main() {
    constexpr uint32_t SQ_T       = get_compile_time_arg_val(0);
    constexpr uint32_t K_CHUNK_T  = get_compile_time_arg_val(1);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(2);
    const uint32_t p_id           = get_arg_val<uint32_t>(0);

    CircularBuffer cq(cb_q), cq_sc(cb_q_sc), ck(cb_k), cv(cb_v), cmask(cb_mask), czero(cb_zero), cctl(cb_ctl);
    CircularBuffer cs(cb_s), cp(cb_p), clsum(cb_lsum), calpha(cb_alpha), crx(cb_rx), ctx(cb_tx);

    compute_kernel_hw_startup(cb_k, cb_q_sc, cb_s);

    uint32_t ch_cnt = 0u, n_act_p = 0u;
#ifdef SDPA_V2_OPT2
    uint32_t unm_bits[12];
    ctl_pop_opt2<SQ_T>(cctl, ch_cnt, n_act_p, unm_bits);
    auto is_unmasked = [&](uint32_t ch, uint32_t qt) -> bool {
        const uint32_t bidx = ch * SQ_T + qt;
        return (bidx < 384u) && (((unm_bits[bidx >> 5] >> (bidx & 31u)) & 1u) != 0u);
    };
#else
    ctl_pop_2words(cctl, ch_cnt, n_act_p);
#endif
    if (ch_cnt == 0u) return;

    czero.wait_front(1);
    cq.wait_front(SQ_T * 8u);

    // Pre-scale Q_b ONCE: cb_q_sc = cb_q * scale
    cq_sc.reserve_back(SQ_T * 8u);
    reconfig_data_format(cb_q, cb_q);
    copy_tile_to_dst_init_short(cb_q);
    binop_with_scalar_tile_init();
    for (uint32_t t0 = 0u; t0 < SQ_T * 8u; t0 += 4u) {
        tile_regs_acquire();
        for (uint32_t i = 0u; i < 4u; ++i) copy_tile(cb_q, t0 + i, i);
        for (uint32_t i = 0u; i < 4u; ++i) mul_unary_tile(i, SCALE_BITS);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0u; i < 4u; ++i) pack_tile(i, cb_q_sc);
        tile_regs_release();
    }
    cq_sc.push_back(SQ_T * 8u);
    cq.pop_front(SQ_T * 8u);
    cq_sc.wait_front(SQ_T * 8u);

    uint32_t m_prev_id = cb_m0, m_cur_id = cb_m1;
    uint32_t l_prev_id = cb_l0, l_new_id = cb_l1;
    uint32_t o_prev_id = cb_o0, o_next_id = cb_o1;

#ifdef SDPA_V2_OPT2
    // Track SrcA format across unmasked-chunk skips and SQ_T==2 loop reorder (SrcB stays bf16 throughout).
    bool srca_is_bf8 = false;
    auto ensure_srca_bf8 = [&](uint32_t cb_bf8) {
        if (!srca_is_bf8) {
            reconfig_data_format_srca(cb_bf8);
            srca_is_bf8 = true;
        }
    };
    auto ensure_srca_bf16 = [&](uint32_t cb_bf16) {
        if (srca_is_bf8) {
            reconfig_data_format_srca(cb_bf16);
            srca_is_bf8 = false;
        }
    };
#endif

    // ===================== ONLINE FLASH ATTENTION LOOP =====================
    for (uint32_t ch = 0u; ch < ch_cnt; ++ch) {
        ck.wait_front(K_CHUNK_T * 8u);
#ifndef SDPA_V2_OPT2
        cmask.wait_front(SQ_T * K_CHUNK_T);
#endif

        CircularBuffer cm_prev(m_prev_id), cm_cur(m_cur_id);
        CircularBuffer cl_prev(l_prev_id), cl_new(l_new_id);
        CircularBuffer co_prev(o_prev_id), co_next(o_next_id);

        if (ch > 0u) {
            cm_prev.wait_front(SQ_T);
            cl_prev.wait_front(SQ_T);
            co_prev.wait_front(SQ_T * 8u);
        }

#if defined(SDPA_V2_FAST) && defined(SDPA_V2_OPT2)
        if constexpr (K_CHUNK_T == 4u) {
            // R2-2a OPT2 (K_CHUNK_T == 4, exact HiFi2):
            //   1) Loop-reordered SQ_T=2: run Q@K^T + softmax for ALL qt before cv.wait_front + P@V
            //      (halves Q@K <-> P@V LLK reconfigs & gives DM1 2x larger V DRAM overlap window!).
            //   2) Unmasked chunk fast-path: skips cb_mask wait/pop + reconfig + add_init + 4x add_tiles!
            //   3) VectorMode::C for sdpa_max_and_diff_c_sfpi, alpha exp_tile(5u), and sdpa_fma_sfpi!
            cp.reserve_back(SQ_T * 4u);
            cm_cur.reserve_back(SQ_T);
            if (ch > 0u) calpha.reserve_back(SQ_T);
            cl_new.reserve_back(SQ_T);

            for (uint32_t qt = 0u; qt < SQ_T; ++qt) {
                const bool unm = is_unmasked(ch, qt);
                if (!unm) cmask.wait_front(4u);

                tile_regs_acquire();
                ensure_srca_bf8(cb_k);
                matmul_init(cb_q_sc, cb_k, /*transpose=*/1);
                const uint32_t qb = qt * 8u;
                for (uint32_t kt = 0u; kt < 4u; ++kt) {
                    const uint32_t kb = kt * 8u;
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        matmul_tiles(cb_q_sc, cb_k, qb + d, kb + d, kt);
                    }
                }
                if (!unm) {
                    ensure_srca_bf16(cb_zero);
                    add_tiles_init(cb_zero, cb_mask, /*acc_to_dest=*/true);
                    add_tiles(cb_zero, cb_mask, 0u, 0u, 0u);
                    add_tiles(cb_zero, cb_mask, 0u, 1u, 1u);
                    add_tiles(cb_zero, cb_mask, 0u, 2u, 2u);
                    add_tiles(cb_zero, cb_mask, 0u, 3u, 3u);
                }
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowmax_kchunk4_to_dst4_sfpi, 0, VectorMode::C)));
                if (ch > 0u) {
                    ensure_srca_bf16(m_prev_id);
                    copy_tile_to_dst_init_short(m_prev_id);
                    copy_tile(m_prev_id, qt, 5u);
                    copy_tile(l_prev_id, qt, 7u);
                    add_binary_tile_init();
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_max_and_diff_c_sfpi, 4, 5, 4, VectorMode::C)));
                }
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 0, 4, 0, VectorMode::RC)));
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 1, 4, 1, VectorMode::RC)));
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 2, 4, 2, VectorMode::RC)));
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 3, 4, 3, VectorMode::RC)));
                exp_tile_init<EXP_APPROX, 0x3F800000, InputClamping::ClampToNegative>();
                exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(0u);
                exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(1u);
                exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(2u);
                exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(3u);
                if (ch > 0u) {
                    exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(5u, VectorMode::C);
                }
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_kchunk4_to_dst6_sfpi, 0, VectorMode::C)));
                if (ch > 0u) {
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_fma_sfpi, 7, 5, 6, VectorMode::C)));
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_p);
                pack_tile(1u, cb_p);
                pack_tile(2u, cb_p);
                pack_tile(3u, cb_p);
                pack_tile(4u, m_cur_id);
                if (ch > 0u) pack_tile(5u, cb_alpha);
                pack_tile(6u, l_new_id);
                tile_regs_release();
                if (!unm) cmask.pop_front(4u);
            }
            // Free cb_k immediately before P@V so DM0 can unpack next chunk's K in parallel!
            ck.pop_front(4u * 8u);
            cp.push_back(SQ_T * 4u);
            cm_cur.push_back(SQ_T);
            if (ch > 0u) {
                calpha.push_back(SQ_T);
                calpha.wait_front(SQ_T);
            }
            cl_new.push_back(SQ_T);
            cp.wait_front(SQ_T * 4u);

            // Phase 2: Wait for V ONCE, then P @ V for ALL qt!
            cv.wait_front(4u * 8u);
            co_next.reserve_back(SQ_T * 8u);
            if (ch == 0u) {
                ensure_srca_bf8(cb_v);
                matmul_init(cb_p, cb_v, /*transpose=*/0);
                for (uint32_t qt = 0u; qt < SQ_T; ++qt) {
                    const uint32_t pb = qt * 4u;
                    tile_regs_acquire();
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        for (uint32_t kt = 0u; kt < 4u; ++kt) {
                            matmul_tiles(cb_p, cb_v, pb + kt, kt * 8u + i, i);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0u; i < 8u; ++i) pack_tile(i, o_next_id);
                    tile_regs_release();
                }
            } else {
                for (uint32_t qt = 0u; qt < SQ_T; ++qt) {
                    const uint32_t pb = qt * 4u;
                    tile_regs_acquire();
                    ensure_srca_bf16(o_prev_id);
                    mul_bcast_cols_init_short(o_prev_id, cb_alpha);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        mul_tiles_bcast_cols(o_prev_id, cb_alpha, qt * 8u + i, qt, i);
                    }
                    ensure_srca_bf8(cb_v);
                    matmul_init(cb_p, cb_v, /*transpose=*/0);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        for (uint32_t kt = 0u; kt < 4u; ++kt) {
                            matmul_tiles(cb_p, cb_v, pb + kt, kt * 8u + i, i);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0u; i < 8u; ++i) pack_tile(i, o_next_id);
                    tile_regs_release();
                }
            }
            co_next.push_back(SQ_T * 8u);
            cp.pop_front(SQ_T * 4u);
            if (ch > 0u) calpha.pop_front(SQ_T);
            cv.pop_front(4u * 8u);
            if (ch > 0u) {
                cm_prev.pop_front(SQ_T);
                cl_prev.pop_front(SQ_T);
                co_prev.pop_front(SQ_T * 8u);
            }
            uint32_t tmp;
            tmp = m_prev_id; m_prev_id = m_cur_id; m_cur_id = tmp;
            tmp = l_prev_id; l_prev_id = l_new_id; l_new_id = tmp;
            tmp = o_prev_id; o_prev_id = o_next_id; o_next_id = tmp;
            continue;
        }
#endif

        for (uint32_t qt = 0u; qt < SQ_T; ++qt) {
#ifdef SDPA_V2_OPT2
            const bool unm = is_unmasked(ch, qt);
            if (!unm) cmask.wait_front(K_CHUNK_T);
#endif
#ifdef SDPA_V2_FAST
            if constexpr (K_CHUNK_T == 4u) {
                // FUSED Steps 1+2+3+4 in ONE 8-tile FP32 DEST pass (dst_full_sync_en=True, 100% HiFi2 exact)!
                // ZERO cb_s round-trip AND ZERO second DEST pass for l_new!
                cp.reserve_back(4);
                cm_cur.reserve_back(1);
                if (ch > 0u) calpha.reserve_back(1);
                cl_new.reserve_back(1);
                tile_regs_acquire();
                if (ch == 0u && qt == 0u) {
                    reconfig_data_format(cb_k, cb_q_sc);
                }
                matmul_init(cb_q_sc, cb_k, /*transpose=*/1);
                const uint32_t qb = qt * 8u;
                for (uint32_t kt = 0u; kt < 4u; ++kt) {
                    const uint32_t kb = kt * 8u;
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        matmul_tiles(cb_q_sc, cb_k, qb + d, kb + d, kt);
                    }
                }
                reconfig_data_format_srca(cb_zero);
                add_tiles_init(cb_zero, cb_mask, /*acc_to_dest=*/true);
                add_tiles(cb_zero, cb_mask, 0u, qt * 4u + 0u, 0u);
                add_tiles(cb_zero, cb_mask, 0u, qt * 4u + 1u, 1u);
                add_tiles(cb_zero, cb_mask, 0u, qt * 4u + 2u, 2u);
                add_tiles(cb_zero, cb_mask, 0u, qt * 4u + 3u, 3u);
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowmax_kchunk4_to_dst4_sfpi, 0, VectorMode::C)));
                if (ch > 0u) {
                    copy_tile_to_dst_init_short(m_prev_id);
                    copy_tile(m_prev_id, qt, 5u);
                    copy_tile(l_prev_id, qt, 7u);
                    add_binary_tile_init();
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_max_and_diff_sfpi, 4, 5, 4, VectorMode::RC)));
                }
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 0, 4, 0, VectorMode::RC)));
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 1, 4, 1, VectorMode::RC)));
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 2, 4, 2, VectorMode::RC)));
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 3, 4, 3, VectorMode::RC)));
                exp_tile_init<EXP_APPROX, 0x3F800000, InputClamping::ClampToNegative>();
                exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(0u);
                exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(1u);
                exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(2u);
                exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(3u);
                if (ch > 0u) {
                    exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(5u);
                }
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_kchunk4_to_dst6_sfpi, 0, VectorMode::C)));
                if (ch > 0u) {
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_fma_sfpi, 7, 5, 6, VectorMode::RC)));
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_p);
                pack_tile(1u, cb_p);
                pack_tile(2u, cb_p);
                pack_tile(3u, cb_p);
                pack_tile(4u, m_cur_id);
                if (ch > 0u) pack_tile(5u, cb_alpha);
                pack_tile(6u, l_new_id);
                tile_regs_release();
                cp.push_back(4);
                cm_cur.push_back(1);
                if (ch > 0u) {
                    calpha.push_back(1);
                    calpha.wait_front(1);
                }
                cl_new.push_back(1);
                cp.wait_front(4);
            } else
#endif
            if constexpr (K_CHUNK_T == 2u) {
                // FUSED Steps 1+2+3 (and Step 4 when ch==0) in ONE FP32 DEST pass — ZERO cb_s round-trip!
                cp.reserve_back(2);
                cm_cur.reserve_back(1);
                if (ch > 0u) calpha.reserve_back(1);
                else cl_new.reserve_back(1);
                tile_regs_acquire();
#ifdef SDPA_V2_OPT2
                ensure_srca_bf8(cb_k);
#else
                if (ch == 0u && qt == 0u) {
                    reconfig_data_format(cb_k, cb_q_sc);
                }
#endif
                matmul_init(cb_q_sc, cb_k, /*transpose=*/1);
                for (uint32_t kt = 0u; kt < 2u; ++kt) {
                    const uint32_t kb = kt * 8u;
                    const uint32_t qb = qt * 8u;
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        matmul_tiles(cb_q_sc, cb_k, qb + d, kb + d, kt);
                    }
                }
#ifdef SDPA_V2_OPT2
                if (!unm) {
                    ensure_srca_bf16(cb_zero);
                    add_tiles_init(cb_zero, cb_mask, /*acc_to_dest=*/true);
                    add_tiles(cb_zero, cb_mask, 0u, 0u, 0u);
                    add_tiles(cb_zero, cb_mask, 0u, 1u, 1u);
                }
#else
                reconfig_data_format_srca(cb_zero);
                add_tiles_init(cb_zero, cb_mask, /*acc_to_dest=*/true);
                add_tiles(cb_zero, cb_mask, 0u, qt * 2u + 0u, 0u);
                add_tiles(cb_zero, cb_mask, 0u, qt * 2u + 1u, 1u);
#endif
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowmax_kchunk2_to_dst2_sfpi, 0, VectorMode::C)));
                if (ch > 0u) {
#ifdef SDPA_V2_OPT2
                    ensure_srca_bf16(m_prev_id);
#endif
                    copy_tile_to_dst_init_short(m_prev_id);
                    copy_tile(m_prev_id, qt, 3u);
                    add_binary_tile_init();
#ifdef SDPA_V2_OPT2
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_max_and_diff_c_sfpi, 2, 3, 2, VectorMode::C)));
#else
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_max_and_diff_sfpi, 2, 3, 2, VectorMode::RC)));
#endif
                }
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 0, 2, 0, VectorMode::RC)));
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 1, 2, 1, VectorMode::RC)));
                exp_tile_init<EXP_APPROX, 0x3F800000, InputClamping::ClampToNegative>();
                exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(0u);
                exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(1u);
                if (ch > 0u) {
#ifdef SDPA_V2_OPT2
                    exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(3u, VectorMode::C);
#else
                    exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(3u);
#endif
                } else {
                    add_binary_tile_init();
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_kchunk2_to_dst3_sfpi, 0, VectorMode::C)));
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_p);
                pack_tile(1u, cb_p);
                pack_tile(2u, m_cur_id);
                if (ch > 0u) pack_tile(3u, cb_alpha);
                else pack_tile(3u, l_new_id);
                tile_regs_release();
#ifdef SDPA_V2_OPT2
                if (!unm) cmask.pop_front(2u);
#endif
                cp.push_back(2);
                cm_cur.push_back(1);
                if (ch > 0u) {
                    calpha.push_back(1);
                    calpha.wait_front(1);
                } else {
                    cl_new.push_back(1);
                }
                cp.wait_front(2);

                if (ch > 0u) {
                    cl_new.reserve_back(1);
                    copy_tile_to_dst_init_short(cb_p);
                    tile_regs_acquire();
                    copy_tile(cb_p, 0u, 0u);
                    copy_tile(cb_p, 1u, 1u);
                    add_binary_tile_init();
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_kchunk_sfpi<2u>, 0, VectorMode::C)));
                    mul_tiles_init(l_prev_id, cb_alpha);
                    mul_tiles(l_prev_id, cb_alpha, qt, 0u, 1u);
                    add_binary_tile_init();
                    add_binary_tile(0u, 1u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0u, l_new_id);
                    tile_regs_release();
                    cl_new.push_back(1);
                }
            } else {
                cs.reserve_back(K_CHUNK_T);
                tile_regs_acquire();
#ifdef SDPA_V2_OPT2
                ensure_srca_bf8(cb_k);
#else
                if (ch == 0u && qt == 0u) {
                    reconfig_data_format(cb_k, cb_q_sc);
                }
#endif
                matmul_init(cb_q_sc, cb_k, /*transpose=*/1);
                for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) {
                    const uint32_t kb = kt * 8u;
                    const uint32_t qb = qt * 8u;
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        matmul_tiles(cb_q_sc, cb_k, qb + d, kb + d, kt);
                    }
                }
#ifdef SDPA_V2_OPT2
                if (!unm) {
                    ensure_srca_bf16(cb_zero);
                    add_tiles_init(cb_zero, cb_mask, /*acc_to_dest=*/true);
                    for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) {
                        add_tiles(cb_zero, cb_mask, 0u, kt, kt);
                    }
                }
#else
                reconfig_data_format_srca(cb_zero);
                add_tiles_init(cb_zero, cb_mask, /*acc_to_dest=*/true);
                for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) {
                    add_tiles(cb_zero, cb_mask, 0u, qt * K_CHUNK_T + kt, kt);
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) pack_tile(kt, cb_s);
                tile_regs_release();
#ifdef SDPA_V2_OPT2
                if (!unm) cmask.pop_front(K_CHUNK_T);
#endif
                cs.push_back(K_CHUNK_T);
                cs.wait_front(K_CHUNK_T);

                cm_cur.reserve_back(1);
                if (ch > 0u) calpha.reserve_back(1);
#ifdef SDPA_V2_OPT2
                ensure_srca_bf16(cb_s);
#endif
                copy_tile_to_dst_init_short(cb_s);
                tile_regs_acquire();
                for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) copy_tile(cb_s, kt, kt);
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowmax_kchunk_sfpi<K_CHUNK_T>, 0, VectorMode::C)));
                if (ch > 0u) {
                    copy_tile_to_dst_init_short(m_prev_id);
                    copy_tile(m_prev_id, qt, 1u);
                    add_binary_tile_init();
#ifdef SDPA_V2_OPT2
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_max_and_diff_c_sfpi, 0, 1, 0, VectorMode::C)));
                    exp_tile_init<EXP_APPROX, 0x3F800000, InputClamping::ClampToNegative>();
                    exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(1u, VectorMode::C);
#else
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_max_and_diff_sfpi, 0, 1, 0, VectorMode::RC)));
                    exp_tile_init<EXP_APPROX, 0x3F800000, InputClamping::ClampToNegative>();
                    exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(1u);
#endif
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, m_cur_id);
                if (ch > 0u) pack_tile(1u, cb_alpha);
                tile_regs_release();
                cm_cur.push_back(1);
                cm_cur.wait_front(qt + 1u);
                if (ch > 0u) {
                    calpha.push_back(1);
                    calpha.wait_front(1);
                }

                cp.reserve_back(K_CHUNK_T);
                sub_bcast_cols_init_short(cb_s, m_cur_id);
                exp_tile_init<EXP_APPROX, 0x3F800000, InputClamping::ClampToNegative>();
                tile_regs_acquire();
                for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) sub_tiles_bcast_cols(cb_s, m_cur_id, kt, qt, kt);
                for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) exp_tile<EXP_APPROX, false, InputClamping::ClampToNegative>(kt);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) pack_tile(kt, cb_p);
                tile_regs_release();
                cp.push_back(K_CHUNK_T);
                cs.pop_front(K_CHUNK_T);
                cp.wait_front(K_CHUNK_T);

                cl_new.reserve_back(1);
                copy_tile_to_dst_init_short(cb_p);
                tile_regs_acquire();
                for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) copy_tile(cb_p, kt, kt);
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_kchunk_sfpi<K_CHUNK_T>, 0, VectorMode::C)));
                if (ch > 0u) {
                    mul_tiles_init(l_prev_id, cb_alpha);
                    mul_tiles(l_prev_id, cb_alpha, qt, 0u, 1u);
                    add_binary_tile_init();
                    add_binary_tile(0u, 1u, 0u);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, l_new_id);
                tile_regs_release();
                cl_new.push_back(1);
            }

            // Deferred cv.wait_front right before P @ V (overlaps Steps 1-4 with V DRAM fetch/unpack!)
            if (qt == 0u) cv.wait_front(K_CHUNK_T * 8u);
            co_next.reserve_back(8);
#ifdef SDPA_V2_FAST
            if constexpr (K_CHUNK_T == 4u) {
                // Single 8-tile FP32 DEST pass for all 8 D-tiles (halves LLK reconfigs again!)
                if (ch == 0u) {
                    reconfig_data_format_srca(cb_v);
                    matmul_init(cb_p, cb_v, /*transpose=*/0);
                    tile_regs_acquire();
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        for (uint32_t kt = 0u; kt < 4u; ++kt) {
                            matmul_tiles(cb_p, cb_v, kt, kt * 8u + i, i);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0u; i < 8u; ++i) pack_tile(i, o_next_id);
                    tile_regs_release();
                } else {
                    tile_regs_acquire();
                    mul_bcast_cols_init_short(o_prev_id, cb_alpha);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        mul_tiles_bcast_cols(o_prev_id, cb_alpha, qt * 8u + i, 0u, i);
                    }
                    reconfig_data_format_srca(cb_v);
                    matmul_init(cb_p, cb_v, /*transpose=*/0);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        for (uint32_t kt = 0u; kt < 4u; ++kt) {
                            matmul_tiles(cb_p, cb_v, kt, kt * 8u + i, i);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0u; i < 8u; ++i) pack_tile(i, o_next_id);
                    tile_regs_release();
                }
            } else
#endif
            if (ch == 0u) {
#ifdef SDPA_V2_OPT2
                ensure_srca_bf8(cb_v);
#else
                reconfig_data_format_srca(cb_v);
#endif
                matmul_init(cb_p, cb_v, /*transpose=*/0);
                for (uint32_t d0 = 0u; d0 < 8u; d0 += 4u) {
                    tile_regs_acquire();
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) {
                            matmul_tiles(cb_p, cb_v, kt, kt * 8u + d0 + i, i);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0u; i < 4u; ++i) pack_tile(i, o_next_id);
                    tile_regs_release();
                }
            } else {
                for (uint32_t d0 = 0u; d0 < 8u; d0 += 4u) {
                    tile_regs_acquire();
#ifdef SDPA_V2_OPT2
                    ensure_srca_bf16(o_prev_id);
#else
                    if (d0 > 0u) reconfig_data_format_srca(o_prev_id);
#endif
                    mul_bcast_cols_init_short(o_prev_id, cb_alpha);
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        mul_tiles_bcast_cols(o_prev_id, cb_alpha, qt * 8u + d0 + i, 0u, i);
                    }
#ifdef SDPA_V2_OPT2
                    ensure_srca_bf8(cb_v);
#else
                    reconfig_data_format_srca(cb_v);
#endif
                    matmul_init(cb_p, cb_v, /*transpose=*/0);
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        for (uint32_t kt = 0u; kt < K_CHUNK_T; ++kt) {
                            matmul_tiles(cb_p, cb_v, kt, kt * 8u + d0 + i, i);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0u; i < 4u; ++i) pack_tile(i, o_next_id);
                    tile_regs_release();
                }
            }
            co_next.push_back(8);
            cp.pop_front(K_CHUNK_T);
            if (ch > 0u) calpha.pop_front(1);
        }

        ck.pop_front(K_CHUNK_T * 8u);
#ifndef SDPA_V2_OPT2
        cmask.pop_front(SQ_T * K_CHUNK_T);
#endif
        cv.pop_front(K_CHUNK_T * 8u);
        if (ch > 0u) {
            cm_prev.pop_front(SQ_T);
            cl_prev.pop_front(SQ_T);
            co_prev.pop_front(SQ_T * 8u);
        }
        uint32_t tmp;
        tmp = m_prev_id; m_prev_id = m_cur_id; m_cur_id = tmp;
        tmp = l_prev_id; l_prev_id = l_new_id; l_new_id = tmp;
        tmp = o_prev_id; o_prev_id = o_next_id; o_next_id = tmp;
    }

    // ===================== BINARY TREE REDUCTION =====================
    for (uint32_t rnd = 0u; (1u << rnd) < n_act_p; ++rnd) {
        const uint32_t stride = 1u << rnd;
        if ((p_id & (2u * stride - 1u)) == 0u) {
            const uint32_t child = p_id + stride;
            if (child < n_act_p) {
                crx.wait_front(SQ_T * 10u);
                CircularBuffer cm_prev(m_prev_id), cm_cur(m_cur_id);
                CircularBuffer cl_prev(l_prev_id), cl_new(l_new_id);
                CircularBuffer co_prev(o_prev_id), co_next(o_next_id);
                cm_prev.wait_front(SQ_T);
                cl_prev.wait_front(SQ_T);
                co_prev.wait_front(SQ_T * 8u);

                for (uint32_t qt = 0u; qt < SQ_T; ++qt) {
                    cm_cur.reserve_back(1);
                    reconfig_data_format(m_prev_id, cb_rx);
                    copy_tile_to_dst_init_short(m_prev_id);
                    tile_regs_acquire();
                    copy_tile(m_prev_id, qt, 0u);
                    copy_tile(cb_rx, qt, 1u);
                    add_binary_tile_init();
#ifdef SDPA_V2_OPT2
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_max_sfpi, 0, 1, 0, VectorMode::C)));
#else
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_max_sfpi, 0, 1, 0, VectorMode::RC)));
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0u, m_cur_id);
                    tile_regs_release();
                    cm_cur.push_back(1);
                    cm_cur.wait_front(qt + 1u);

                    calpha.reserve_back(1);
                    clsum.reserve_back(1);
                    reconfig_data_format(m_prev_id, m_cur_id);
                    sub_tiles_init(m_prev_id, m_cur_id);
                    exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
                    tile_regs_acquire();
                    sub_tiles(m_prev_id, m_cur_id, qt, qt, 0u);
                    sub_tiles(cb_rx, m_cur_id, qt, qt, 1u);
#ifdef SDPA_V2_OPT2
                    exp_tile<false, false, InputClamping::ClampToNegative>(0u, VectorMode::C);
                    exp_tile<false, false, InputClamping::ClampToNegative>(1u, VectorMode::C);
#else
                    exp_tile<false, false, InputClamping::ClampToNegative>(0u);
                    exp_tile<false, false, InputClamping::ClampToNegative>(1u);
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0u, cb_alpha);
                    pack_tile(1u, cb_lsum);
                    tile_regs_release();
                    calpha.push_back(1);
                    clsum.push_back(1);
                    calpha.wait_front(1);
                    clsum.wait_front(1);

                    cl_new.reserve_back(1);
                    reconfig_data_format(l_prev_id, cb_alpha);
                    mul_tiles_init(l_prev_id, cb_alpha);
                    tile_regs_acquire();
                    mul_tiles(l_prev_id, cb_alpha, qt, 0u, 0u);
                    mul_tiles(cb_rx, cb_lsum, SQ_T + qt, 0u, 1u);
                    add_binary_tile_init();
                    add_binary_tile(0u, 1u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0u, l_new_id);
                    tile_regs_release();
                    cl_new.push_back(1);

                    co_next.reserve_back(8);
                    reconfig_data_format(o_prev_id, cb_alpha);
                    mul_bcast_cols_init_short(o_prev_id, cb_alpha);
                    for (uint32_t d0 = 0u; d0 < 8u; d0 += 2u) {
                        tile_regs_acquire();
                        mul_tiles_bcast_cols(o_prev_id, cb_alpha, qt * 8u + d0 + 0u, 0u, 0u);
                        mul_tiles_bcast_cols(o_prev_id, cb_alpha, qt * 8u + d0 + 1u, 0u, 1u);
                        mul_tiles_bcast_cols(cb_rx, cb_lsum, 2u * SQ_T + qt * 8u + d0 + 0u, 0u, 2u);
                        mul_tiles_bcast_cols(cb_rx, cb_lsum, 2u * SQ_T + qt * 8u + d0 + 1u, 0u, 3u);
                        add_binary_tile_init();
                        add_binary_tile(0u, 2u, 0u);
                        add_binary_tile(1u, 3u, 1u);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile(0u, o_next_id);
                        pack_tile(1u, o_next_id);
                        tile_regs_release();
                    }
                    co_next.push_back(8);
                    calpha.pop_front(1);
                    clsum.pop_front(1);
                }

                crx.pop_front(SQ_T * 10u);
                cm_prev.pop_front(SQ_T);
                cl_prev.pop_front(SQ_T);
                co_prev.pop_front(SQ_T * 8u);
                uint32_t tmp;
                tmp = m_prev_id; m_prev_id = m_cur_id; m_cur_id = tmp;
                tmp = l_prev_id; l_prev_id = l_new_id; l_new_id = tmp;
                tmp = o_prev_id; o_prev_id = o_next_id; o_next_id = tmp;
            }
        } else if ((p_id & (stride - 1u)) == 0u) {
            CircularBuffer cm_prev(m_prev_id), cl_prev(l_prev_id), co_prev(o_prev_id);
            cm_prev.wait_front(SQ_T);
            cl_prev.wait_front(SQ_T);
            co_prev.wait_front(SQ_T * 8u);
            ctx.reserve_back(SQ_T * 10u);
            reconfig_data_format(m_prev_id, m_prev_id);
            copy_tile_to_dst_init_short(m_prev_id);

            tile_regs_acquire();
            for (uint32_t qt = 0u; qt < SQ_T; ++qt) copy_tile(m_prev_id, qt, qt);
            for (uint32_t qt = 0u; qt < SQ_T; ++qt) copy_tile(l_prev_id, qt, SQ_T + qt);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0u; i < 2u * SQ_T; ++i) pack_tile(i, cb_tx);
            tile_regs_release();

            for (uint32_t t0 = 0u; t0 < SQ_T * 8u; t0 += 4u) {
                tile_regs_acquire();
                for (uint32_t i = 0u; i < 4u; ++i) copy_tile(o_prev_id, t0 + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0u; i < 4u; ++i) pack_tile(i, cb_tx);
                tile_regs_release();
            }
            ctx.push_back(SQ_T * 10u);

            cm_prev.pop_front(SQ_T);
            cl_prev.pop_front(SQ_T);
            co_prev.pop_front(SQ_T * 8u);
            cq_sc.pop_front(SQ_T * 8u);
            czero.pop_front(1);
            return;
        }
    }

    // ===================== ROOT FINALIZATION (p_id == 0): FUSED (O * inv_l) * sigmoid(G)! =====================
    CircularBuffer cm_prev(m_prev_id), cl_prev(l_prev_id), cl_inv(l_new_id), co_prev(o_prev_id);
    cm_prev.wait_front(SQ_T);
    cl_prev.wait_front(SQ_T);
    co_prev.wait_front(SQ_T * 8u);
    cq.wait_front(SQ_T * 8u); // holds gate G packed in exact [SQ_T, 8] layout!

    // inv_l = 1.0 / l_prev
    cl_inv.reserve_back(SQ_T);
    reconfig_data_format(l_prev_id, l_prev_id);
    copy_tile_to_dst_init_short(l_prev_id);
    recip_tile_init();
    tile_regs_acquire();
    for (uint32_t qt = 0u; qt < SQ_T; ++qt) copy_tile(l_prev_id, qt, qt);
    for (uint32_t qt = 0u; qt < SQ_T; ++qt) recip_tile(qt, VectorMode::C);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t qt = 0u; qt < SQ_T; ++qt) pack_tile(qt, l_new_id);
    tile_regs_release();
    cl_inv.push_back(SQ_T);
    cl_inv.wait_front(SQ_T);

    // O_final = (O_prev * inv_l) * sigmoid(G) -> cb_tx [SQ_T * 8] in FP32 DEST!
    ctx.reserve_back(SQ_T * 8u);
    reconfig_data_format(o_prev_id, l_new_id);
    for (uint32_t qt = 0u; qt < SQ_T; ++qt) {
#ifdef SDPA_V2_FAST
        if constexpr (K_CHUNK_T == 4u) {
            for (uint32_t d0 = 0u; d0 < 8u; d0 += 4u) {
                tile_regs_acquire();
                mul_bcast_cols_init_short(o_prev_id, l_new_id);
                for (uint32_t i = 0u; i < 4u; ++i) mul_tiles_bcast_cols(o_prev_id, l_new_id, qt * 8u + d0 + i, qt, i);
                copy_tile_to_dst_init_short(cb_q);
                for (uint32_t i = 0u; i < 4u; ++i) copy_tile(cb_q, qt * 8u + d0 + i, 4u + i);
                sigmoid_tile_init();
                for (uint32_t i = 0u; i < 4u; ++i) sigmoid_tile(4u + i);
                mul_binary_tile_init();
                for (uint32_t i = 0u; i < 4u; ++i) mul_binary_tile(i, 4u + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0u; i < 4u; ++i) pack_tile(i, cb_tx);
                tile_regs_release();
            }
        } else
#endif
        for (uint32_t d0 = 0u; d0 < 8u; d0 += 2u) {
            tile_regs_acquire();
            mul_bcast_cols_init_short(o_prev_id, l_new_id);
            mul_tiles_bcast_cols(o_prev_id, l_new_id, qt * 8u + d0 + 0u, qt, 0u);
            mul_tiles_bcast_cols(o_prev_id, l_new_id, qt * 8u + d0 + 1u, qt, 1u);
            copy_tile_to_dst_init_short(cb_q);
            copy_tile(cb_q, qt * 8u + d0 + 0u, 2u);
            copy_tile(cb_q, qt * 8u + d0 + 1u, 3u);
            sigmoid_tile_init();
            sigmoid_tile(2u);
            sigmoid_tile(3u);
            mul_binary_tile_init();
            mul_binary_tile(0u, 2u, 0u);
            mul_binary_tile(1u, 3u, 1u);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, cb_tx);
            pack_tile(1u, cb_tx);
            tile_regs_release();
        }
    }
    ctx.push_back(SQ_T * 8u);

    cq.pop_front(SQ_T * 8u);
    cm_prev.pop_front(SQ_T);
    cl_prev.pop_front(SQ_T);
    cl_inv.pop_front(SQ_T);
    co_prev.pop_front(SQ_T * 8u);
    cq_sc.pop_front(SQ_T * 8u);
    czero.pop_front(1);
}
