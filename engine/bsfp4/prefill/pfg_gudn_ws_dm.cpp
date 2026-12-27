// SPDX-License-Identifier: Apache-2.0
// pfg_gudn_ws_dm.cpp: Fused 1-Kernel 110-Core Work-Stealing GU+DN Native BF4/BF8 MoE Decode.
// Fuses pfg_gu_bf_ws2 + pfg_dn_bf_pk into ONE generic_op:
//   - mid_e stays 100% in L1 (cb_mid, ZERO DRAM write/read of intermediate mid!)
//   - 1-job lookahead work-stealing on ROLE 0: steals j_next immediately so ROLE 1
//     pre-gathers x_rm(j_next) on NOC_1 while ROLE 0 streams w_gu(j_cur)/w_dn(j_cur) on NOC_0!
//   - Valid-row-only y_rm writes (PFG_DN_VALID_WR built-in) + dirty-row tracking on cb_rm!
//   - Optional PFG_COMPACT_Y (R2-1a): dense unpadded y_rm [C*K, H] in L1 (60/120 KiB/core)!
//   - Optional PFG_FUSE_URM (R2-1d): Phase 0 fused TILE->RM pack_untilize + L1 cb_xrm scatter!
//
// CTAs: [ROLE, KT_GU, NP, NT_DN, WTB_GU, PT_GU, WTB_DN, PT_DN, SW, PB, K_STEP, CMAX]
//       + acc(w_gu, w_dn, x_rm_or_xm, y_rm, cnt, gidx[, cxy if PFG_FUSE_URM])
// Common RTAs: [wgu_addr, wdn_addr, x_addr, y_addr, cnt_addr, gidx_addr, ctr_x, ctr_y
//               (, cxy_addr, MT, n_mrects, (rx0, ry0, rx1, ry1, nd) x 4 if PFG_FUSE_URM)]
// Per-core RTA: [me]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_wgu     = 0;
constexpr uint32_t cb_wdn     = 1;
constexpr uint32_t cb_wgu_1   = 4;
constexpr uint32_t cb_ctl     = 5;
constexpr uint32_t cb_tbl     = 6;
constexpr uint32_t cb_ctl_b   = 7;
constexpr uint32_t cb_wdn_1   = 8;
constexpr uint32_t cb_cnt     = 9;
constexpr uint32_t cb_out     = 16;
constexpr uint32_t cb_urm_in  = 17;
constexpr uint32_t cb_urm_out = 18;
constexpr uint32_t cb_xrm     = 19;
constexpr uint32_t cb_cxy     = 20;
constexpr uint32_t cb_rm      = 29;
constexpr uint32_t cb_gidx    = 30;

constexpr uint32_t SEM_WS       = 0;
constexpr uint32_t SEM_URM_DONE = 1;
constexpr uint32_t SEM_URM_GO   = 2;

FORCE_INLINE uint32_t atomic_fetch_add_u32(uint64_t ctr_noc_addr, uint32_t ret_l1_addr) {
    noc_fast_atomic_increment<noc_mode, true>(
        noc_index,
        write_at_cmd_buf,
        ctr_noc_addr,
        NOC_UNICAST_WRITE_VC,
        1 /*incr*/,
        31 /*wrap*/,
        false /*linked*/,
        false /*posted*/,
        ret_l1_addr);
    noc_async_atomic_barrier();
    invalidate_l1_cache();
    asm volatile("fence" ::: "memory");
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ret_l1_addr);
}

FORCE_INLINE void push_ctl_word(CircularBuffer& cb, uint32_t val) {
    cb.reserve_back(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr()) = val;
    asm volatile("fence" ::: "memory");
    cb.push_back(1);
}

FORCE_INLINE void push_ctl2(CircularBuffer& cb, uint32_t w0, uint32_t w1) {
    cb.reserve_back(1);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr());
    p[0] = w0;
    p[1] = w1;
    asm volatile("fence" ::: "memory");
    cb.push_back(1);
}

FORCE_INLINE void pop_ctl2(CircularBuffer& cb, uint32_t& w0, uint32_t& w1) {
    cb.wait_front(1);
    invalidate_l1_cache();
    asm volatile("fence" ::: "memory");
    const volatile tt_l1_ptr uint32_t* p = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb.get_read_ptr());
    w0 = p[0];
    w1 = p[1];
    cb.pop_front(1);
}

#ifdef PFG_FUSE_URM
template <uint32_t ROW_BYTES, uint32_t NC>
FORCE_INLINE void gather_rm_strip_l1(
    const volatile tt_l1_ptr uint32_t* cxy,
    uint32_t xrm_base,
    uint64_t zeros,
    volatile tt_l1_ptr uint32_t* ridx,
    uint32_t dst,
    uint32_t& dirty_mask
) {
    const uint32_t old_mask = dirty_mask;
    uint32_t new_mask = 0u;
    for (uint32_t row = 0; row < 32u; row++) {
        const uint32_t tok = ridx[row];
        if (tok != 0xFFFFFFFFu) {
            uint32_t dst_c = tok;
            uint32_t dst_s = 0u;
            while (dst_c >= NC) {
                dst_c -= NC;
                dst_s++;
            }
            const uint32_t xy = cxy[dst_c];
            noc_async_read(
                get_noc_addr(xy & 0xFFFFu, xy >> 16, xrm_base + dst_s * ROW_BYTES),
                dst + row * ROW_BYTES,
                ROW_BYTES
            );
            new_mask |= (1u << row);
        } else if ((old_mask >> row) & 1u) {
            for (uint32_t z = 0; z < ROW_BYTES; z += 512u) {
                const uint32_t len = (ROW_BYTES - z >= 512u) ? 512u : (ROW_BYTES - z);
                noc_async_read(zeros, dst + row * ROW_BYTES + z, len);
            }
        }
    }
    dirty_mask = new_mask;
}
#else
template <uint32_t ROW_BYTES, typename XAcc>
FORCE_INLINE void gather_rm_strip(
    const XAcc& xx,
    uint64_t zeros,
    volatile tt_l1_ptr uint32_t* ridx,
    uint32_t dst,
    uint32_t& dirty_mask
) {
    const uint32_t old_mask = dirty_mask;
    uint32_t new_mask = 0u;
    for (uint32_t row = 0; row < 32u; row++) {
        const uint32_t tok = ridx[row];
        if (tok != 0xFFFFFFFFu) {
            noc_async_read(xx.get_noc_addr(tok, 0), dst + row * ROW_BYTES, ROW_BYTES);
            new_mask |= (1u << row);
        } else if ((old_mask >> row) & 1u) {
            for (uint32_t z = 0; z < ROW_BYTES; z += 512u) {
                const uint32_t len = (ROW_BYTES - z >= 512u) ? 512u : (ROW_BYTES - z);
                noc_async_read(zeros, dst + row * ROW_BYTES + z, len);
            }
        }
    }
    dirty_mask = new_mask;
}
#endif

void kernel_main() {
    constexpr uint32_t ROLE   = get_compile_time_arg_val(0);
    constexpr uint32_t KT_GU  = get_compile_time_arg_val(1);   // 80 (H=2560) or 64 (H=2048)
    constexpr uint32_t NP     = get_compile_time_arg_val(2);   // 5 (I_loc=160) or 4 (I_loc=128) == KT_DN
    constexpr uint32_t NT_DN  = get_compile_time_arg_val(3);   // 80 or 64
    constexpr uint32_t WTB_GU = get_compile_time_arg_val(4);   // 576 (bf4) or 1088 (bf8)
    constexpr uint32_t PT_GU  = get_compile_time_arg_val(5);   // 8 (bf4) or 4 (bf8)
    constexpr uint32_t WTB_DN = get_compile_time_arg_val(6);   // 576 (bf4) or 1088 (bf8)
    constexpr uint32_t PT_DN  = get_compile_time_arg_val(7);   // 5 or 4 or 8
    constexpr uint32_t SW     = get_compile_time_arg_val(8);   // 16 (NSTRIPS_DN = 5) or 8
    constexpr uint32_t PB     = get_compile_time_arg_val(9);   // 8 or 4 (divides SW)
    constexpr uint32_t K_STEP = get_compile_time_arg_val(10);  // 16 (divides KT_GU, 2*K_STEP divisible by PT_GU)
    constexpr uint32_t CMAX   = get_compile_time_arg_val(11);  // 2 (1..4)

    constexpr uint32_t KT_DN          = NP;
    constexpr uint32_t PAIR_T         = 2u * KT_GU;
    constexpr uint32_t NPAGES_GU      = PAIR_T / PT_GU;
    constexpr uint32_t PAGE_BYTES_GU  = PT_GU * WTB_GU;
    constexpr uint32_t NK_CHUNKS      = KT_GU / K_STEP;
    constexpr uint32_t PG_STEP        = (2u * K_STEP) / PT_GU;
#ifdef PFG_2NOC_W
    constexpr uint32_t K_HALF         = K_STEP >> 1;
    constexpr uint32_t PG_HALF        = PG_STEP >> 1;
    constexpr uint32_t PB_HALF        = PB >> 1;
#endif

    constexpr uint32_t NPAGES_DN_COL  = KT_DN / PT_DN;
    constexpr uint32_t PAGE_BYTES_DN  = PT_DN * WTB_DN;
    constexpr uint32_t NSTRIPS_DN     = NT_DN / SW;
    constexpr uint32_t ROW_BYTES      = KT_GU * 64u;
    constexpr uint32_t STRIP_BYTES_DN = SW * 64u;

#ifndef PFG_E
#define PFG_E 512u
#endif
    constexpr uint32_t E  = PFG_E;
    constexpr uint32_t NC = PFG_NC;

    constexpr auto wgu_a  = TensorAccessorArgs<12>();
    constexpr auto wdn_a  = TensorAccessorArgs<wgu_a.next_compile_time_args_offset()>();
    constexpr auto x_a    = TensorAccessorArgs<wdn_a.next_compile_time_args_offset()>();
    constexpr auto y_a    = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto cnt_a  = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    constexpr auto gidx_a = TensorAccessorArgs<cnt_a.next_compile_time_args_offset()>();
#ifdef PFG_FUSE_URM
    constexpr auto cxy_a  = TensorAccessorArgs<gidx_a.next_compile_time_args_offset()>();
    constexpr uint32_t SW_URM          = 4u;
    constexpr uint32_t NSTRIPS_URM     = KT_GU / SW_URM;
    constexpr uint32_t STRIP_BYTES_URM = SW_URM * 64u;
    const uint32_t me        = get_arg_val<uint32_t>(0);
    const uint32_t MT_urm    = get_common_arg_val<uint32_t>(9);
    const uint32_t njobs_urm = MT_urm * NSTRIPS_URM;
    const uint32_t per_u     = njobs_urm / NC;
    const uint32_t rem_u     = njobs_urm - per_u * NC;
    const uint32_t nj_urm    = per_u + (me < rem_u ? 1u : 0u);
    const uint32_t j0_urm    = me * per_u + (me < rem_u ? me : rem_u);
    const uint32_t n_act_urm = (njobs_urm < NC) ? njobs_urm : NC;
#endif

    if constexpr (ROLE == 0) {
#ifdef PFG_FUSE_URM
        // Phase 0 (ROLE 0): Read SW_URM-tile strips of xm into cb_urm_in for TRISC pack_untilize
        if (nj_urm > 0u) {
#ifdef URM_IN_BF8
            constexpr uint32_t IN_TB = 1088u;
#else
            constexpr uint32_t IN_TB = 2048u;
#endif
            const auto xm_acc = TensorAccessor(x_a, get_common_arg_val<uint32_t>(2), IN_TB);
            CircularBuffer curm_in(cb_urm_in);
            for (uint32_t j = j0_urm; j < j0_urm + nj_urm; j++) {
                const uint32_t tr = j / NSTRIPS_URM;
                const uint32_t st = j - tr * NSTRIPS_URM;
                const uint32_t base = tr * KT_GU + st * SW_URM;
                curm_in.reserve_back(SW_URM);
                const uint32_t dst = curm_in.get_write_ptr();
                for (uint32_t d = 0; d < SW_URM; d++) {
                    noc_async_read(xm_acc.get_noc_addr(base + d), dst + d * IN_TB, IN_TB);
                }
                noc_async_read_barrier();
                curm_in.push_back(SW_URM);
            }
        }
#endif

        const auto cn = TensorAccessor(cnt_a, get_common_arg_val<uint32_t>(4), (E + 32u) * 4u);
        CircularBuffer csc(cb_cnt), ctb(cb_tbl);
        csc.reserve_back(1);
        ctb.reserve_back(1);
        uint32_t* cnt = reinterpret_cast<uint32_t*>(csc.get_write_ptr());
        noc_async_read(cn.get_noc_addr(0), reinterpret_cast<uint32_t>(cnt), (E + 32u) * 4u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");

        const uint32_t tbl_base = ctb.get_write_ptr();
        const uint32_t ret_l1   = tbl_base;
        const uint32_t zero_l1  = tbl_base + 16u;
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1);
        zp[0] = 0u; zp[1] = 0u; zp[2] = 0u; zp[3] = 0u;
        uint32_t* jobs = reinterpret_cast<uint32_t*>(tbl_base + 64u);

        // Build LPT-sorted job table directly into jobs[]:
        //   w0 (mt): bits 0..11 a, 12..15 c, 16..21 last_nv, 22..31 e_loc
        //   w1 (y_base, only when PFG_COMPACT_Y): dense compact row offset compact_off + g0 * 32
        uint32_t bucket_cnt[CMAX + 1u];
        for (uint32_t k = 0; k <= CMAX; k++) bucket_cnt[k] = 0u;
        for (uint32_t e = 0; e < E; e++) {
            const uint32_t ce = cnt[e];
            if (ce == 0u) continue;
            const uint32_t ng = (ce + 31u) >> 5;
            for (uint32_t g0 = 0; g0 < ng; g0 += CMAX) {
                const uint32_t c = (ng - g0 < CMAX) ? (ng - g0) : CMAX;
                bucket_cnt[c]++;
            }
        }
        uint32_t bucket_off[CMAX + 1u];
        uint32_t nj = 0u;
        for (uint32_t k = CMAX; k >= 1u; k--) {
            bucket_off[k] = nj;
            nj += bucket_cnt[k];
        }
        uint32_t gs = 0u;
#ifdef PFG_COMPACT_Y
        uint32_t compact_off = 0u;
#endif
        for (uint32_t e = 0; e < E; e++) {
            const uint32_t ce = cnt[e];
            if (ce == 0u) continue;
            const uint32_t ng = (ce + 31u) >> 5;
            const uint32_t e_loc = e / PFG_EP_N;
            const uint32_t last_rows = ((ce - 1u) & 31u) + 1u;
            for (uint32_t g0 = 0; g0 < ng; g0 += CMAX) {
                const uint32_t c = (ng - g0 < CMAX) ? (ng - g0) : CMAX;
                const uint32_t a = gs + g0;
                const uint32_t nv = (g0 + c == ng) ? last_rows : 32u;
                const uint32_t mt = a | (c << 12) | (nv << 16) | (e_loc << 22);
                const uint32_t idx = bucket_off[c]++;
#ifdef PFG_COMPACT_Y
                jobs[2u * idx]      = mt;
                jobs[2u * idx + 1u] = compact_off + (g0 << 5);
#else
                jobs[idx] = mt;
#endif
            }
            gs += ng;
#ifdef PFG_COMPACT_Y
            compact_off += ce;
#endif
        }
        asm volatile("fence" ::: "memory");

        const uint32_t ctr_x  = get_common_arg_val<uint32_t>(6);
        const uint32_t ctr_y  = get_common_arg_val<uint32_t>(7);
        const uint32_t sem_l1 = get_semaphore(SEM_WS);
        const uint64_t ctr_addr = get_noc_addr(ctr_x, ctr_y, sem_l1);

        const auto ww_gu = TensorAccessor(wgu_a, get_common_arg_val<uint32_t>(0), PAGE_BYTES_GU);
        const auto ww_dn = TensorAccessor(wdn_a, get_common_arg_val<uint32_t>(1), PAGE_BYTES_DN);
        CircularBuffer cwgu(cb_wgu), cwdn(cb_wdn), cct(cb_ctl), ccb(cb_ctl_b);

        const uint32_t j0 = atomic_fetch_add_u32(ctr_addr, ret_l1);
        if (j0 >= nj) {
            push_ctl2(ccb, 0u, 0u);
            push_ctl_word(cct, 0u);
            if (j0 == nj + NC - 1u) {
                noc_async_write(zero_l1, ctr_addr, 16u);
                noc_async_write_barrier();
            }
        } else {
#ifdef PFG_COMPACT_Y
            uint32_t mt_cur = jobs[2u * j0];
            uint32_t yb_cur = jobs[2u * j0 + 1u];
#else
            uint32_t mt_cur = jobs[j0];
            uint32_t yb_cur = (mt_cur & 0xFFFu) << 5;
#endif
            push_ctl2(ccb, mt_cur, yb_cur);
            push_ctl_word(cct, mt_cur);

            while (true) {
                // 1-job lookahead: steal j_next NOW so ROLE 1 pre-gathers x_rm(j_next) during GU(j_cur)!
                const uint32_t j_next = atomic_fetch_add_u32(ctr_addr, ret_l1);
                uint32_t mt_next = 0u;
                uint32_t yb_next = 0u;
                if (j_next < nj) {
#ifdef PFG_COMPACT_Y
                    mt_next = jobs[2u * j_next];
                    yb_next = jobs[2u * j_next + 1u];
#else
                    mt_next = jobs[j_next];
                    yb_next = (mt_next & 0xFFFu) << 5;
#endif
                    push_ctl2(ccb, mt_next, yb_next);
                    push_ctl_word(cct, mt_next);
                } else {
                    push_ctl2(ccb, 0u, 0u);
                    push_ctl_word(cct, 0u);
                    if (j_next == nj + NC - 1u) {
                        noc_async_write(zero_l1, ctr_addr, 16u);
                        noc_async_write_barrier();
                    }
                }

                const uint32_t e_loc = (mt_cur >> 22) & 0x3FFu;

                // Stream GU weights: NP pairs x NK_CHUNKS
#ifdef PFG_2NOC_W
                for (uint32_t p = 0; p < NP; p++) {
                    const uint32_t pg_pair0 = (e_loc * NP + p) * NPAGES_GU;
                    for (uint32_t kch = 0; kch < NK_CHUNKS; kch++) {
                        cwgu.reserve_back(2u * K_HALF);
                        const uint32_t wp = cwgu.get_write_ptr();
                        const uint32_t pg0 = pg_pair0 + kch * PG_STEP;
                        for (uint32_t k = 0; k < PG_HALF; k++) {
                            noc_async_read(ww_gu.get_noc_addr(pg0 + k), wp + k * PAGE_BYTES_GU, PAGE_BYTES_GU);
                        }
                        noc_async_read_barrier();
                        cwgu.push_back(2u * K_HALF);
                    }
                }

                // Stream DN weights (first PB_HALF columns of each PB block on ROLE 0)
                for (uint32_t col0 = 0; col0 < NT_DN; col0 += PB) {
                    cwdn.reserve_back(PB_HALF * KT_DN);
                    const uint32_t wp = cwdn.get_write_ptr();
                    for (uint32_t b = 0; b < PB_HALF; b++) {
                        const uint32_t pg0 = (e_loc * NT_DN + col0 + b) * NPAGES_DN_COL;
                        const uint32_t dst = wp + b * KT_DN * WTB_DN;
                        for (uint32_t k = 0; k < NPAGES_DN_COL; k++) {
                            noc_async_read(ww_dn.get_noc_addr(pg0 + k), dst + k * PAGE_BYTES_DN, PAGE_BYTES_DN);
                        }
                    }
                    noc_async_read_barrier();
                    cwdn.push_back(PB_HALF * KT_DN);
                }
#else
                for (uint32_t p = 0; p < NP; p++) {
                    const uint32_t pg_pair0 = (e_loc * NP + p) * NPAGES_GU;
                    for (uint32_t kch = 0; kch < NK_CHUNKS; kch++) {
                        cwgu.reserve_back(2u * K_STEP);
                        const uint32_t wp = cwgu.get_write_ptr();
                        const uint32_t pg0 = pg_pair0 + kch * PG_STEP;
                        for (uint32_t k = 0; k < PG_STEP; k++) {
                            noc_async_read(ww_gu.get_noc_addr(pg0 + k), wp + k * PAGE_BYTES_GU, PAGE_BYTES_GU);
                        }
                        noc_async_read_barrier();
                        cwgu.push_back(2u * K_STEP);
                    }
                }

                // Stream DN weights: NT_DN columns in PB-column bursts
                for (uint32_t col0 = 0; col0 < NT_DN; col0 += PB) {
                    cwdn.reserve_back(PB * KT_DN);
                    const uint32_t wp = cwdn.get_write_ptr();
                    for (uint32_t b = 0; b < PB; b++) {
                        const uint32_t pg0 = (e_loc * NT_DN + col0 + b) * NPAGES_DN_COL;
                        const uint32_t dst = wp + b * KT_DN * WTB_DN;
                        for (uint32_t k = 0; k < NPAGES_DN_COL; k++) {
                            noc_async_read(ww_dn.get_noc_addr(pg0 + k), dst + k * PAGE_BYTES_DN, PAGE_BYTES_DN);
                        }
                    }
                    noc_async_read_barrier();
                    cwdn.push_back(PB * KT_DN);
                }
#endif

                if (mt_next == 0u) break;
                mt_cur = mt_next;
            }
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);
    } else {
        const auto yy = TensorAccessor(y_a, get_common_arg_val<uint32_t>(3), ROW_BYTES);
        const auto gi = TensorAccessor(gidx_a, get_common_arg_val<uint32_t>(5), 128u);
        CircularBuffer ccb(cb_ctl_b), co(cb_out), crm(cb_rm), cgi(cb_gidx);
#ifdef PFG_2NOC_W
        const auto ww_gu = TensorAccessor(wgu_a, get_common_arg_val<uint32_t>(0), PAGE_BYTES_GU);
        const auto ww_dn = TensorAccessor(wdn_a, get_common_arg_val<uint32_t>(1), PAGE_BYTES_DN);
        CircularBuffer cwgu1(cb_wgu_1), cwdn1(cb_wdn_1);
#endif

#ifdef PFG_FUSE_URM
        // Phase 0 (ROLE 1): Load cxy LUT -> scatter pack_untilize strips into (tok % NC) cb_xrm -> Core-0 sync!
        CircularBuffer ccxy(cb_cxy), cxrm(cb_xrm), curm_out(cb_urm_out);
        ccxy.reserve_back(1);
        const uint32_t cxy_l1 = ccxy.get_write_ptr();
        const uint32_t xrm_base = cxrm.get_write_ptr();
        {
            const auto cxy_acc = TensorAccessor(cxy_a, get_common_arg_val<uint32_t>(8), 512u);
            noc_async_read(cxy_acc.get_noc_addr(0), cxy_l1, 512u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");
        }
        const volatile tt_l1_ptr uint32_t* cxy = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cxy_l1);

        if (nj_urm > 0u) {
            for (uint32_t j = j0_urm; j < j0_urm + nj_urm; j++) {
                const uint32_t tr = j / NSTRIPS_URM;
                const uint32_t st = j - tr * NSTRIPS_URM;
                const uint32_t col_off = st * STRIP_BYTES_URM;
                const uint32_t r0 = tr * 32u;
                curm_out.wait_front(SW_URM);
                const uint32_t src = curm_out.get_read_ptr();
                for (uint32_t r = 0; r < 32u; r++) {
                    const uint32_t tok = r0 + r;
                    uint32_t dst_c = tok;
                    uint32_t dst_s = 0u;
                    while (dst_c >= NC) {
                        dst_c -= NC;
                        dst_s++;
                    }
                    const uint32_t xy = cxy[dst_c];
                    noc_async_write(
                        src + r * STRIP_BYTES_URM,
                        get_noc_addr(xy & 0xFFFFu, xy >> 16, xrm_base + dst_s * ROW_BYTES + col_off),
                        STRIP_BYTES_URM
                    );
                }
                noc_async_writes_flushed();
                curm_out.pop_front(SW_URM);
            }
            noc_async_write_barrier();
        }

        const uint32_t ctr_x = get_common_arg_val<uint32_t>(6);
        const uint32_t ctr_y = get_common_arg_val<uint32_t>(7);
        if (me == 0u) {
            if (n_act_urm > 1u) {
                volatile tt_l1_ptr uint32_t* sdone = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_URM_DONE));
                noc_semaphore_wait(sdone, n_act_urm - 1u);
                noc_semaphore_set(sdone, 0);
            }
            const uint32_t go_val_l1 = cxy_l1 + 480u;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_val_l1) = 1u;
            asm volatile("fence" ::: "memory");
            const uint32_t sem_go = get_semaphore(SEM_URM_GO);
            const uint32_t n_mrects = get_common_arg_val<uint32_t>(10);
            for (uint32_t ri = 0; ri < n_mrects; ri++) {
                const uint32_t b   = 11u + ri * 5u;
                const uint32_t rx0 = get_common_arg_val<uint32_t>(b + 0u);
                const uint32_t ry0 = get_common_arg_val<uint32_t>(b + 1u);
                const uint32_t rx1 = get_common_arg_val<uint32_t>(b + 2u);
                const uint32_t ry1 = get_common_arg_val<uint32_t>(b + 3u);
                const uint32_t nd  = get_common_arg_val<uint32_t>(b + 4u);
                const uint32_t sx0 = (noc_index == 0) ? rx0 : rx1;
                const uint32_t sy0 = (noc_index == 0) ? ry0 : ry1;
                const uint32_t sx1 = (noc_index == 0) ? rx1 : rx0;
                const uint32_t sy1 = (noc_index == 0) ? ry1 : ry0;
                noc_semaphore_set_multicast(go_val_l1, get_noc_multicast_addr(sx0, sy0, sx1, sy1, sem_go), nd, false);
            }
            noc_async_write_barrier();
        } else {
            if (nj_urm > 0u) {
                noc_semaphore_inc(get_noc_addr(ctr_x, ctr_y, get_semaphore(SEM_URM_DONE)), 1);
                noc_async_atomic_barrier();
            }
            volatile tt_l1_ptr uint32_t* sgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_URM_GO));
            noc_semaphore_wait(sgo, 1u);
            noc_semaphore_set(sgo, 0);
        }
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
#else
        const auto xx = TensorAccessor(x_a, get_common_arg_val<uint32_t>(2), ROW_BYTES);
#endif

        cgi.reserve_back(2u * CMAX);
        const uint32_t gi_base = cgi.get_write_ptr();
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        uint32_t dirty_mask = 0xFFFFFFFFu;
        uint32_t cur_gi_buf = 0u;

        uint32_t mt_cur = 0u, yb_cur = 0u;
        pop_ctl2(ccb, mt_cur, yb_cur);
        if (mt_cur != 0u) {
            const uint32_t a0 = mt_cur & 0xFFFu;
            const uint32_t c0 = (mt_cur >> 12) & 0xFu;
            const uint32_t gi_cur0 = gi_base + cur_gi_buf * (CMAX * 128u);
            for (uint32_t r = 0; r < c0; r++) {
                noc_async_read(gi.get_noc_addr(a0 + r), gi_cur0 + r * 128u, 128u);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");

            crm.reserve_back(KT_GU);
#ifdef PFG_FUSE_URM
            gather_rm_strip_l1<ROW_BYTES, NC>(cxy, xrm_base, zeros, reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gi_cur0), crm.get_write_ptr(), dirty_mask);
#else
            gather_rm_strip<ROW_BYTES>(xx, zeros, reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gi_cur0), crm.get_write_ptr(), dirty_mask);
#endif
            noc_async_read_barrier();
            crm.push_back(KT_GU);

            while (true) {
                const uint32_t c_cur  = (mt_cur >> 12) & 0xFu;
                const uint32_t nv_cur = (mt_cur >> 16) & 0x3Fu;
                const uint32_t gi_cur_addr = gi_base + cur_gi_buf * (CMAX * 128u);

                // If c_cur > 1, gather remaining M-tiles 1..c_cur-1 of current chunk
                for (uint32_t r = 1u; r < c_cur; r++) {
                    crm.reserve_back(KT_GU);
#ifdef PFG_FUSE_URM
                    gather_rm_strip_l1<ROW_BYTES, NC>(
                        cxy, xrm_base, zeros,
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gi_cur_addr + r * 128u),
                        crm.get_write_ptr(), dirty_mask
                    );
#else
                    gather_rm_strip<ROW_BYTES>(
                        xx, zeros,
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gi_cur_addr + r * 128u),
                        crm.get_write_ptr(), dirty_mask
                    );
#endif
                    noc_async_read_barrier();
                    crm.push_back(KT_GU);
                }

                // Pre-gather strip 0 of mt_next into cb_rm while TRISC runs GU(cur) and ROLE 0 streams w_gu(cur)!
                uint32_t mt_next = 0u, yb_next = 0u;
                pop_ctl2(ccb, mt_next, yb_next);
                const uint32_t next_gi_buf = cur_gi_buf ^ 1u;
                if (mt_next != 0u) {
                    const uint32_t a_nxt = mt_next & 0xFFFu;
                    const uint32_t c_nxt = (mt_next >> 12) & 0xFu;
                    const uint32_t gi_nxt_addr = gi_base + next_gi_buf * (CMAX * 128u);
                    for (uint32_t r = 0; r < c_nxt; r++) {
                        noc_async_read(gi.get_noc_addr(a_nxt + r), gi_nxt_addr + r * 128u, 128u);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    asm volatile("fence" ::: "memory");

                    crm.reserve_back(KT_GU);
#ifdef PFG_FUSE_URM
                    gather_rm_strip_l1<ROW_BYTES, NC>(
                        cxy, xrm_base, zeros,
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gi_nxt_addr),
                        crm.get_write_ptr(), dirty_mask
                    );
#else
                    gather_rm_strip<ROW_BYTES>(
                        xx, zeros,
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gi_nxt_addr),
                        crm.get_write_ptr(), dirty_mask
                    );
#endif
                    noc_async_read_barrier();
                    crm.push_back(KT_GU);
                }

                // Drain NSTRIPS_DN x c_cur untilized output strips to y_rm (valid rows ONLY!)
#ifdef PFG_2NOC_W
                // 2-NOC Dual-RISC weight streaming: stream ROLE 1's 50% of w_gu(cur) on opposite NOC!
                const uint32_t e_loc = (mt_cur >> 22) & 0x3FFu;
                for (uint32_t p = 0; p < NP; p++) {
                    const uint32_t pg_pair0 = (e_loc * NP + p) * NPAGES_GU;
                    for (uint32_t kch = 0; kch < NK_CHUNKS; kch++) {
                        cwgu1.reserve_back(2u * K_HALF);
                        const uint32_t wp = cwgu1.get_write_ptr();
                        const uint32_t pg0 = pg_pair0 + kch * PG_STEP + PG_HALF;
                        for (uint32_t k = 0; k < PG_HALF; k++) {
                            noc_async_read(ww_gu.get_noc_addr(pg0 + k), wp + k * PAGE_BYTES_GU, PAGE_BYTES_GU);
                        }
                        noc_async_read_barrier();
                        cwgu1.push_back(2u * K_HALF);
                    }
                }

                auto push_dn1_strip = [&](uint32_t st_idx) {
                    const uint32_t col_s0 = st_idx * SW;
                    for (uint32_t dp0 = 0; dp0 < SW; dp0 += PB) {
                        cwdn1.reserve_back(PB_HALF * KT_DN);
                        const uint32_t wp = cwdn1.get_write_ptr();
                        for (uint32_t b = 0; b < PB_HALF; b++) {
                            const uint32_t pg0 = (e_loc * NT_DN + col_s0 + dp0 + PB_HALF + b) * NPAGES_DN_COL;
                            const uint32_t dst = wp + b * KT_DN * WTB_DN;
                            for (uint32_t k = 0; k < NPAGES_DN_COL; k++) {
                                noc_async_read(ww_dn.get_noc_addr(pg0 + k), dst + k * PAGE_BYTES_DN, PAGE_BYTES_DN);
                            }
                        }
                        noc_async_read_barrier();
                        cwdn1.push_back(PB_HALF * KT_DN);
                    }
                };

                if constexpr (SW == PB) {
                    // 1-strip lookahead: push strip 0, then prefetch strip st+1 into double-buffered cb_wdn_1
                    // while TRISC computes strip st, then drain strip st to L1 y_rm!
                    push_dn1_strip(0u);
                    for (uint32_t st = 0; st < NSTRIPS_DN; st++) {
                        if (st + 1u < NSTRIPS_DN) {
                            push_dn1_strip(st + 1u);
                        }
                        const uint32_t col_off = st * STRIP_BYTES_DN;
                        for (uint32_t r = 0; r < c_cur; r++) {
                            co.wait_front(SW);
                            const uint32_t op = co.get_read_ptr();
                            const uint32_t base_row = yb_cur + (r << 5);
                            const uint32_t nrows = (r + 1u == c_cur) ? nv_cur : 32u;
                            for (uint32_t row = 0; row < nrows; row++) {
                                noc_async_write(op + row * STRIP_BYTES_DN, yy.get_noc_addr(base_row + row, col_off), STRIP_BYTES_DN);
                            }
                            noc_async_writes_flushed();
                            co.pop_front(SW);
                        }
                    }
                } else {
                    for (uint32_t st = 0; st < NSTRIPS_DN; st++) {
                        push_dn1_strip(st);
                        const uint32_t col_off = st * STRIP_BYTES_DN;
                        for (uint32_t r = 0; r < c_cur; r++) {
                            co.wait_front(SW);
                            const uint32_t op = co.get_read_ptr();
                            const uint32_t base_row = yb_cur + (r << 5);
                            const uint32_t nrows = (r + 1u == c_cur) ? nv_cur : 32u;
                            for (uint32_t row = 0; row < nrows; row++) {
                                noc_async_write(op + row * STRIP_BYTES_DN, yy.get_noc_addr(base_row + row, col_off), STRIP_BYTES_DN);
                            }
                            noc_async_writes_flushed();
                            co.pop_front(SW);
                        }
                    }
                }
#else
                for (uint32_t st = 0; st < NSTRIPS_DN; st++) {
                    const uint32_t col_off = st * STRIP_BYTES_DN;
                    for (uint32_t r = 0; r < c_cur; r++) {
                        co.wait_front(SW);
                        const uint32_t op = co.get_read_ptr();
                        const uint32_t base_row = yb_cur + (r << 5);
                        const uint32_t nrows = (r + 1u == c_cur) ? nv_cur : 32u;
                        for (uint32_t row = 0; row < nrows; row++) {
                            noc_async_write(op + row * STRIP_BYTES_DN, yy.get_noc_addr(base_row + row, col_off), STRIP_BYTES_DN);
                        }
                        noc_async_writes_flushed();
                        co.pop_front(SW);
                    }
                }
#endif

                if (mt_next == 0u) break;
                mt_cur = mt_next;
                yb_cur = yb_next;
                cur_gi_buf = next_gi_buf;
            }
            noc_async_write_barrier();
        }
    }
}
