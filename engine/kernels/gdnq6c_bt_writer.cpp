// SPDX-License-Identifier: Apache-2.0
// gdnq6c_bt_writer.cpp: High-batch (B=1..64, R=8) 110-core CS=1 multi-item GDN verify writer
// with ZERO-soft-float direct-DMA 1-shot Rank-K Fused Lazy-Commit + hardware-NOC u[0..7] delta_cache write
// and opt-in Q4_GDN_VSPLIT=2|4 (default 1/OFF) V-column splitting (2x/4x less state DRAM traffic per core!).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_sn = 8, cb_scr = 10, cb_r2 = 11, cb_smm = 12;
constexpr uint32_t cb_state = 17, cb_u = 26, cb_c0 = 30;

void kernel_main() {
    constexpr uint32_t NV = get_compile_time_arg_val(0);
    constexpr uint32_t ACOL = get_compile_time_arg_val(1);
    constexpr uint32_t BCOL = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);      // 1, 2, 4, 8
    constexpr uint32_t X_NCOLS = get_compile_time_arg_val(4);
    constexpr uint32_t B = get_compile_time_arg_val(5);
    constexpr uint32_t N_GROUPS = get_compile_time_arg_val(6);
    constexpr uint32_t VSPLIT = get_compile_time_arg_val(7);  // 1, 2, or 4
    constexpr uint32_t NC = 4u / VSPLIT;                      // 4, 2, or 1
    constexpr uint32_t S_TILES = 4u * NC;                     // 16, 8, or 4
    constexpr uint32_t C0_TILES = 6u + NC;                    // 10, 8, or 7
    constexpr uint32_t C0_DTOT = 4u + NC;                     // 8, 6, or 5
    constexpr uint32_t C0_G = 5u + NC;                        // 9, 7, or 6
    constexpr uint32_t W_TOT = B * NV;

    constexpr auto reca = TensorAccessorArgs<8>();
    constexpr auto xa = TensorAccessorArgs<reca.next_compile_time_args_offset()>();
    constexpr auto daa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto dc0a = TensorAccessorArgs<daa.next_compile_time_args_offset()>();
    constexpr auto dc1a = TensorAccessorArgs<dc0a.next_compile_time_args_offset()>();
    constexpr auto metaa = TensorAccessorArgs<dc1a.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t grp = get_arg_val<uint32_t>(i++);
    const uint32_t vs = get_arg_val<uint32_t>(i++);
    const uint32_t rec_addr = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t da_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dc0_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dc1_addr = get_arg_val<uint32_t>(i++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(i++);
#ifdef GDN_BT_W4_VSPLIT
    const uint32_t w4_n_items = get_arg_val<uint32_t>(i++);
    const uint32_t w4_half    = get_arg_val<uint32_t>(i++);
    const uint32_t w4_item    = get_arg_val<uint32_t>(i++);
#endif
    const uint32_t v_start = vs * NC;

    constexpr uint32_t tb = 2048, tf = 4096;
    constexpr uint32_t DC_PAGE = 8256;
    constexpr uint32_t META_BYTES = 320;
    const auto rec_base = TensorAccessor(reca, rec_addr, tb);
    const auto xq = TensorAccessor(xa, x_addr, tb);
    const auto dat = TensorAccessor(daa, da_addr, NV * 4);
    const auto mt = TensorAccessor(metaa, meta_addr, META_BYTES);

    CircularBuffer cst(cb_state), cdt(cb_dtb), can(cb_aneg), scr(cb_scr), cav(cb_a), cbv(cb_b);
    CircularBuffer csm(cb_smm), cr2(cb_r2), cc0(cb_c0);

    // Fixed base pointers for exact-cycle CBs (sn = NT*4*NC tiles, u = NT*NC tiles, c0 = 6+NC tiles)
    const uint32_t sn_base = CircularBuffer(cb_sn).get_write_ptr();
    const uint32_t u_base  = CircularBuffer(cb_u).get_write_ptr();
    const uint32_t c0_base = cc0.get_write_ptr();

    // ---- ONE-TIME SETUP: read meta + dtb_aneg LUT + pre-zero all C0_TILES tiles of cb_c0 ----
    scr.reserve_back(4);
    const uint32_t pscr = scr.get_write_ptr();
    const uint32_t ps_u  = pscr;             // [0..4095]    4096 B u_out / k_in staging
    const uint32_t ps_dec = pscr + 4096u;    // [4096..4159]   64 B dec_in staging
    const uint32_t ps_ab = pscr + 4160u;     // [4160..5183] 1024 B a/b staging
    const uint32_t ps_mt = pscr + 5184u;     // [5184..5503]  320 B meta
    const uint32_t ps_da = pscr + 5504u;     // [5504..5631]  128 B dtb_aneg LUT

    noc_async_read(mt.get_noc_addr(0), ps_mt, META_BYTES);
    noc_async_read(dat.get_noc_addr(0), ps_da, NV * 4);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0; z < tf; z += 512) noc_async_read(zeros, c0_base + z, 512);
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t meta[65];
    uint32_t da_lut[32];
    const volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_mt);
    const volatile tt_l1_ptr uint32_t* dp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_da);
    for (uint32_t m = 0; m < B; m++) meta[m] = mp[m];
    const uint32_t pp = mp[64] & 1u;
    for (uint32_t h = 0; h < NV; h++) da_lut[h] = dp[h];

    const auto dc_in  = TensorAccessor(dc0a, pp ? dc1_addr : dc0_addr, DC_PAGE);
    const auto dc_out = TensorAccessor(dc1a, pp ? dc0_addr : dc1_addr, DC_PAGE);

    // Binary-double zero tile across cb_c0 ONCE (2*C0_TILES under GDN_BT_FAST, C0_TILES baseline)!
    {
        const uint64_t zc = get_noc_addr(c0_base);
        noc_async_read(zc, c0_base + 1 * tf, tf);
        noc_async_read_barrier();
        noc_async_read(zc, c0_base + 2 * tf, 2 * tf);
        noc_async_read_barrier();
#if defined(GDN_BT_FAST) && (!defined(GDN_BT_DUAL_NOC) || defined(GDN_BT_V2))
        noc_async_read(zc, c0_base + 4 * tf, 4 * tf);
        noc_async_read_barrier();
        constexpr uint32_t c_tot = 2u * C0_TILES;
        constexpr uint32_t c_hi = (c_tot - 8u >= 8u) ? 8u : (c_tot - 8u);
        noc_async_read(zc, c0_base + 8 * tf, c_hi * tf);
        if constexpr (c_tot > 16u) {
            noc_async_read_barrier();
            noc_async_read(zc, c0_base + 16 * tf, (c_tot - 16u) * tf);
        }
#else
        constexpr uint32_t c_mid = (C0_TILES - 4u >= 4u) ? 4u : (C0_TILES - 4u);
        noc_async_read(zc, c0_base + 4 * tf, c_mid * tf);
        if constexpr (C0_TILES > 8u) {
            noc_async_read_barrier();
            noc_async_read(zc, c0_base + 8 * tf, (C0_TILES - 8u) * tf);
        }
#endif
        noc_async_read_barrier();
    }

    // ---- MULTI-ITEM LOOP ----
#if defined(GDN_BT_DUAL_NOC) && !defined(GDN_BT_V2)
    // Dual-NoC Writer (NOC_1): base_rec READ moved to Reader (NOC_0)!
    // Writer only reads a/b + dc_in (8 KB) and streams S_0 -> base_rec (32 KB) + u -> dc_out (4 KB) writes on NOC_1!
    for (uint32_t item = grp; item < W_TOT; item += N_GROUPS) {
        const uint32_t b = item / NV;
        const uint32_t hv = item - b * NV;
        constexpr uint32_t B_PER_TILE = 32u / NT;
        const uint32_t rt = b / B_PER_TILE;
        const uint32_t row0 = (b % B_PER_TILE) * NT;
        const uint32_t x_t0 = rt * X_NCOLS;
        const uint32_t kp = meta[b];

        // ---- Step 1: Read NT rows of a & b -> unblock Compute Phase B1 ----
        cdt.reserve_back(1);
        can.reserve_back(1);
        cav.reserve_back(1);
        cbv.reserve_back(1);
        const uint32_t ca = ACOL + hv, cbb = BCOL + hv;
        const uint32_t row_base = (row0 >> 4) * 1024u + (row0 & 15u) * 32u;
        const uint32_t fa_off = row_base + ((ca % 32u) / 16u) * 512u;
        const uint32_t fb_off = row_base + ((cbb % 32u) / 16u) * 512u;
        noc_async_read(xq.get_noc_addr(x_t0 + ca / 32u, fa_off), ps_ab, NT * 32u);
        noc_async_read(xq.get_noc_addr(x_t0 + cbb / 32u, fb_off), ps_ab + 512u, NT * 32u);

        const uint32_t dtb_aneg = da_lut[hv];
        const uint32_t dtb16 = dtb_aneg & 0xFFFFu;
        const uint32_t aneg16 = dtb_aneg >> 16;
        const uint32_t dtb32 = dtb16 | (dtb16 << 16);
        const uint32_t aneg32 = aneg16 | (aneg16 << 16);
        volatile tt_l1_ptr uint32_t* pdt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cdt.get_write_ptr());
        volatile tt_l1_ptr uint32_t* pan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(can.get_write_ptr());
        for (uint32_t r = 0; r < NT; r++) {
            pdt[r * 8] = dtb32;
            pan[r * 8] = aneg32;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        volatile tt_l1_ptr uint16_t* sa = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps_ab);
        volatile tt_l1_ptr uint16_t* sb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps_ab + 512u);
        volatile tt_l1_ptr uint32_t* pa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cav.get_write_ptr());
        volatile tt_l1_ptr uint32_t* pb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbv.get_write_ptr());
        const uint32_t ao = ca % 16u, bo = cbb % 16u;
        for (uint32_t r = 0; r < NT; r++) {
            const uint32_t va = sa[r * 16 + ao];
            const uint32_t vb = sb[r * 16 + bo];
            pa[r * 8] = va | (va << 16);
            pb[r * 8] = vb | (vb << 16);
        }
        cdt.push_back(1);
        can.push_back(1);
        cav.push_back(1);
        cbv.push_back(1);

        // ---- Step 2: Flush prev item S_0(sn_base) & u(ps_u) from L1 -> read dc_in (8 KB) -> push cb_c0 ----
        cc0.reserve_back(C0_TILES);
        noc_async_writes_flushed();
        if (kp > 0) {
            const uint64_t dca = dc_in.get_noc_addr(item, 0);
            noc_async_read(dca, ps_u, 4096u);
            for (uint32_t c = 0; c < NC; c++) {
                const uint32_t u_off = 4096u + (v_start + c) * 1024u;
                noc_async_read(dca + u_off,        c0_base + (4u + c) * tf,          512u);
                noc_async_read(dca + u_off + 512u, c0_base + (4u + c) * tf + 1024u,  512u);
            }
            noc_async_read(dca + 8192u, ps_dec, 64u);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }

        volatile tt_l1_ptr float* d_dtot = reinterpret_cast<volatile tt_l1_ptr float*>(c0_base + C0_DTOT * tf);
        volatile tt_l1_ptr float* d_g    = reinterpret_cast<volatile tt_l1_ptr float*>(c0_base + C0_G * tf);
        if (kp > 0) {
            for (uint32_t ki = 0; ki < 4; ki++) {
                const volatile tt_l1_ptr uint32_t* kf0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_u + ki * 1024u);
                const volatile tt_l1_ptr uint32_t* kf1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_u + ki * 1024u + 512u);
                volatile tt_l1_ptr uint32_t* dk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c0_base + ki * tf);
                for (uint32_t r = 0; r < 16; r++) {
                    volatile tt_l1_ptr uint32_t* d0 = dk + r * 16u;
                    volatile tt_l1_ptr uint32_t* d2 = dk + 512u + r * 16u;
                    for (uint32_t j = 0; j < kp; j++) {
                        d0[j] = kf0[j * 16u + r];
                        d2[j] = kf1[j * 16u + r];
                    }
                    for (uint32_t j = kp; j < 8u; j++) {
                        d0[j] = 0u;
                        d2[j] = 0u;
                    }
                }
            }
            const volatile tt_l1_ptr float* dec_in = reinterpret_cast<const volatile tt_l1_ptr float*>(ps_dec);
            float prod = 1.0f;
            for (uint32_t j = kp; j < 8; j++) d_g[j * 16u] = 0.0f;
            for (int j = static_cast<int>(kp) - 1; j >= 0; j--) {
                d_g[static_cast<uint32_t>(j) * 16u] = prod;
                prod *= dec_in[j];
            }
            d_dtot[0] = prod;
        } else {
            for (uint32_t j = 0; j < 8; j++) d_g[j * 16u] = 0.0f;
            d_dtot[0] = 1.0f;
        }
        asm volatile("" ::: "memory");
        cc0.push_back(C0_TILES);

        // ---- Step 3a: C0 done -> async write S_0 -> base_rec on NOC_1 ----
        const uint32_t k_st = hv & 1u;
        const uint32_t j_st = (hv >> 1) & (NC - 1u);
        const uint32_t rec_t0 = item * 16u;
        cst.wait_front(1);
        cst.pop_front(1);
        if (kp > 0) {
            for (uint32_t ki = 0; ki < 4; ki++) {
                const uint32_t kk = ki ^ k_st;
                for (uint32_t j = 0; j < NC; j++) {
                    const uint32_t jj = j ^ j_st;
                    noc_async_write(sn_base + (kk * NC + jj) * tb,
                                    rec_base.get_noc_addr(rec_t0 + kk * 4 + v_start + jj), tb);
                }
            }
        }

        // ---- Step 3b: C1 done -> gather u -> async write dc_out on NOC_1 (no in-loop write barrier!) ----
        cst.wait_front(1);
        cst.pop_front(1);
        noc_async_read_one_packet_set_state(get_noc_addr(0), 64);
        for (uint32_t col = 0; col < NC; col++) {
            const uint32_t dst_f0 = ps_u + col * 1024u;
            const uint32_t dst_f1 = dst_f0 + 512u;
            for (uint32_t tk = 0; tk < NT; tk++) {
                const uint32_t ua = u_base + (tk * NC + col) * tf;
                noc_async_read_one_packet_with_state(ua,         dst_f0 + tk * 64u);
                noc_async_read_one_packet_with_state(ua + 1024u, dst_f1 + tk * 64u);
            }
            if constexpr (NT < 8u) {
                for (uint32_t tk = NT; tk < 8u; tk++) {
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, dst_f0 + tk * 64u);
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, dst_f1 + tk * 64u);
                }
            }
        }
        noc_async_read_barrier();
        noc_async_write(ps_u, dc_out.get_noc_addr(item, 4096u + v_start * 1024u), NC * 1024u);
    }
    noc_async_write_barrier();
#elif defined(GDN_BT_FAST)
    // Disjoint K_in / dec_in staging inside 16 KB cb_scr so prefetch never aliases Step 3b ps_u!
    const uint32_t ps_kin  = pscr + 6144u;    // [6144..10239]  4096 B k_in staging
    const uint32_t ps_dec2 = pscr + 10240u;   // [10240..10303]   64 B dec_in staging
    constexpr uint32_t B_PER_TILE = 32u / NT;

#ifdef GDN_BT_W4_VSPLIT
    auto w4_item_id = [&](uint32_t idx) -> uint32_t {
        return (w4_half < 2u && idx == w4_n_items - 1u) ? w4_item : (grp + idx * N_GROUPS);
    };
    auto w4_is_split = [&](uint32_t idx) -> bool {
        return (w4_half < 2u && idx == w4_n_items - 1u);
    };
#endif

    auto prefetch_inputs = [&](uint32_t it_id, bool split_ab, uint32_t nc_e, uint32_t vs_e) {
        const uint32_t b_  = it_id / NV;
        const uint32_t hv_ = it_id - b_ * NV;
        const uint32_t rt_ = b_ / B_PER_TILE;
        const uint32_t row0_ = (b_ % B_PER_TILE) * NT;
        const uint32_t xt0_ = rt_ * X_NCOLS;
        const uint32_t kp_  = meta[b_];

        cdt.reserve_back(1);
        can.reserve_back(1);
        cav.reserve_back(1);
        cbv.reserve_back(1);
        const uint32_t ca = ACOL + hv_, cbb = BCOL + hv_;
        const uint32_t row_base = (row0_ >> 4) * 1024u + (row0_ & 15u) * 32u;
        const uint32_t fa_off = row_base + ((ca % 32u) / 16u) * 512u;
        const uint32_t fb_off = row_base + ((cbb % 32u) / 16u) * 512u;
        noc_async_read(xq.get_noc_addr(xt0_ + ca / 32u, fa_off), ps_ab, NT * 32u);
        noc_async_read(xq.get_noc_addr(xt0_ + cbb / 32u, fb_off), ps_ab + 512u, NT * 32u);

        const uint32_t dtb_aneg = da_lut[hv_];
        const uint32_t dtb16 = dtb_aneg & 0xFFFFu;
        const uint32_t aneg16 = dtb_aneg >> 16;
        const uint32_t dtb32 = dtb16 | (dtb16 << 16);
        const uint32_t aneg32 = aneg16 | (aneg16 << 16);
        volatile tt_l1_ptr uint32_t* pdt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cdt.get_write_ptr());
        volatile tt_l1_ptr uint32_t* pan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(can.get_write_ptr());
        for (uint32_t r = 0; r < NT; r++) {
            pdt[r * 8] = dtb32;
            pan[r * 8] = aneg32;
        }

        const uint32_t ao = ca % 16u, bo = cbb % 16u;
        if (split_ab) {
            noc_async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr uint16_t* sa = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps_ab);
            volatile tt_l1_ptr uint16_t* sb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps_ab + 512u);
            volatile tt_l1_ptr uint32_t* pa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cav.get_write_ptr());
            volatile tt_l1_ptr uint32_t* pb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbv.get_write_ptr());
            for (uint32_t r = 0; r < NT; r++) {
                const uint32_t va = sa[r * 16 + ao];
                const uint32_t vb = sb[r * 16 + bo];
                pa[r * 8] = va | (va << 16);
                pb[r * 8] = vb | (vb << 16);
            }
            cdt.push_back(1);
            can.push_back(1);
            cav.push_back(1);
            cbv.push_back(1);
        }

#ifndef GDN_BT_DUAL_NOC
        csm.reserve_back(4u * nc_e);
#endif
        cc0.reserve_back(C0_TILES);
#ifndef GDN_BT_DUAL_NOC
        const uint32_t pm = csm.get_write_ptr();
#endif
        const uint32_t c0_ptr = cc0.get_write_ptr();
#ifndef GDN_BT_DUAL_NOC
        const uint32_t k_st_ = hv_ & 1u;
        const uint32_t j_st_ = (hv_ >> 1) & (nc_e - 1u);
        const uint32_t rec_t0_ = it_id * 16u;
        for (uint32_t ki = 0; ki < 4; ki++) {
            const uint32_t kk = ki ^ k_st_;
            for (uint32_t j = 0; j < nc_e; j++) {
                const uint32_t jj = j ^ j_st_;
                noc_async_read(rec_base.get_noc_addr(rec_t0_ + kk * 4 + vs_e + jj), pm + (kk * nc_e + jj) * tb, tb);
            }
        }
#endif
        if (kp_ > 0) {
            const uint64_t dca = dc_in.get_noc_addr(it_id, 0);
#ifdef GDN_BT_OPT3
            // Direct DMA K_in (Face 0 + Face 1) into cb_c0[0..3]; Compute runs 1-acquire hardware transpose_tile!
            for (uint32_t ki = 0; ki < 4u; ki++) {
                noc_async_read(dca + ki * 1024u,        c0_ptr + ki * tf,         512u);
                noc_async_read(dca + ki * 1024u + 512u, c0_ptr + ki * tf + 1024u, 512u);
            }
#else
            noc_async_read(dca, ps_kin, 4096u);
#endif
            for (uint32_t c = 0; c < nc_e; c++) {
                const uint32_t u_off = 4096u + (vs_e + c) * 1024u;
                noc_async_read(dca + u_off,        c0_ptr + (4u + c) * tf,          512u);
                noc_async_read(dca + u_off + 512u, c0_ptr + (4u + c) * tf + 1024u,  512u);
            }
            noc_async_read(dca + 8192u, ps_dec2, 64u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        if (!split_ab) {
            volatile tt_l1_ptr uint16_t* sa = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps_ab);
            volatile tt_l1_ptr uint16_t* sb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps_ab + 512u);
            volatile tt_l1_ptr uint32_t* pa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cav.get_write_ptr());
            volatile tt_l1_ptr uint32_t* pb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbv.get_write_ptr());
            for (uint32_t r = 0; r < NT; r++) {
                const uint32_t va = sa[r * 16 + ao];
                const uint32_t vb = sb[r * 16 + bo];
                pa[r * 8] = va | (va << 16);
                pb[r * 8] = vb | (vb << 16);
            }
            cdt.push_back(1);
            can.push_back(1);
            cav.push_back(1);
            cbv.push_back(1);
        }
#ifndef GDN_BT_DUAL_NOC
        csm.push_back(4u * nc_e);
#endif

        volatile tt_l1_ptr float* d_dtot = reinterpret_cast<volatile tt_l1_ptr float*>(c0_ptr + C0_DTOT * tf);
        volatile tt_l1_ptr float* d_g    = reinterpret_cast<volatile tt_l1_ptr float*>(c0_ptr + C0_G * tf);
        if (kp_ > 0) {
#ifndef GDN_BT_OPT3
            for (uint32_t ki = 0; ki < 4; ki++) {
                const volatile tt_l1_ptr uint32_t* kf0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_kin + ki * 1024u);
                const volatile tt_l1_ptr uint32_t* kf1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_kin + ki * 1024u + 512u);
                volatile tt_l1_ptr uint32_t* dk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c0_ptr + ki * tf);
                for (uint32_t r = 0; r < 16; r++) {
                    volatile tt_l1_ptr uint32_t* d0 = dk + r * 16u;
                    volatile tt_l1_ptr uint32_t* d2 = dk + 512u + r * 16u;
                    for (uint32_t j = 0; j < kp_; j++) {
                        d0[j] = kf0[j * 16u + r];
                        d2[j] = kf1[j * 16u + r];
                    }
                    for (uint32_t j = kp_; j < 8u; j++) {
                        d0[j] = 0u;
                        d2[j] = 0u;
                    }
                }
            }
#endif
            const volatile tt_l1_ptr float* dec_in = reinterpret_cast<const volatile tt_l1_ptr float*>(ps_dec2);
            float prod = 1.0f;
            for (uint32_t j = kp_; j < 8; j++) d_g[j * 16u] = 0.0f;
            for (int j = static_cast<int>(kp_) - 1; j >= 0; j--) {
                d_g[static_cast<uint32_t>(j) * 16u] = prod;
                prod *= dec_in[j];
            }
            d_dtot[0] = prod;
        } else {
            for (uint32_t j = 0; j < 8; j++) d_g[j * 16u] = 0.0f;
            d_dtot[0] = 1.0f;
        }
        asm volatile("" ::: "memory");
    };

#ifdef GDN_BT_V3
    // 2-deep Writer pipeline: prefetch it=0 (split_ab=true) AND it=1 immediately so Compute NEVER stalls on 40 KB DRAM reads!
    if (grp < W_TOT) {
        prefetch_inputs(grp, true, NC, v_start);
        cc0.push_back(C0_TILES);
        if (grp + N_GROUPS < W_TOT) {
            prefetch_inputs(grp + N_GROUPS, false, NC, v_start);
            cc0.push_back(C0_TILES);
        }
    }

    uint32_t it_idx = 0;
    for (uint32_t item = grp; item < W_TOT; item += N_GROUPS, it_idx++) {
        const uint32_t b = item / NV;
        const uint32_t hv = item - b * NV;
        const uint32_t kp = meta[b];
        const uint32_t k_st = hv & 1u;
        const uint32_t j_st = (hv >> 1) & (NC - 1u);
        const uint32_t rec_t0 = item * 16u;
        const uint32_t next2_item = item + 2u * N_GROUPS;
        const uint32_t sn_ptr = sn_base + (it_idx & 1u) * S_TILES * tb;
        const uint32_t u_ptr  = u_base  + (it_idx & 1u) * NC * tf;

        // ---- Step 3a: C0 done -> async write S_0 (from double-buffered cb_sn slot) -> base_rec ----
        cst.wait_front(1);
        cst.pop_front(1);
        if (kp > 0) {
            for (uint32_t ki = 0; ki < 4; ki++) {
                const uint32_t kk = ki ^ k_st;
                for (uint32_t j = 0; j < NC; j++) {
                    const uint32_t jj = j ^ j_st;
                    noc_async_write(sn_ptr + (kk * NC + jj) * tb,
                                    rec_base.get_noc_addr(rec_t0 + kk * 4 + v_start + jj), tb);
                }
            }
        }

        // ---- Step 3b: WY C1 done -> direct-DMA U[0..NC-1] (Face 0 + Face 1) -> dc_out ----
        cst.wait_front(1);
        cst.pop_front(1);
        const uint64_t dca = dc_out.get_noc_addr(item, 4096u + v_start * 1024u);
        for (uint32_t col = 0; col < NC; col++) {
            const uint32_t ua = u_ptr + col * tf;
            noc_async_write(ua,         dca + col * 1024u,        512u);
            noc_async_write(ua + 1024u, dca + col * 1024u + 512u, 512u);
        }

        // ---- 2-deep lookahead: prefetch item + 2*N_GROUPS into slot (it_idx & 1) AFTER flushing S_0(it) & U(it)! ----
        if (next2_item < W_TOT) {
            prefetch_inputs(next2_item, true, NC, v_start);
            noc_async_writes_flushed();
            cc0.push_back(C0_TILES);
        }
    }
    noc_async_write_barrier();
#elif defined(GDN_BT_V2)
#ifdef GDN_BT_W4_VSPLIT
    if (w4_n_items > 0u) {
        const bool is_w4_0 = w4_is_split(0u);
        prefetch_inputs(w4_item_id(0u), true, is_w4_0 ? 2u : NC, is_w4_0 ? (w4_half * 2u) : v_start);
        cc0.push_back(C0_TILES);
    }
    for (uint32_t it_idx = 0; it_idx < w4_n_items; it_idx++) {
        const bool is_w4 = w4_is_split(it_idx);
        const uint32_t item = w4_item_id(it_idx);
        const uint32_t nc_eff = is_w4 ? 2u : NC;
        const uint32_t vs_eff = is_w4 ? (w4_half * 2u) : v_start;
        const uint32_t b = item / NV;
        const uint32_t hv = item - b * NV;
        const uint32_t kp = meta[b];
        const uint32_t k_st = hv & 1u;
        const uint32_t j_st = (hv >> 1) & (nc_eff - 1u);
        const uint32_t rec_t0 = item * 16u;
        const uint32_t sn_ptr = sn_base + (it_idx & 1u) * S_TILES * tb;
        const uint32_t u_ptr  = u_base  + (it_idx & 1u) * NC * tf;

        // ---- Step 3a: C0 done -> async write S_0 (from double-buffered cb_sn slot) -> base_rec ----
        cst.wait_front(1);
        cst.pop_front(1);
        if (kp > 0) {
            for (uint32_t ki = 0; ki < 4; ki++) {
                const uint32_t kk = ki ^ k_st;
                for (uint32_t j = 0; j < nc_eff; j++) {
                    const uint32_t jj = j ^ j_st;
                    noc_async_write(sn_ptr + (kk * nc_eff + jj) * tb,
                                    rec_base.get_noc_addr(rec_t0 + kk * 4 + vs_eff + jj), tb);
                }
            }
        }

        // Full-duplex overlap: prefetch next item while S_0 writes & WY Phase C1 computes!
        if (it_idx + 1u < w4_n_items) {
            const bool nxt_w4 = w4_is_split(it_idx + 1u);
            prefetch_inputs(w4_item_id(it_idx + 1u), false, nxt_w4 ? 2u : NC, nxt_w4 ? (w4_half * 2u) : v_start);
            noc_async_writes_flushed();
            cc0.push_back(C0_TILES);
        }

        // ---- Step 3b: WY C1 done -> direct-DMA U[0..nc_eff-1] (Face 0 + Face 1) -> dc_out ----
        cst.wait_front(1);
        cst.pop_front(1);
        const uint64_t dca = dc_out.get_noc_addr(item, 4096u + vs_eff * 1024u);
        for (uint32_t col = 0; col < nc_eff; col++) {
            const uint32_t ua = u_ptr + col * tf;
            noc_async_write(ua,         dca + col * 1024u,        512u);
            noc_async_write(ua + 1024u, dca + col * 1024u + 512u, 512u);
        }
    }
    noc_async_write_barrier();
#else
    if (grp < W_TOT) {
        prefetch_inputs(grp, true, NC, v_start);
        cc0.push_back(C0_TILES);
    }
    uint32_t it_idx = 0;
    for (uint32_t item = grp; item < W_TOT; item += N_GROUPS, it_idx++) {
        const uint32_t b = item / NV;
        const uint32_t hv = item - b * NV;
        const uint32_t kp = meta[b];
        const uint32_t k_st = hv & 1u;
        const uint32_t j_st = (hv >> 1) & (NC - 1u);
        const uint32_t rec_t0 = item * 16u;
        const uint32_t next_item = item + N_GROUPS;
        const uint32_t sn_ptr = sn_base + (it_idx & 1u) * S_TILES * tb;
        const uint32_t u_ptr  = u_base  + (it_idx & 1u) * NC * tf;

        // ---- Step 3a: C0 done -> async write S_0 (from double-buffered cb_sn slot) -> base_rec ----
        cst.wait_front(1);
        cst.pop_front(1);
        if (kp > 0) {
            for (uint32_t ki = 0; ki < 4; ki++) {
                const uint32_t kk = ki ^ k_st;
                for (uint32_t j = 0; j < NC; j++) {
                    const uint32_t jj = j ^ j_st;
                    noc_async_write(sn_ptr + (kk * NC + jj) * tb,
                                    rec_base.get_noc_addr(rec_t0 + kk * 4 + v_start + jj), tb);
                }
            }
        }

        // Full-duplex overlap: prefetch next_item while S_0 writes & WY Phase C1 computes!
        if (next_item < W_TOT) {
            prefetch_inputs(next_item, false, NC, v_start);
            // S_0(it) & U(it-1) have already drained during prefetch DRAM reads; flush guarantees race-free slot reuse!
            noc_async_writes_flushed();
            cc0.push_back(C0_TILES);
        }

        // ---- Step 3b: WY C1 done -> direct-DMA U[0..NC-1] (Face 0 + Face 1) -> dc_out (ZERO scatter-gather!) ----
        cst.wait_front(1);
        cst.pop_front(1);
        const uint64_t dca = dc_out.get_noc_addr(item, 4096u + v_start * 1024u);
        for (uint32_t col = 0; col < NC; col++) {
            const uint32_t ua = u_ptr + col * tf;
            noc_async_write(ua,         dca + col * 1024u,        512u);
            noc_async_write(ua + 1024u, dca + col * 1024u + 512u, 512u);
        }
    }
    noc_async_write_barrier();
#endif
#else
    if (grp < W_TOT) {
        prefetch_inputs(grp, true, NC, v_start);
        cc0.push_back(C0_TILES);
    }
    for (uint32_t item = grp; item < W_TOT; item += N_GROUPS) {
        const uint32_t b = item / NV;
        const uint32_t hv = item - b * NV;
        const uint32_t kp = meta[b];
        const uint32_t k_st = hv & 1u;
        const uint32_t j_st = (hv >> 1) & (NC - 1u);
        const uint32_t rec_t0 = item * 16u;
        const uint32_t next_item = item + N_GROUPS;

        // ---- Step 3a: C0 done -> async write S_0 -> base_rec ----
        cst.wait_front(1);
        cst.pop_front(1);
        if (kp > 0) {
            for (uint32_t ki = 0; ki < 4; ki++) {
                const uint32_t kk = ki ^ k_st;
                for (uint32_t j = 0; j < NC; j++) {
                    const uint32_t jj = j ^ j_st;
                    noc_async_write(sn_base + (kk * NC + jj) * tb,
                                    rec_base.get_noc_addr(rec_t0 + kk * 4 + v_start + jj), tb);
                }
            }
        }

        // Full-duplex overlap: prefetch next_item (a/b + base_rec + dc_in) while S_0 writes & C1 computes!
        if (next_item < W_TOT) {
            prefetch_inputs(next_item, false, NC, v_start);
        }

        // ---- Step 3b: C1 done -> flush S_0/prev ps_u from L1 -> gather u -> async write dc_out -> release cc0 ----
        cst.wait_front(1);
        cst.pop_front(1);
        noc_async_writes_flushed();
        noc_async_read_one_packet_set_state(get_noc_addr(0), 64);
        for (uint32_t col = 0; col < NC; col++) {
            const uint32_t dst_f0 = ps_u + col * 1024u;
            const uint32_t dst_f1 = dst_f0 + 512u;
            for (uint32_t tk = 0; tk < NT; tk++) {
                const uint32_t ua = u_base + (tk * NC + col) * tf;
                noc_async_read_one_packet_with_state(ua,         dst_f0 + tk * 64u);
                noc_async_read_one_packet_with_state(ua + 1024u, dst_f1 + tk * 64u);
            }
            if constexpr (NT < 8u) {
                for (uint32_t tk = NT; tk < 8u; tk++) {
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, dst_f0 + tk * 64u);
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, dst_f1 + tk * 64u);
                }
            }
        }
        noc_async_read_barrier();
        noc_async_write(ps_u, dc_out.get_noc_addr(item, 4096u + v_start * 1024u), NC * 1024u);
        if (next_item < W_TOT) {
            cc0.push_back(C0_TILES);
        }
    }
    noc_async_write_barrier();
#endif
#else
    for (uint32_t item = grp; item < W_TOT; item += N_GROUPS) {
        const uint32_t b = item / NV;
        const uint32_t hv = item - b * NV;
        constexpr uint32_t B_PER_TILE = 32u / NT;
        const uint32_t rt = b / B_PER_TILE;
        const uint32_t row0 = (b % B_PER_TILE) * NT;
        const uint32_t x_t0 = rt * X_NCOLS;
        const uint32_t kp = meta[b];  // 0..8

        // ---- Step 1: Read NT rows of a & b -> unblock Compute Phase B1 ----
        cdt.reserve_back(1);
        can.reserve_back(1);
        cav.reserve_back(1);
        cbv.reserve_back(1);
        const uint32_t ca = ACOL + hv, cbb = BCOL + hv;
        const uint32_t row_base = (row0 >> 4) * 1024u + (row0 & 15u) * 32u;
        const uint32_t fa_off = row_base + ((ca % 32u) / 16u) * 512u;
        const uint32_t fb_off = row_base + ((cbb % 32u) / 16u) * 512u;
        noc_async_read(xq.get_noc_addr(x_t0 + ca / 32u, fa_off), ps_ab, NT * 32u);
        noc_async_read(xq.get_noc_addr(x_t0 + cbb / 32u, fb_off), ps_ab + 512u, NT * 32u);

        const uint32_t dtb_aneg = da_lut[hv];
        const uint32_t dtb16 = dtb_aneg & 0xFFFFu;
        const uint32_t aneg16 = dtb_aneg >> 16;
        const uint32_t dtb32 = dtb16 | (dtb16 << 16);
        const uint32_t aneg32 = aneg16 | (aneg16 << 16);
        volatile tt_l1_ptr uint32_t* pdt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cdt.get_write_ptr());
        volatile tt_l1_ptr uint32_t* pan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(can.get_write_ptr());
        for (uint32_t r = 0; r < NT; r++) {
            pdt[r * 8] = dtb32;
            pan[r * 8] = aneg32;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        volatile tt_l1_ptr uint16_t* sa = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps_ab);
        volatile tt_l1_ptr uint16_t* sb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps_ab + 512u);
        volatile tt_l1_ptr uint32_t* pa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cav.get_write_ptr());
        volatile tt_l1_ptr uint32_t* pb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbv.get_write_ptr());
        const uint32_t ao = ca % 16u, bo = cbb % 16u;
        for (uint32_t r = 0; r < NT; r++) {
            const uint32_t va = sa[r * 16 + ao];
            const uint32_t vb = sb[r * 16 + bo];
            pa[r * 8] = va | (va << 16);
            pb[r * 8] = vb | (vb << 16);
        }
        cdt.push_back(1);
        can.push_back(1);
        cav.push_back(1);
        cbv.push_back(1);

        // ---- Step 2: Stagger base_rec (4*NC tiles!) + direct-DMA delta_cache_in -> cb_c0 ----
        cr2.wait_front(1);
        cr2.pop_front(1);
        csm.reserve_back(S_TILES);
        cc0.reserve_back(C0_TILES);
        const uint32_t pm = csm.get_write_ptr();
        const uint32_t k_st = hv & 1u;
        const uint32_t j_st = (hv >> 1) & (NC - 1u);
        const uint32_t rec_t0 = item * 16u;
        for (uint32_t ki = 0; ki < 4; ki++) {
            const uint32_t kk = ki ^ k_st;
            for (uint32_t j = 0; j < NC; j++) {
                const uint32_t jj = j ^ j_st;
                noc_async_read(rec_base.get_noc_addr(rec_t0 + kk * 4 + v_start + jj), pm + (kk * NC + jj) * tb, tb);
            }
        }
        if (kp > 0) {
            const uint64_t dca = dc_in.get_noc_addr(item, 0);
            noc_async_read(dca, ps_u, 4096u);
            for (uint32_t c = 0; c < NC; c++) {
                const uint32_t u_off = 4096u + (v_start + c) * 1024u;
                noc_async_read(dca + u_off,        c0_base + (4u + c) * tf,          512u);
                noc_async_read(dca + u_off + 512u, c0_base + (4u + c) * tf + 1024u,  512u);
            }
            noc_async_read(dca + 8192u, ps_dec, 64u);
        }
        noc_async_read_barrier();
        csm.push_back(S_TILES);

        // ---- Step 2b: Integer-only K transpose (ZERO soft-float!) + 9 scalar L1 writes (D_tot, g[0..7]) ----
        volatile tt_l1_ptr float* d_dtot = reinterpret_cast<volatile tt_l1_ptr float*>(c0_base + C0_DTOT * tf);
        volatile tt_l1_ptr float* d_g    = reinterpret_cast<volatile tt_l1_ptr float*>(c0_base + C0_G * tf);
        if (kp > 0) {
            invalidate_l1_cache();
            for (uint32_t ki = 0; ki < 4; ki++) {
                const volatile tt_l1_ptr uint32_t* kf0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_u + ki * 1024u);
                const volatile tt_l1_ptr uint32_t* kf1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_u + ki * 1024u + 512u);
                volatile tt_l1_ptr uint32_t* dk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c0_base + ki * tf);
                for (uint32_t r = 0; r < 16; r++) {
                    volatile tt_l1_ptr uint32_t* d0 = dk + r * 16u;
                    volatile tt_l1_ptr uint32_t* d2 = dk + 512u + r * 16u;
                    for (uint32_t j = 0; j < kp; j++) {
                        d0[j] = kf0[j * 16u + r];
                        d2[j] = kf1[j * 16u + r];
                    }
                    for (uint32_t j = kp; j < 8u; j++) {
                        d0[j] = 0u;
                        d2[j] = 0u;
                    }
                }
            }
            const volatile tt_l1_ptr float* dec_in = reinterpret_cast<const volatile tt_l1_ptr float*>(ps_dec);
            float prod = 1.0f;
            for (uint32_t j = kp; j < 8; j++) d_g[j * 16u] = 0.0f;
            for (int j = static_cast<int>(kp) - 1; j >= 0; j--) {
                d_g[static_cast<uint32_t>(j) * 16u] = prod;
                prod *= dec_in[j];
            }
            d_dtot[0] = prod;
        } else {
            for (uint32_t j = 0; j < 8; j++) d_g[j * 16u] = 0.0f;
            d_dtot[0] = 1.0f;
        }
        asm volatile("" ::: "memory");
        cc0.push_back(C0_TILES);

        // ---- Step 3a: Wait for Compute Phase C0 (committed S_0 at sn_base[0..S_TILES-1]) -> write base_rec ONCE! ----
        cst.wait_front(1);
        cst.pop_front(1);
        if (kp > 0) {
            for (uint32_t ki = 0; ki < 4; ki++) {
                const uint32_t kk = ki ^ k_st;
                for (uint32_t j = 0; j < NC; j++) {
                    const uint32_t jj = j ^ j_st;
                    noc_async_write(sn_base + (kk * NC + jj) * tb,
                                    rec_base.get_noc_addr(rec_t0 + kk * 4 + v_start + jj), tb);
                }
            }
        }

        // ---- Step 3b: Wait for Compute tk=NT-1 done -> hardware-NOC gather u[0..NT-1] -> NC*1024 B delta_cache_out! ----
        cst.wait_front(1);
        cst.pop_front(1);
        noc_async_read_one_packet_set_state(get_noc_addr(0), 64);
        for (uint32_t col = 0; col < NC; col++) {
            const uint32_t dst_f0 = ps_u + col * 1024u;
            const uint32_t dst_f1 = dst_f0 + 512u;
            for (uint32_t tk = 0; tk < NT; tk++) {
                const uint32_t ua = u_base + (tk * NC + col) * tf;
                noc_async_read_one_packet_with_state(ua,         dst_f0 + tk * 64u);
                noc_async_read_one_packet_with_state(ua + 1024u, dst_f1 + tk * 64u);
            }
            if constexpr (NT < 8u) {
                for (uint32_t tk = NT; tk < 8u; tk++) {
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, dst_f0 + tk * 64u);
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, dst_f1 + tk * 64u);
                }
            }
        }
        noc_async_read_barrier();
        noc_async_write(ps_u, dc_out.get_noc_addr(item, 4096u + v_start * 1024u), NC * 1024u);
        // Drain BOTH S_0 (from sn_base) AND u[0..NT-1] (from ps_u) before next item can push csm/cc0!
        noc_async_write_barrier();
    }
#endif
}
