// SPDX-License-Identifier: Apache-2.0
// Q4_RT9_M8 for H=2560, E=512, K=10 (+1 shared = 11): 85 cores = 17 N-tiles x 5 K-splits!
// Single-program fused M<=8 Router17 Matmul ([M,2560]@[2560,544]) + 80-way parallel Top-10
// + 8-way parallel Merge/Softmax/Sigmoid(col 512) -> L1 ids & wts for ExpertMMV_BF4BF8!
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a0 = 0, cb_a1 = 1, cb_w0 = 2, cb_w1 = 3, cb_p = 4;
constexpr uint32_t cb_kred = 5, cb_sum = 6, cb_logits = 7, cb_idx = 8;
constexpr uint32_t cb_x = 9, cb_m = 10, cb_ones = 11, cb_e = 12;
constexpr uint32_t cb_g = 14, cb_gs = 15, cb_out = 16, cb_wts = 17;

#ifndef RT17_K_TOP
#define RT17_K_TOP 10
#endif
#ifndef RT17_K_OUT
#define RT17_K_OUT 11
#endif
constexpr uint32_t K_TOP = RT17_K_TOP;
constexpr uint32_t K_OUT = RT17_K_OUT;
constexpr uint32_t BF_PAGE = 2048;
constexpr uint32_t FP_PAGE = 4096;
#ifdef RT17_A_BF8
constexpr uint32_t XM_PAGE = 1088;
#else
constexpr uint32_t XM_PAGE = BF_PAGE;
#endif

// 16-byte aligned packet strides inside cb_logits (2048 B)
constexpr uint32_t TOPK_PKT_BYTES = 48;   // 10 * 4 B = 40 B padded to 48 B (16*48 = 768 B)
constexpr uint32_t TOPK_PKT_U32   = 12;   // 48 / 4
constexpr uint32_t GRAW_OFF       = 768;  // 16 B aligned, after 16 * 48 = 768
constexpr uint32_t FINAL_PKT_BASE = 1024; // 8 * 80 = 640 B -> 1024..1663 <= 2048 B
constexpr uint32_t FINAL_PKT_BYTES = 80;  // 24 B ids (11*2) + 44 B wts (11*4) = 68 B -> 80 B

inline void scan_row32_k(uint32_t addr_f0, uint32_t addr_f1, uint32_t nt,
                         uint32_t best_key[K_TOP], uint32_t best_id[K_TOP],
                         uint16_t best_raw[K_TOP], uint32_t& kth) {
    for (uint32_t j = 0; j < K_TOP; j++) { best_key[j] = 0; best_id[j] = 0; best_raw[j] = 0; }
    kth = 0;
    auto scan16 = [&](const volatile tt_l1_ptr uint32_t* wp, uint32_t e_base) {
        for (uint32_t i = 0; i < 8; i++) {
            const uint32_t pair = wp[i];
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t u = h ? (pair >> 16) : (pair & 0xFFFFu);
                const uint32_t key = ((u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u)) + 1;
                if (key <= kth) continue;
                const uint32_t e = e_base + 2 * i + h;
                uint32_t j = K_TOP - 1;
                while (j > 0 && key > best_key[j - 1]) {
                    best_key[j] = best_key[j - 1];
                    best_id[j] = best_id[j - 1];
                    best_raw[j] = best_raw[j - 1];
                    j--;
                }
                best_key[j] = key;
                best_id[j] = e;
                best_raw[j] = static_cast<uint16_t>(u);
                kth = best_key[K_TOP - 1];
            }
        }
    };
    scan16(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(addr_f0), nt * 32);
    scan16(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(addr_f1), nt * 32 + 16);
}

void kernel_main() {
    constexpr uint32_t ROLE      = get_compile_time_arg_val(0);
    constexpr uint32_t WPAGE     = get_compile_time_arg_val(1);
    constexpr uint32_t KS        = get_compile_time_arg_val(2);  // 5
    constexpr uint32_t M         = get_compile_time_arg_val(3);  // 1..8
    constexpr uint32_t ID_BYTES  = get_compile_time_arg_val(4);  // pad32(K_OUT*M)*2
    constexpr uint32_t NWT       = get_compile_time_arg_val(5);  // ceil(K_OUT*M/32)
    constexpr uint32_t HALF      = get_compile_time_arg_val(6);  // 8 (KT / (2*KS) = 80/10)
    constexpr uint32_t KT        = get_compile_time_arg_val(7);  // 80
    constexpr uint32_t NT_ROUTED = get_compile_time_arg_val(8);  // 16
    constexpr uint32_t XBYTES    = ((M * 32 + 63) / 64) * 64;
    constexpr uint32_t KBYTES    = M * 32;
    constexpr uint32_t E_SHARED  = NT_ROUTED * 32;               // 512

    constexpr auto xm_a  = TensorAccessorArgs<9>();
    constexpr auto w_a   = TensorAccessorArgs<xm_a.next_compile_time_args_offset()>();
    constexpr auto val_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto idx_a = TensorAccessorArgs<val_a.next_compile_time_args_offset()>();

    const uint32_t xm_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t val_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(3);
    // Common RTAs:
    //   [4..19] : (x, y) of token-merge cores (nt=0..7, ks=0)
    //   [20..24]: physical y coords of logical rows 0..4 (for nt < 11)
    //   [25..29]: physical y coords of logical rows 5..9 (for nt >= 11)

    const uint32_t nt = get_arg_val<uint32_t>(0);
    const uint32_t ks = get_arg_val<uint32_t>(1);
    const uint32_t rx = get_arg_val<uint32_t>(2);
    const uint32_t ry = get_arg_val<uint32_t>(3);

    const auto xm = TensorAccessor(xm_a, xm_addr, XM_PAGE);
    const auto ww = TensorAccessor(w_a, w_addr, WPAGE);

    CircularBuffer ckred(cb_kred), clog(cb_logits);
    ckred.reserve_back(KS - 1);
    clog.reserve_back(1);
    const uint32_t kred_l1   = ckred.get_write_ptr();
    const uint32_t logits_l1 = clog.get_write_ptr();

    const uint32_t swap   = ks & 1;
    const uint32_t k_base = ks * (2 * HALF);
    const uint32_t my_off = (ROLE ^ swap) ? HALF : 0;
    const uint32_t my_k0  = k_base + my_off;

    if constexpr (ROLE == 0) {
        CircularBuffer ca(cb_a0), cw(cb_w0);
        ca.reserve_back(HALF);
        cw.reserve_back(HALF);
        const uint32_t pa = ca.get_write_ptr();
        const uint32_t pw = cw.get_write_ptr();
        const uint32_t w_base = nt * KT + my_k0;
        for (uint32_t i = 0; i < HALF; i++) {
            const uint64_t src = xm.get_noc_addr(my_k0 + i);
#ifdef RT17_A_BF8
            noc_async_read(src, pa + i * 1088u, 1088u);
#else
            noc_async_read(src, pa + i * BF_PAGE, XBYTES);
            noc_async_read(src + 512, pa + i * BF_PAGE + 512, XBYTES);
#endif
        }
        for (uint32_t i = 0; i < HALF; i++) {
            const uint32_t ii = (i + nt + ks) & (HALF - 1);
            noc_async_read(ww.get_noc_addr(w_base + ii), pw + ii * WPAGE, WPAGE);
        }
        noc_async_read_barrier();
        ca.push_back(HALF);
        cw.push_back(HALF);

        if (ks == 0 && nt < M) {
            CircularBuffer cones(cb_ones);
            cones.reserve_back(1);
            const uint32_t po = cones.get_write_ptr();
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t z = 0; z < BF_PAGE; z += 512) noc_async_read(zeros, po + z, 512);
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(po);
            // Fill face 0 rows 0..K_TOP-1, cols 0..K_TOP-1 with 1.0 (bf16 0x3F80)
            constexpr uint32_t PAIRS = K_TOP / 2;
            for (uint32_t r = 0; r < K_TOP; r++) {
                for (uint32_t c = 0; c < PAIRS; c++) {
                    o32[r * 8 + c] = 0x3F803F80u;
                }
            }
            asm volatile("fence" ::: "memory");
            cones.push_back(1);
        }
        if (ks == 0 && nt == 0) {
            CircularBuffer cwts(cb_wts);
            cwts.reserve_back(NWT);
            const uint32_t pwts = cwts.get_write_ptr();
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t z = 0; z < NWT * FP_PAGE; z += 512) noc_async_read(zeros, pwts + z, 512);
            noc_async_read_barrier();
            cwts.push_back(NWT);
        }
    } else {
        CircularBuffer ca(cb_a1), cw(cb_w1), cp(cb_p);
        ca.reserve_back(HALF);
        cw.reserve_back(HALF);
        const uint32_t pa = ca.get_write_ptr();
        const uint32_t pw = cw.get_write_ptr();
        const uint32_t w_base = nt * KT + my_k0;
        for (uint32_t i = 0; i < HALF; i++) {
            const uint64_t src = xm.get_noc_addr(my_k0 + i);
#ifdef RT17_A_BF8
            noc_async_read(src, pa + i * 1088u, 1088u);
#else
            noc_async_read(src, pa + i * BF_PAGE, XBYTES);
            noc_async_read(src + 512, pa + i * BF_PAGE + 512, XBYTES);
#endif
        }
        for (uint32_t i = 0; i < HALF; i++) {
            const uint32_t ii = (i + nt + ks) & (HALF - 1);
            noc_async_read(ww.get_noc_addr(w_base + ii), pw + ii * WPAGE, WPAGE);
        }
        noc_async_read_barrier();
        ca.push_back(HALF);
        cw.push_back(HALF);

        if (ks > 0) {
            cp.wait_front(1);
            const uint32_t pp = cp.get_read_ptr();
            const uint32_t slot_off = (ks - 1) * BF_PAGE;
            noc_async_write(pp, get_noc_addr(rx, ry, kred_l1 + slot_off), KBYTES);
            if (nt < NT_ROUTED) {
                noc_async_write(pp + 512, get_noc_addr(rx, ry, kred_l1 + slot_off + 512), KBYTES);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
            cp.pop_front(1);

            if (nt < NT_ROUTED && ks < M) {
                volatile tt_l1_ptr uint32_t* sem3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
                noc_semaphore_wait(sem3, 1);
                invalidate_l1_cache();

                uint32_t best_key[K_TOP], best_id[K_TOP], kth = 0;
                uint16_t best_raw[K_TOP];
                scan_row32_k(logits_l1 + 0, logits_l1 + 32, nt, best_key, best_id, best_raw, kth);

                const uint32_t stg1 = logits_l1 + 128;
                volatile tt_l1_ptr uint32_t* out1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg1);
                for (uint32_t j = 0; j < K_TOP; j++) out1[j] = (static_cast<uint32_t>(best_raw[j]) << 16) | best_id[j];

                const bool has_t2 = (ks + KS < M);
                const uint32_t stg2 = logits_l1 + 176;
                if (has_t2) {
                    scan_row32_k(logits_l1 + 64, logits_l1 + 96, nt, best_key, best_id, best_raw, kth);
                    volatile tt_l1_ptr uint32_t* out2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg2);
                    for (uint32_t j = 0; j < K_TOP; j++) out2[j] = (static_cast<uint32_t>(best_raw[j]) << 16) | best_id[j];
                }
                asm volatile("fence" ::: "memory");

                const uint32_t tx1 = get_common_arg_val<uint32_t>(4 + 2 * ks);
                const uint32_t ty1 = get_common_arg_val<uint32_t>(5 + 2 * ks);
                noc_async_write(stg1, get_noc_addr(tx1, ty1, logits_l1 + nt * TOPK_PKT_BYTES), TOPK_PKT_BYTES);
                if (has_t2) {
                    const uint32_t t2 = ks + KS;
                    const uint32_t tx2 = get_common_arg_val<uint32_t>(4 + 2 * t2);
                    const uint32_t ty2 = get_common_arg_val<uint32_t>(5 + 2 * t2);
                    noc_async_write(stg2, get_noc_addr(tx2, ty2, logits_l1 + nt * TOPK_PKT_BYTES), TOPK_PKT_BYTES);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(tx1, ty1, get_semaphore(1)), 1);
                if (has_t2) {
                    const uint32_t t2 = ks + KS;
                    const uint32_t tx2 = get_common_arg_val<uint32_t>(4 + 2 * t2);
                    const uint32_t ty2 = get_common_arg_val<uint32_t>(5 + 2 * t2);
                    noc_semaphore_inc(get_noc_addr(tx2, ty2, get_semaphore(1)), 1);
                }
                noc_async_atomic_barrier();
            }
            return;
        }

        // ks == 0 reducer
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(sem0, KS - 1);
        ckred.push_back(KS - 1);

        CircularBuffer csum(cb_sum);
        csum.wait_front(1);
        const uint32_t ps = csum.get_read_ptr();

        if (nt == NT_ROUTED) {
            invalidate_l1_cache();
            for (uint32_t t = 0; t < M; t++) {
                const uint32_t tx = get_common_arg_val<uint32_t>(4 + 2 * t);
                const uint32_t ty = get_common_arg_val<uint32_t>(5 + 2 * t);
                noc_async_write(ps + t * 32, get_noc_addr(tx, ty, logits_l1 + GRAW_OFF), 16);
            }
            noc_async_write_barrier();
            for (uint32_t t = 0; t < M; t++) {
                const uint32_t tx = get_common_arg_val<uint32_t>(4 + 2 * t);
                const uint32_t ty = get_common_arg_val<uint32_t>(5 + 2 * t);
                noc_semaphore_inc(get_noc_addr(tx, ty, get_semaphore(1)), 1);
            }
            noc_async_atomic_barrier();
            csum.pop_front(1);
            return;
        }

        const uint32_t y_base_idx = (nt < 11u) ? 20u : 25u;
        for (uint32_t w = 1; w < KS && w < M; w++) {
            const uint32_t wy = get_common_arg_val<uint32_t>(y_base_idx + w);
            noc_async_write(ps + w * 32,       get_noc_addr(rx, wy, logits_l1 + 0),  32);
            noc_async_write(ps + 512 + w * 32, get_noc_addr(rx, wy, logits_l1 + 32), 32);
            if (w + KS < M) {
                const uint32_t t2 = w + KS;
                noc_async_write(ps + t2 * 32,       get_noc_addr(rx, wy, logits_l1 + 64), 32);
                noc_async_write(ps + 512 + t2 * 32, get_noc_addr(rx, wy, logits_l1 + 96), 32);
            }
        }
        noc_async_write_barrier();
        for (uint32_t w = 1; w < KS && w < M; w++) {
            const uint32_t wy = get_common_arg_val<uint32_t>(y_base_idx + w);
            noc_semaphore_inc(get_noc_addr(rx, wy, get_semaphore(3)), 1);
        }
        noc_async_atomic_barrier();

        invalidate_l1_cache();
        uint32_t my_key[K_TOP], my_id[K_TOP], my_kth = 0;
        uint16_t my_raw[K_TOP];
        scan_row32_k(ps, ps + 512, nt, my_key, my_id, my_raw, my_kth);

        uint32_t t5_key[K_TOP], t5_id[K_TOP], t5_kth = 0;
        uint16_t t5_raw[K_TOP];
        constexpr bool HAS_T5 = (KS < M);
        if constexpr (HAS_T5) {
            scan_row32_k(ps + KS * 32, ps + 512 + KS * 32, nt, t5_key, t5_id, t5_raw, t5_kth);
        }
        csum.pop_front(1);

        const uint32_t stg0 = logits_l1 + 800;
        const uint32_t stg5 = logits_l1 + 848;
        bool sent0 = false, sent5 = false;
        if (nt != 0) {
            volatile tt_l1_ptr uint32_t* out0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg0);
            for (uint32_t j = 0; j < K_TOP; j++) out0[j] = (static_cast<uint32_t>(my_raw[j]) << 16) | my_id[j];
            sent0 = true;
        }
        if constexpr (HAS_T5) {
            if (nt != KS) {
                volatile tt_l1_ptr uint32_t* out5 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg5);
                for (uint32_t j = 0; j < K_TOP; j++) out5[j] = (static_cast<uint32_t>(t5_raw[j]) << 16) | t5_id[j];
                sent5 = true;
            }
        }
        if (sent0 || sent5) {
            asm volatile("fence" ::: "memory");
            if (sent0) {
                const uint32_t c0x = get_common_arg_val<uint32_t>(4);
                const uint32_t c0y = get_common_arg_val<uint32_t>(5);
                noc_async_write(stg0, get_noc_addr(c0x, c0y, logits_l1 + nt * TOPK_PKT_BYTES), TOPK_PKT_BYTES);
            }
            if (sent5) {
                const uint32_t c5x = get_common_arg_val<uint32_t>(4 + 2 * KS);
                const uint32_t c5y = get_common_arg_val<uint32_t>(5 + 2 * KS);
                noc_async_write(stg5, get_noc_addr(c5x, c5y, logits_l1 + nt * TOPK_PKT_BYTES), TOPK_PKT_BYTES);
            }
            noc_async_write_barrier();
            if (sent0) {
                const uint32_t c0x = get_common_arg_val<uint32_t>(4);
                const uint32_t c0y = get_common_arg_val<uint32_t>(5);
                noc_semaphore_inc(get_noc_addr(c0x, c0y, get_semaphore(1)), 1);
            }
            if (sent5) {
                const uint32_t c5x = get_common_arg_val<uint32_t>(4 + 2 * KS);
                const uint32_t c5y = get_common_arg_val<uint32_t>(5 + 2 * KS);
                noc_semaphore_inc(get_noc_addr(c5x, c5y, get_semaphore(1)), 1);
            }
            noc_async_atomic_barrier();
        }

        if (nt >= M) return;

        CircularBuffer cx(cb_x), cm(cb_m), cg(cb_g), cgs(cb_gs), cout(cb_out);
        cx.reserve_back(1);
        cm.reserve_back(1);
        cg.reserve_back(1);

        const uint32_t exp_sem1 = (nt == 0 || (HAS_T5 && nt == KS)) ? NT_ROUTED : (NT_ROUTED + 1u);
        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait(sem1, exp_sem1);
        invalidate_l1_cache();

        const uint16_t g_raw = *reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(logits_l1 + GRAW_OFF);
        volatile tt_l1_ptr uint16_t* g16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cg.get_write_ptr());
        g16[0] = g_raw;
        asm volatile("fence" ::: "memory");
        cg.push_back(1);

        uint32_t skip_b = 0xFFFFu;
        if (nt == 0) {
            skip_b = 0;
        } else if (HAS_T5 && nt == KS) {
            for (uint32_t j = 0; j < K_TOP; j++) {
                my_key[j] = t5_key[j];
                my_id[j]  = t5_id[j];
                my_raw[j] = t5_raw[j];
            }
            my_kth = t5_kth;
            skip_b = KS;
        } else {
            for (uint32_t j = 0; j < K_TOP; j++) { my_key[j] = 0; my_id[j] = 0; my_raw[j] = 0; }
            my_kth = 0;
        }

        const volatile tt_l1_ptr uint32_t* all_pk = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(logits_l1);
        for (uint32_t b = 0; b < NT_ROUTED; b++) {
            if (b == skip_b) continue;
            const volatile tt_l1_ptr uint32_t* blk = all_pk + b * TOPK_PKT_U32;
            for (uint32_t i = 0; i < K_TOP; i++) {
                const uint32_t pk = blk[i];
                const uint32_t u = pk >> 16;
                const uint32_t key = ((u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u)) + 1;
                if (key <= my_kth) break;
                const uint32_t e = pk & 0xFFFFu;
                uint32_t j = K_TOP - 1;
                while (j > 0 && key > my_key[j - 1]) {
                    my_key[j] = my_key[j - 1];
                    my_id[j]  = my_id[j - 1];
                    my_raw[j] = my_raw[j - 1];
                    j--;
                }
                my_key[j] = key;
                my_id[j]  = e;
                my_raw[j] = static_cast<uint16_t>(u);
                my_kth = my_key[K_TOP - 1];
            }
        }

        volatile tt_l1_ptr uint16_t* x16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cx.get_write_ptr());
        volatile tt_l1_ptr uint16_t* m16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cm.get_write_ptr());
        const uint16_t mx_raw = my_raw[0];
        for (uint32_t j = 0; j < K_TOP; j++) { x16[j] = my_raw[j]; m16[j] = mx_raw; }
        for (uint32_t j = K_TOP; j < 16; j++) { x16[j] = 0; m16[j] = 0; }
        for (uint32_t j = 0; j < 16; j++) { x16[256 + j] = 0; m16[256 + j] = 0; }
        asm volatile("fence" ::: "memory");
        cx.push_back(1);
        cm.push_back(1);

        cout.wait_front(1);
        cgs.wait_front(1);
        invalidate_l1_cache();
        const uint16_t gsig = *reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cgs.get_read_ptr());
        const volatile tt_l1_ptr uint16_t* v16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cout.get_read_ptr());

        const uint32_t pkt_off = FINAL_PKT_BASE + nt * FINAL_PKT_BYTES;
        volatile tt_l1_ptr uint16_t* pkt_id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(logits_l1 + pkt_off);
        volatile tt_l1_ptr uint32_t* pkt_wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(logits_l1 + pkt_off + 24);
        for (uint32_t j = 0; j < K_TOP; j++) {
            pkt_id[j] = static_cast<uint16_t>(my_id[j]);
            pkt_wt[j] = static_cast<uint32_t>(v16[j]) << 16;
        }
        if constexpr (K_OUT > K_TOP) {
            pkt_id[K_TOP] = static_cast<uint16_t>(E_SHARED);
            pkt_wt[K_TOP] = static_cast<uint32_t>(gsig) << 16;
        }
        asm volatile("fence" ::: "memory");
        cgs.pop_front(1);
        cout.pop_front(1);

        if (nt > 0) {
            const uint32_t c0x = get_common_arg_val<uint32_t>(4);
            const uint32_t c0y = get_common_arg_val<uint32_t>(5);
            noc_async_write(logits_l1 + pkt_off, get_noc_addr(c0x, c0y, logits_l1 + pkt_off), FINAL_PKT_BYTES);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(c0x, c0y, get_semaphore(2)), 1);
            noc_async_atomic_barrier();
            return;
        }

        CircularBuffer ci(cb_idx), cwts(cb_wts);
        ci.reserve_back(1);
        const uint32_t ip = ci.get_write_ptr();
        volatile tt_l1_ptr uint16_t* iw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ip);
        for (uint32_t i = 0; i < ID_BYTES / 2; i++) iw[i] = 0;

        if constexpr (M > 1) {
            volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            noc_semaphore_wait(sem2, M - 1);
            invalidate_l1_cache();
        }
        cwts.wait_front(NWT);
        const uint32_t wp = cwts.get_read_ptr();

        for (uint32_t t = 0; t < M; t++) {
            const uint32_t po = logits_l1 + FINAL_PKT_BASE + t * FINAL_PKT_BYTES;
            const volatile tt_l1_ptr uint16_t* pid = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(po);
            const volatile tt_l1_ptr uint32_t* pwt = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(po + 24);
            for (uint32_t k = 0; k < K_OUT; k++) {
                const uint32_t s = t * K_OUT + k;
                iw[s] = pid[k];
                const uint32_t q = s >> 5, r = s & 31;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wp + q * FP_PAGE + (r >> 4) * 2048 + (r & 15) * 64) = pwt[k];
            }
        }
        asm volatile("fence" ::: "memory");

        const auto idx_acc = TensorAccessor(idx_a, idx_addr, ID_BYTES);
        const auto val_acc = TensorAccessor(val_a, val_addr, FP_PAGE);
        noc_async_write(ip, idx_acc.get_noc_addr(0), ID_BYTES);
        for (uint32_t q = 0; q < NWT; q++) {
            noc_async_write(wp + q * FP_PAGE, val_acc.get_noc_addr(q), FP_PAGE);
        }
        noc_async_write_barrier();
        cwts.pop_front(NWT);
    }
}
