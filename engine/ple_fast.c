// SPDX-License-Identifier: Apache-2.0
// ple_fast.c: Zero-syscall C HostPLE mmap+LUT gather + V2 (pread cold shards, Barrett fast-div,
// 8-core atomic spin-barrier with futex fallback, raw u8 batch gather) + exact C fast_walk_hproj.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <immintrin.h>

#define PLE_EOS 248044
#define MAX_SHARDS 256
#define MAX_THREADS 16

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float f32_to_bf16_round(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// Compute 16 n-gram IDs per token in C (floor modulo matches Python/numpy).
void ple_compute_ids(
    int n_tokens,
    const int64_t *tokens,
    int64_t t1_init,
    int64_t t2_init,
    const uint64_t *mult3,
    const int64_t *vs16,
    const int64_t *off16,
    int64_t *out_ids // [n_tokens * 16]
) {
    int64_t t1 = t1_init;
    int64_t t2 = t2_init;
    uint64_t m0 = mult3[0], m1 = mult3[1], m2 = mult3[2];
    for (int i = 0; i < n_tokens; i++) {
        int64_t t0 = tokens[i];
        uint64_t x0 = (uint64_t)t0 * m0;
        int64_t mix2 = (int64_t)(x0 ^ ((uint64_t)t1 * m1));
        int64_t mix3 = (int64_t)((uint64_t)mix2 ^ ((uint64_t)t2 * m2));
        int64_t *dst = out_ids + i * 16;
        for (int hd = 0; hd < 8; hd++) {
            int64_t d = vs16[hd];
            int64_t r = mix2 % d;
            if (r < 0) r += d;
            dst[hd] = r + off16[hd];
        }
        for (int hd = 8; hd < 16; hd++) {
            int64_t d = vs16[hd];
            int64_t r = mix3 % d;
            if (r < 0) r += d;
            dst[hd] = r + off16[hd];
        }
        if (t0 == PLE_EOS) {
            t2 = PLE_EOS;
            t1 = PLE_EOS;
        } else {
            t2 = t1;
            t1 = t0;
        }
    }
}

typedef struct {
    int initialized;
    int n_threads;
    pthread_t threads[MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    uint64_t gen;
    int done_cnt;

    int n_items;
    const int64_t *ids;
    const uint8_t * const *mmap_ptrs;
    int64_t rows_sh;
    int rb;
    const uint16_t *lut_u16;
    uint16_t *out_u16;
} ple_mmap_pool_t;

static ple_mmap_pool_t g_mp = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
};

static inline void gather_range(int start, int step, int n,
                                const int64_t *ids,
                                const uint8_t * const *mmap_ptrs,
                                int64_t rows_sh, int rb,
                                const uint16_t * __restrict__ lut,
                                uint16_t * __restrict__ out_u16) {
    for (int i = start; i < n; i += step) {
        const int pf = i + 4 * step;
        if (pf < n) {
            const int64_t gp = ids[pf];
            const int64_t shp = gp / rows_sh;
            const int64_t rowp = gp - shp * rows_sh;
            __builtin_prefetch(mmap_ptrs[shp] + (size_t)rowp * (size_t)rb, 0, 0);
        }
        const int64_t g = ids[i];
        const int64_t sh = g / rows_sh;
        const int64_t row = g - sh * rows_sh;
        const uint8_t * __restrict__ src = mmap_ptrs[sh] + (size_t)row * (size_t)rb;
        uint16_t * __restrict__ dst = out_u16 + (size_t)i * (size_t)rb;
        for (int j = 0; j < rb; j++) {
            dst[j] = lut[src[j]];
        }
    }
}

static void *mp_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&g_mp.mu);
        while (g_mp.gen == seen) pthread_cond_wait(&g_mp.cv_work, &g_mp.mu);
        seen = g_mp.gen;
        pthread_mutex_unlock(&g_mp.mu);

        gather_range(tid, g_mp.n_threads, g_mp.n_items,
                     g_mp.ids, g_mp.mmap_ptrs, g_mp.rows_sh, g_mp.rb,
                     g_mp.lut_u16, g_mp.out_u16);

        pthread_mutex_lock(&g_mp.mu);
        g_mp.done_cnt++;
        if (g_mp.done_cnt == g_mp.n_threads - 1) pthread_cond_signal(&g_mp.cv_done);
        pthread_mutex_unlock(&g_mp.mu);
    }
    return NULL;
}

void ple_pool_init(int n_threads) {
    if (g_mp.initialized) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    g_mp.n_threads = n_threads;
    for (int t = 1; t < n_threads; t++) {
        pthread_create(&g_mp.threads[t], NULL, mp_worker, (void *)(intptr_t)t);
    }
    g_mp.initialized = 1;
}

void ple_mmap_gather_u16(
    int n_tokens,
    const int64_t *tokens,
    int64_t t1_init,
    int64_t t2_init,
    const uint64_t *mult3,
    const int64_t *vs16,
    const int64_t *off16,
    const uint8_t * const *mmap_ptrs,
    const int32_t *shard_fds,
    const int64_t *shard_bases,
    int n_ram_shards,
    int64_t rows_sh,
    int rb,
    const uint16_t *lut_u16,
    uint16_t *out_u16,
    int do_fadvise
) {
    int64_t ids[512]; // up to 32 tokens * 16 heads
    int n_items = n_tokens * 16;
    ple_compute_ids(n_tokens, tokens, t1_init, t2_init, mult3, vs16, off16, ids);

    int cold_cnt = 0;
    if (do_fadvise) {
        for (int i = 0; i < n_items; i++) {
            int64_t g = ids[i];
            int64_t sh = g / rows_sh;
            if (sh >= n_ram_shards) {
                int64_t row = g - sh * rows_sh;
                posix_fadvise(shard_fds[sh], (off_t)(shard_bases[sh] + row * (int64_t)rb), rb, POSIX_FADV_WILLNEED);
                cold_cnt++;
            }
        }
    }

    if ((cold_cnt > 0 || n_items >= 64) && g_mp.initialized && g_mp.n_threads > 1) {
        pthread_mutex_lock(&g_mp.mu);
        g_mp.n_items = n_items;
        g_mp.ids = ids;
        g_mp.mmap_ptrs = mmap_ptrs;
        g_mp.rows_sh = rows_sh;
        g_mp.rb = rb;
        g_mp.lut_u16 = lut_u16;
        g_mp.out_u16 = out_u16;
        g_mp.done_cnt = 0;
        g_mp.gen++;
        pthread_cond_broadcast(&g_mp.cv_work);
        pthread_mutex_unlock(&g_mp.mu);

        gather_range(0, g_mp.n_threads, n_items, ids, mmap_ptrs, rows_sh, rb, lut_u16, out_u16);

        pthread_mutex_lock(&g_mp.mu);
        while (g_mp.done_cnt < g_mp.n_threads - 1) pthread_cond_wait(&g_mp.cv_done, &g_mp.mu);
        pthread_mutex_unlock(&g_mp.mu);
    } else {
        gather_range(0, 1, n_items, ids, mmap_ptrs, rows_sh, rb, lut_u16, out_u16);
    }
}


void ple_mmap_gather_batch_u16(
    int B,
    int R,
    const int64_t *tokens_br,
    const int64_t *t1_b,
    const int64_t *t2_b,
    const uint64_t *mult3,
    const int64_t *vs16,
    const int64_t *off16,
    const uint8_t * const *mmap_ptrs,
    const int32_t *shard_fds,
    const int64_t *shard_bases,
    int n_ram_shards,
    int64_t rows_sh,
    int rb,
    const uint16_t *lut_u16,
    uint16_t *out_u16,
    int do_fadvise
) {
    int n_items = B * R * 16;
    int64_t ids_stack[4096];
    int64_t *ids = (n_items <= 4096) ? ids_stack : (int64_t *)malloc((size_t)n_items * sizeof(int64_t));
    for (int b = 0; b < B; b++) {
        ple_compute_ids(R, tokens_br + (size_t)b * R, t1_b[b], t2_b[b], mult3, vs16, off16, ids + (size_t)b * R * 16);
    }

    int cold_cnt = 0;
    if (do_fadvise) {
        for (int i = 0; i < n_items; i++) {
            int64_t g = ids[i];
            int64_t sh = g / rows_sh;
            if (sh >= n_ram_shards) {
                int64_t row = g - sh * rows_sh;
                posix_fadvise(shard_fds[sh], (off_t)(shard_bases[sh] + row * (int64_t)rb), rb, POSIX_FADV_WILLNEED);
                cold_cnt++;
            }
        }
    }

    if ((cold_cnt > 0 || n_items >= 64) && g_mp.initialized && g_mp.n_threads > 1) {
        pthread_mutex_lock(&g_mp.mu);
        g_mp.n_items = n_items;
        g_mp.ids = ids;
        g_mp.mmap_ptrs = mmap_ptrs;
        g_mp.rows_sh = rows_sh;
        g_mp.rb = rb;
        g_mp.lut_u16 = lut_u16;
        g_mp.out_u16 = out_u16;
        g_mp.done_cnt = 0;
        g_mp.gen++;
        pthread_cond_broadcast(&g_mp.cv_work);
        pthread_mutex_unlock(&g_mp.mu);

        gather_range(0, g_mp.n_threads, n_items, ids, mmap_ptrs, rows_sh, rb, lut_u16, out_u16);

        pthread_mutex_lock(&g_mp.mu);
        while (g_mp.done_cnt < g_mp.n_threads - 1) pthread_cond_wait(&g_mp.cv_done, &g_mp.mu);
        pthread_mutex_unlock(&g_mp.mu);
    } else {
        gather_range(0, 1, n_items, ids, mmap_ptrs, rows_sh, rb, lut_u16, out_u16);
    }
    if (ids != ids_stack) free(ids);
}

// ============================================================================
// Q4_PLE_FAST_V2: Barrett fast-div + pread() on cold shards (0 mmap PTE faults)
// + 8-physical-core atomic spin-barrier pool with futex fallback + u8 batch gather
// ============================================================================

typedef struct {
    int64_t vs[16];
    uint64_t vs_inv[16];
    int64_t rows_sh;
    uint64_t rows_sh_inv;
    int valid;
} ple_barrett_t;

static ple_barrett_t g_barrett = { .valid = 0 };

static inline uint64_t barrett_inv64(uint64_t d) {
    return (d >= 2ULL) ? (uint64_t)(((__uint128_t)1 << 64) / d) : 0ULL;
}

static inline void barrett_prepare(const int64_t *vs16, int64_t rows_sh) {
    if (__builtin_expect(g_barrett.valid && g_barrett.rows_sh == rows_sh &&
                         memcmp(g_barrett.vs, vs16, 16 * sizeof(int64_t)) == 0, 1)) {
        return;
    }
    for (int hd = 0; hd < 16; hd++) {
        g_barrett.vs[hd] = vs16[hd];
        g_barrett.vs_inv[hd] = barrett_inv64((uint64_t)vs16[hd]);
    }
    g_barrett.rows_sh = rows_sh;
    g_barrett.rows_sh_inv = barrett_inv64((uint64_t)rows_sh);
    g_barrett.valid = 1;
}

// Exact floor modulo for signed int64_t x and positive int64_t d >= 1 (matches Python/numpy).
// Proof: for 0 <= ax <= 2^63 and 2 <= d < 2^63, m = floor(2^64/d) satisfies
// floor(ax/d) - 1 <= (ax*m)>>64 <= floor(ax/d), so rem = ax - q*d is in [0, 2d).
static inline int64_t barrett_floor_mod_s64(int64_t x, uint64_t d, uint64_t inv) {
    if (__builtin_expect(d <= 1ULL, 0)) return 0;
    uint64_t ax = (x < 0) ? ((uint64_t)(-(x + 1)) + 1ULL) : (uint64_t)x;
    uint64_t q = (uint64_t)(((__uint128_t)ax * inv) >> 64);
    uint64_t rem = ax - q * d;
    if (rem >= d) rem -= d;
    if (x < 0) {
        return (rem == 0ULL) ? 0LL : (int64_t)(d - rem);
    }
    return (int64_t)rem;
}

// Exact divmod for non-negative g (0 <= g < 2^63) and d >= 1.
static inline void barrett_divmod_u64(uint64_t g, uint64_t d, uint64_t inv,
                                      uint64_t *out_q, uint64_t *out_r) {
    if (__builtin_expect(d <= 1ULL, 0)) {
        *out_q = g;
        *out_r = 0ULL;
        return;
    }
    uint64_t q = (uint64_t)(((__uint128_t)g * inv) >> 64);
    uint64_t r = g - q * d;
    if (r >= d) {
        r -= d;
        q++;
    }
    *out_q = q;
    *out_r = r;
}

void ple_compute_ids_v2(
    int n_tokens,
    const int64_t *tokens,
    int64_t t1_init,
    int64_t t2_init,
    const uint64_t *mult3,
    const int64_t *vs16,
    const int64_t *off16,
    int64_t *out_ids // [n_tokens * 16]
) {
    barrett_prepare(vs16, g_barrett.valid ? g_barrett.rows_sh : 2);
    int64_t t1 = t1_init;
    int64_t t2 = t2_init;
    const uint64_t m0 = mult3[0], m1 = mult3[1], m2 = mult3[2];
    const uint64_t *vs_inv = g_barrett.vs_inv;
    for (int i = 0; i < n_tokens; i++) {
        int64_t t0 = tokens[i];
        uint64_t x0 = (uint64_t)t0 * m0;
        int64_t mix2 = (int64_t)(x0 ^ ((uint64_t)t1 * m1));
        int64_t mix3 = (int64_t)((uint64_t)mix2 ^ ((uint64_t)t2 * m2));
        int64_t *dst = out_ids + i * 16;
        for (int hd = 0; hd < 8; hd++) {
            dst[hd] = barrett_floor_mod_s64(mix2, (uint64_t)vs16[hd], vs_inv[hd]) + off16[hd];
        }
        for (int hd = 8; hd < 16; hd++) {
            dst[hd] = barrett_floor_mod_s64(mix3, (uint64_t)vs16[hd], vs_inv[hd]) + off16[hd];
        }
        if (t0 == PLE_EOS) {
            t2 = PLE_EOS;
            t1 = PLE_EOS;
        } else {
            t2 = t1;
            t1 = t0;
        }
    }
}

static inline void futex_wait_u32(_Atomic uint32_t *addr, uint32_t expected) {
    syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAIT_PRIVATE, expected, NULL, NULL, 0);
}

static inline void futex_wake_u32(_Atomic uint32_t *addr, int count) {
    syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAKE_PRIVATE, count, NULL, NULL, 0);
}

static inline void pread_full(int fd, void *buf, size_t nbytes, off_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, off + (off_t)done);
        if (__builtin_expect(r > 0, 1)) {
            done += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
}

typedef struct {
    int initialized;
    int n_threads;
    pthread_t threads[MAX_THREADS];

    // Job parameters (written by main before release-store of gen)
    int mode; // 0 = u16 LUT, 1 = raw u8
    int n_items;
    const int64_t *ids;
    const uint8_t * const *mmap_ptrs;
    const int32_t *shard_fds;
    const int64_t *shard_bases;
    int n_ram_shards;
    uint64_t rows_sh;
    uint64_t rows_sh_inv;
    int rb;
    const uint16_t *lut_u16;
    uint16_t *out_u16;
    uint8_t *out_u8;

    __attribute__((aligned(64))) _Atomic uint32_t gen;
    __attribute__((aligned(64))) _Atomic int32_t sleeping;
    __attribute__((aligned(64))) _Atomic uint32_t done_cnt;
    __attribute__((aligned(64))) _Atomic int32_t main_waiting;
} ple_pool_v2_t;

static ple_pool_v2_t g_mp2 = { 0 };

static inline void gather_chunk_v2_u16(
    int i0, int i1,
    const int64_t *ids,
    const uint8_t * const *mmap_ptrs,
    const int32_t *shard_fds,
    const int64_t *shard_bases,
    uint64_t n_ram_shards,
    uint64_t rows_sh,
    uint64_t rows_sh_inv,
    int rb,
    const uint16_t * __restrict__ lut,
    uint16_t * __restrict__ out_u16
) {
    uint8_t tmp_stack[512];
    uint8_t *tmp = (rb <= 512) ? tmp_stack : (uint8_t *)malloc((size_t)rb);
    for (int i = i0; i < i1; i++) {
        const int pf = i + 4;
        if (pf < i1) {
            uint64_t shp, rowp;
            barrett_divmod_u64((uint64_t)ids[pf], rows_sh, rows_sh_inv, &shp, &rowp);
            if (shp < n_ram_shards) {
                __builtin_prefetch(mmap_ptrs[shp] + (size_t)rowp * (size_t)rb, 0, 0);
            }
        }
        uint64_t sh, row;
        barrett_divmod_u64((uint64_t)ids[i], rows_sh, rows_sh_inv, &sh, &row);
        uint16_t * __restrict__ dst = out_u16 + (size_t)i * (size_t)rb;
        const uint8_t * __restrict__ src;
        if (__builtin_expect(sh < n_ram_shards, 1)) {
            src = mmap_ptrs[sh] + (size_t)row * (size_t)rb;
        } else {
            pread_full(shard_fds[sh], tmp, (size_t)rb,
                       (off_t)(shard_bases[sh] + (int64_t)(row * (uint64_t)rb)));
            src = tmp;
        }
        int j = 0;
        for (; j + 4 <= rb; j += 4) {
            dst[j + 0] = lut[src[j + 0]];
            dst[j + 1] = lut[src[j + 1]];
            dst[j + 2] = lut[src[j + 2]];
            dst[j + 3] = lut[src[j + 3]];
        }
        for (; j < rb; j++) {
            dst[j] = lut[src[j]];
        }
    }
    if (tmp != tmp_stack) free(tmp);
}

static inline void gather_chunk_v2_u8(
    int i0, int i1,
    const int64_t *ids,
    const uint8_t * const *mmap_ptrs,
    const int32_t *shard_fds,
    const int64_t *shard_bases,
    uint64_t n_ram_shards,
    uint64_t rows_sh,
    uint64_t rows_sh_inv,
    int rb,
    uint8_t * __restrict__ out_u8
) {
    for (int i = i0; i < i1; i++) {
        const int pf = i + 4;
        if (pf < i1) {
            uint64_t shp, rowp;
            barrett_divmod_u64((uint64_t)ids[pf], rows_sh, rows_sh_inv, &shp, &rowp);
            if (shp < n_ram_shards) {
                __builtin_prefetch(mmap_ptrs[shp] + (size_t)rowp * (size_t)rb, 0, 0);
            }
        }
        uint64_t sh, row;
        barrett_divmod_u64((uint64_t)ids[i], rows_sh, rows_sh_inv, &sh, &row);
        uint8_t * __restrict__ dst = out_u8 + (size_t)i * (size_t)rb;
        if (__builtin_expect(sh < n_ram_shards, 1)) {
            memcpy(dst, mmap_ptrs[sh] + (size_t)row * (size_t)rb, (size_t)rb);
        } else {
            pread_full(shard_fds[sh], dst, (size_t)rb,
                       (off_t)(shard_bases[sh] + (int64_t)(row * (uint64_t)rb)));
        }
    }
}

static inline void v2_run_slice(int tid) {
    const int nt = g_mp2.n_threads;
    const int n = g_mp2.n_items;
    const int per = n / nt;
    const int rem = n - per * nt;
    const int i0 = tid * per + (tid < rem ? tid : rem);
    const int i1 = i0 + per + (tid < rem ? 1 : 0);
    if (i0 >= i1) return;
    if (g_mp2.mode == 1) {
        gather_chunk_v2_u8(i0, i1, g_mp2.ids, g_mp2.mmap_ptrs, g_mp2.shard_fds, g_mp2.shard_bases,
                           (uint64_t)g_mp2.n_ram_shards, g_mp2.rows_sh, g_mp2.rows_sh_inv,
                           g_mp2.rb, g_mp2.out_u8);
    } else {
        gather_chunk_v2_u16(i0, i1, g_mp2.ids, g_mp2.mmap_ptrs, g_mp2.shard_fds, g_mp2.shard_bases,
                            (uint64_t)g_mp2.n_ram_shards, g_mp2.rows_sh, g_mp2.rows_sh_inv,
                            g_mp2.rb, g_mp2.lut_u16, g_mp2.out_u16);
    }
}

static void *mp2_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint32_t seen = 0u;
    const uint32_t target = (uint32_t)(g_mp2.n_threads - 1);
    for (;;) {
        uint32_t g;
        int spins = 0;
        while ((g = atomic_load_explicit(&g_mp2.gen, memory_order_acquire)) == seen) {
            if (spins < 4000) {
                _mm_pause();
                spins++;
            } else {
                atomic_fetch_add_explicit(&g_mp2.sleeping, 1, memory_order_seq_cst);
                g = atomic_load_explicit(&g_mp2.gen, memory_order_acquire);
                if (g == seen) {
                    futex_wait_u32(&g_mp2.gen, seen);
                }
                atomic_fetch_sub_explicit(&g_mp2.sleeping, 1, memory_order_relaxed);
                spins = 0;
            }
        }
        seen = g;

        v2_run_slice(tid);

        uint32_t d = atomic_fetch_add_explicit(&g_mp2.done_cnt, 1u, memory_order_acq_rel) + 1u;
        if (d == target) {
            atomic_thread_fence(memory_order_seq_cst);
            if (atomic_load_explicit(&g_mp2.main_waiting, memory_order_acquire)) {
                futex_wake_u32(&g_mp2.done_cnt, 1);
            }
        }
    }
    return NULL;
}

static int discover_phys_cpus(int *out_cpus, int max_out) {
    int n_online = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (n_online < 1) n_online = 1;
    if (n_online > 256) n_online = 256;
    uint8_t seen_first[256];
    memset(seen_first, 0, sizeof(seen_first));
    int cnt = 0;
    for (int c = 0; c < n_online && cnt < max_out; c++) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        FILE *fp = fopen(path, "r");
        int first = c;
        if (fp) {
            if (fscanf(fp, "%d", &first) != 1) first = c;
            fclose(fp);
        }
        if (first >= 0 && first < 256 && !seen_first[first]) {
            seen_first[first] = 1;
            out_cpus[cnt++] = first;
        }
    }
    if (cnt == 0) {
        for (int c = 0; c < max_out && c < n_online; c++) out_cpus[cnt++] = c;
    }
    return cnt;
}

void ple_pool_init_v2(int n_threads) {
    if (g_mp2.initialized) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    g_mp2.n_threads = n_threads;
    atomic_store_explicit(&g_mp2.gen, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_mp2.sleeping, 0, memory_order_relaxed);
    atomic_store_explicit(&g_mp2.done_cnt, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_mp2.main_waiting, 0, memory_order_relaxed);

    int phys[MAX_THREADS];
    int n_phys = discover_phys_cpus(phys, MAX_THREADS);
    for (int t = 1; t < n_threads; t++) {
        pthread_create(&g_mp2.threads[t], NULL, mp2_worker, (void *)(intptr_t)t);
        if (n_phys > 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(phys[t % n_phys], &set);
            pthread_setaffinity_np(g_mp2.threads[t], sizeof(set), &set);
        }
    }
    g_mp2.initialized = 1;
}

static void dispatch_v2_gather(
    int mode,
    int n_items,
    const int64_t *ids,
    const uint8_t * const *mmap_ptrs,
    const int32_t *shard_fds,
    const int64_t *shard_bases,
    int n_ram_shards,
    uint64_t rows_sh,
    uint64_t rows_sh_inv,
    int rb,
    const uint16_t *lut_u16,
    uint16_t *out_u16,
    uint8_t *out_u8,
    int do_fadvise
) {
    int cold_cnt = 0;
    if (do_fadvise && n_ram_shards < MAX_SHARDS) {
        const uint64_t n_ram_u = (uint64_t)(n_ram_shards > 0 ? n_ram_shards : 0);
        for (int i = 0; i < n_items; i++) {
            uint64_t sh, row;
            barrett_divmod_u64((uint64_t)ids[i], rows_sh, rows_sh_inv, &sh, &row);
            if (sh >= n_ram_u) {
                posix_fadvise(shard_fds[sh], (off_t)(shard_bases[sh] + (int64_t)(row * (uint64_t)rb)),
                              rb, POSIX_FADV_WILLNEED);
                cold_cnt++;
            }
        }
    }

    if ((cold_cnt > 0 || n_items >= 64) && g_mp2.initialized && g_mp2.n_threads > 1) {
        g_mp2.mode = mode;
        g_mp2.n_items = n_items;
        g_mp2.ids = ids;
        g_mp2.mmap_ptrs = mmap_ptrs;
        g_mp2.shard_fds = shard_fds;
        g_mp2.shard_bases = shard_bases;
        g_mp2.n_ram_shards = n_ram_shards > 0 ? n_ram_shards : 0;
        g_mp2.rows_sh = rows_sh;
        g_mp2.rows_sh_inv = rows_sh_inv;
        g_mp2.rb = rb;
        g_mp2.lut_u16 = lut_u16;
        g_mp2.out_u16 = out_u16;
        g_mp2.out_u8 = out_u8;

        atomic_store_explicit(&g_mp2.done_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&g_mp2.main_waiting, 0, memory_order_relaxed);
        uint32_t new_gen = atomic_load_explicit(&g_mp2.gen, memory_order_relaxed) + 1u;
        atomic_store_explicit(&g_mp2.gen, new_gen, memory_order_release);
        atomic_thread_fence(memory_order_seq_cst);
        if (atomic_load_explicit(&g_mp2.sleeping, memory_order_acquire) > 0) {
            futex_wake_u32(&g_mp2.gen, INT_MAX);
        }

        v2_run_slice(0);

        const uint32_t target = (uint32_t)(g_mp2.n_threads - 1);
        int spins = 0;
        for (;;) {
            uint32_t d = atomic_load_explicit(&g_mp2.done_cnt, memory_order_acquire);
            if (d >= target) break;
            if (spins < 50000) {
                _mm_pause();
                spins++;
            } else {
                atomic_store_explicit(&g_mp2.main_waiting, 1, memory_order_seq_cst);
                d = atomic_load_explicit(&g_mp2.done_cnt, memory_order_acquire);
                if (d < target) {
                    futex_wait_u32(&g_mp2.done_cnt, d);
                }
                atomic_store_explicit(&g_mp2.main_waiting, 0, memory_order_relaxed);
                spins = 0;
            }
        }
    } else {
        const uint64_t n_ram_u = (uint64_t)(n_ram_shards > 0 ? n_ram_shards : 0);
        if (mode == 1) {
            gather_chunk_v2_u8(0, n_items, ids, mmap_ptrs, shard_fds, shard_bases,
                               n_ram_u, rows_sh, rows_sh_inv, rb, out_u8);
        } else {
            gather_chunk_v2_u16(0, n_items, ids, mmap_ptrs, shard_fds, shard_bases,
                                n_ram_u, rows_sh, rows_sh_inv, rb, lut_u16, out_u16);
        }
    }
}

void ple_mmap_gather_u16_v2(
    int n_tokens,
    const int64_t *tokens,
    int64_t t1_init,
    int64_t t2_init,
    const uint64_t *mult3,
    const int64_t *vs16,
    const int64_t *off16,
    const uint8_t * const *mmap_ptrs,
    const int32_t *shard_fds,
    const int64_t *shard_bases,
    int n_ram_shards,
    int64_t rows_sh,
    int rb,
    const uint16_t *lut_u16,
    uint16_t *out_u16,
    int do_fadvise
) {
    barrett_prepare(vs16, rows_sh);
    int64_t ids[512];
    int n_items = n_tokens * 16;
    ple_compute_ids_v2(n_tokens, tokens, t1_init, t2_init, mult3, vs16, off16, ids);
    dispatch_v2_gather(0, n_items, ids, mmap_ptrs, shard_fds, shard_bases,
                       n_ram_shards, (uint64_t)rows_sh, g_barrett.rows_sh_inv,
                       rb, lut_u16, out_u16, NULL, do_fadvise);
}

void ple_mmap_gather_batch_u16_v2(
    int B,
    int R,
    const int64_t *tokens_br,
    const int64_t *t1_b,
    const int64_t *t2_b,
    const uint64_t *mult3,
    const int64_t *vs16,
    const int64_t *off16,
    const uint8_t * const *mmap_ptrs,
    const int32_t *shard_fds,
    const int64_t *shard_bases,
    int n_ram_shards,
    int64_t rows_sh,
    int rb,
    const uint16_t *lut_u16,
    uint16_t *out_u16,
    int do_fadvise
) {
    if (B <= 0 || R <= 0) return;
    int n_items = B * R * 16;
    barrett_prepare(vs16, rows_sh);
    int64_t ids_stack[4096];
    int64_t *ids = (n_items <= 4096) ? ids_stack : (int64_t *)malloc((size_t)n_items * sizeof(int64_t));
    for (int b = 0; b < B; b++) {
        ple_compute_ids_v2(R, tokens_br + (size_t)b * R, t1_b[b], t2_b[b],
                           mult3, vs16, off16, ids + (size_t)b * R * 16);
    }
    dispatch_v2_gather(0, n_items, ids, mmap_ptrs, shard_fds, shard_bases,
                       n_ram_shards, (uint64_t)rows_sh, g_barrett.rows_sh_inv,
                       rb, lut_u16, out_u16, NULL, do_fadvise);
    if (ids != ids_stack) free(ids);
}

void ple_mmap_gather_batch_u8(
    int B,
    int R,
    const int64_t *tokens_br,
    const int64_t *t1_b,
    const int64_t *t2_b,
    const uint64_t *mult3,
    const int64_t *vs16,
    const int64_t *off16,
    const uint8_t * const *mmap_ptrs,
    const int32_t *shard_fds,
    const int64_t *shard_bases,
    int n_ram_shards,
    int64_t rows_sh,
    int rb,
    uint8_t *out_u8,
    int do_fadvise
) {
    if (B <= 0 || R <= 0) return;
    int n_items = B * R * 16;
    barrett_prepare(vs16, rows_sh);
    int64_t ids_stack[4096];
    int64_t *ids = (n_items <= 4096) ? ids_stack : (int64_t *)malloc((size_t)n_items * sizeof(int64_t));
    for (int b = 0; b < B; b++) {
        ple_compute_ids_v2(R, tokens_br + (size_t)b * R, t1_b[b], t2_b[b],
                           mult3, vs16, off16, ids + (size_t)b * R * 16);
    }
    dispatch_v2_gather(1, n_items, ids, mmap_ptrs, shard_fds, shard_bases,
                       n_ram_shards, (uint64_t)rows_sh, g_barrett.rows_sh_inv,
                       rb, NULL, NULL, out_u8, do_fadvise);
    if (ids != ids_stack) free(ids);
}

void ple_prefault_shard(const uint8_t *ptr, size_t nbytes, volatile uint64_t *sink) {
    uint64_t acc = 0;
    for (size_t i = 0; i < nbytes; i += 4096) {
        acc += ptr[i];
    }
    *sink = acc;
}

void fast_walk_hproj(
    int S,
    int K,
    int R,
    const int32_t *ids_n,    // [S * K]
    const float *vals_n,     // [S * K]
    const float *hp_n,       // [S * R]
    const uint16_t *pred_u16,// [V * R]
    const uint16_t *succ_u16,// [V * R]
    int32_t anchor,
    int32_t *out_tokens      // [S]
) {
    float p_vec[512]; // R <= 512 (256)
    int32_t prev_id = anchor;
    for (int e = 0; e < S; e++) {
        const uint16_t *pr = pred_u16 + (size_t)prev_id * (size_t)R;
        const float *hp = hp_n + (size_t)e * (size_t)R;
        for (int r = 0; r < R; r++) {
            p_vec[r] = bf16_to_f32(pr[r]) * hp[r];
        }
        int best_k = 0;
        float best_score = -1e30f;
        const int32_t *ek_ids = ids_n + (size_t)e * (size_t)K;
        const float *ek_vals = vals_n + (size_t)e * (size_t)K;
        for (int k = 0; k < K; k++) {
            const uint16_t *sr = succ_u16 + (size_t)ek_ids[k] * (size_t)R;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int r = 0; r < R; r += 4) {
                s0 += bf16_to_f32(sr[r + 0]) * p_vec[r + 0];
                s1 += bf16_to_f32(sr[r + 1]) * p_vec[r + 1];
                s2 += bf16_to_f32(sr[r + 2]) * p_vec[r + 2];
                s3 += bf16_to_f32(sr[r + 3]) * p_vec[r + 3];
            }
            float ed = (s0 + s1) + (s2 + s3);
            float score = f32_to_bf16_round(ed) + ek_vals[k];
            if (k == 0 || score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        prev_id = ek_ids[best_k];
        out_tokens[e] = prev_id;
    }
}

void fast_walk_ag_hproj(
    int nd,
    int S,
    int TK,
    int R,
    const uint32_t *rc_ag,   // [nd * S * (2 * TK)]
    const float *hp_n,       // [S * R]
    const uint16_t *pred_u16,// [V * R]
    const uint16_t *succ_u16,// [V * R]
    int32_t v_stride,        // self.lmh.V
    int32_t anchor,
    int32_t *out_tokens      // [S]
) {
    float p_vec[512];
    int32_t best_ids[64];
    float best_vals[64];
    int32_t prev_id = anchor;
    const int row_w = 2 * TK;
    for (int e = 0; e < S; e++) {
        const int tot = nd * TK;
        int32_t cand_id[64];
        float cand_val[64];
        for (int c = 0; c < nd; c++) {
            const uint32_t *rp = rc_ag + ((size_t)c * (size_t)S + (size_t)e) * (size_t)row_w;
            const int32_t off = c * v_stride;
            for (int k = 0; k < TK; k++) {
                float fv;
                uint32_t vb = rp[k];
                memcpy(&fv, &vb, sizeof(fv));
                cand_val[c * TK + k] = fv;
                cand_id[c * TK + k] = (int32_t)rp[TK + k] + off;
            }
        }
        for (int k = 0; k < TK; k++) {
            int bi = k;
            for (int j = k + 1; j < tot; j++) {
                if (cand_val[j] > cand_val[bi]) bi = j;
            }
            if (bi != k) {
                float tv = cand_val[k]; cand_val[k] = cand_val[bi]; cand_val[bi] = tv;
                int32_t ti = cand_id[k]; cand_id[k] = cand_id[bi]; cand_id[bi] = ti;
            }
            best_ids[k] = cand_id[k];
            best_vals[k] = cand_val[k];
        }

        const uint16_t *pr = pred_u16 + (size_t)prev_id * (size_t)R;
        const float *hp = hp_n + (size_t)e * (size_t)R;
        for (int r = 0; r < R; r++) {
            p_vec[r] = bf16_to_f32(pr[r]) * hp[r];
        }
        int best_k = 0;
        float best_score = -1e30f;
        for (int k = 0; k < TK; k++) {
            const uint16_t *sr = succ_u16 + (size_t)best_ids[k] * (size_t)R;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int r = 0; r < R; r += 4) {
                s0 += bf16_to_f32(sr[r + 0]) * p_vec[r + 0];
                s1 += bf16_to_f32(sr[r + 1]) * p_vec[r + 1];
                s2 += bf16_to_f32(sr[r + 2]) * p_vec[r + 2];
                s3 += bf16_to_f32(sr[r + 3]) * p_vec[r + 3];
            }
            float ed = (s0 + s1) + (s2 + s3);
            float score = f32_to_bf16_round(ed) + best_vals[k];
            if (k == 0 || score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        prev_id = best_ids[best_k];
        out_tokens[e] = prev_id;
    }
}

void fast_walk_ag_hproj_u16(
    int nd,
    int S,
    int TK,
    int R,
    const uint32_t *rc_ag,   // [nd * S * (2 * TK)]
    const uint16_t *hp_u16,  // [S * R] bfloat16 bits
    const uint16_t *pred_u16,// [V * R]
    const uint16_t *succ_u16,// [V * R]
    int32_t v_stride,        // self.lmh.V
    int32_t anchor,
    int32_t *out_tokens      // [S]
) {
    float p_vec[512];
    int32_t best_ids[64];
    float best_vals[64];
    int32_t prev_id = anchor;
    const int row_w = 2 * TK;
    for (int e = 0; e < S; e++) {
        const int tot = nd * TK;
        int32_t cand_id[64];
        float cand_val[64];
        for (int c = 0; c < nd; c++) {
            const uint32_t *rp = rc_ag + ((size_t)c * (size_t)S + (size_t)e) * (size_t)row_w;
            const int32_t off = c * v_stride;
            for (int k = 0; k < TK; k++) {
                float fv;
                uint32_t vb = rp[k];
                memcpy(&fv, &vb, sizeof(fv));
                cand_val[c * TK + k] = fv;
                cand_id[c * TK + k] = (int32_t)rp[TK + k] + off;
            }
        }
        for (int k = 0; k < TK; k++) {
            int bi = k;
            for (int j = k + 1; j < tot; j++) {
                if (cand_val[j] > cand_val[bi]) bi = j;
            }
            if (bi != k) {
                float tv = cand_val[k]; cand_val[k] = cand_val[bi]; cand_val[bi] = tv;
                int32_t ti = cand_id[k]; cand_id[k] = cand_id[bi]; cand_id[bi] = ti;
            }
            best_ids[k] = cand_id[k];
            best_vals[k] = cand_val[k];
        }

        const uint16_t *pr = pred_u16 + (size_t)prev_id * (size_t)R;
        const uint16_t *hp = hp_u16 + (size_t)e * (size_t)R;
        for (int r = 0; r < R; r++) {
            p_vec[r] = bf16_to_f32(pr[r]) * bf16_to_f32(hp[r]);
        }
        int best_k = 0;
        float best_score = -1e30f;
        for (int k = 0; k < TK; k++) {
            const uint16_t *sr = succ_u16 + (size_t)best_ids[k] * (size_t)R;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int r = 0; r < R; r += 4) {
                s0 += bf16_to_f32(sr[r + 0]) * p_vec[r + 0];
                s1 += bf16_to_f32(sr[r + 1]) * p_vec[r + 1];
                s2 += bf16_to_f32(sr[r + 2]) * p_vec[r + 2];
                s3 += bf16_to_f32(sr[r + 3]) * p_vec[r + 3];
            }
            float ed = (s0 + s1) + (s2 + s3);
            float score = f32_to_bf16_round(ed) + best_vals[k];
            if (k == 0 || score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        prev_id = best_ids[best_k];
        out_tokens[e] = prev_id;
    }
}
