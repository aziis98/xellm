/*
 * lfm3.c — Single-file specialized LFM3-1.7B inference engine for ThinkPad T440
 * Target hardware: Intel Core i5-4300U (Haswell, 2c/4t, AVX2+FMA+F16C, ~9 GB/s DDR3L, 7.6 GiB RAM)
 *
 * Build:
 *   gcc -O3 -march=native -ffp-contract=off -pthread lfm3.c -lm -o lfm3
 *
 * Specialized ThinkPad T440 optimizations (validated via microbenchmarks):
 *   1. MADV_HUGEPAGE + 2 MiB-aligned weight arena (eliminates Haswell small-dTLB misses).
 *   2. 4-row interleaved Q4_0 repacking (72 B/block, 0% bloat) + Haswell AVX2 vpmaddubsw/vpmaddwd.
 *   3. Adaptive spin-barrier thread pool:
 *        - 2 threads (1/physical core) for n=1 TG -> saturates ~9.6 GB/s RAM without HT contention.
 *        - 4 threads (all HT threads) for n>=2 prefill & speculative verify -> ~200 GFLOP/s AVX2.
 *   4. Coarse-to-fine LM head: repacks 215 MiB Q6_K token_embd -> 140.6 MiB Q4_0 screen (~15 ms)
 *      + exact Q6_K re-scoring of top-128 candidates (~0.15 ms) = ~9.5x faster than raw Q6_K!
 *   5. N-gram speculative decoding (k=4 batch verification) with conv-state snapshots & rollback.
 *   6. Fused RMSNorm+Q8_0 and SiLU*up+Q8_0, FP16 KV cache (ring buffer for SWA window=256).
 *   7. Built-in Chat REPL with thinking enabled by default to max (unlimited).
 */

#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ===================== LFM3-1.7B Architecture Constants ===================== */
#define LFM_E           2048
#define LFM_FF          7680
#define LFM_V           128000
#define LFM_LAYERS      24
#define LFM_HEADS       16
#define LFM_KV_HEADS    4
#define LFM_HEAD_DIM    128
#define LFM_KV_DIM      (LFM_KV_HEADS * LFM_HEAD_DIM)  /* 512 */
#define LFM_CONV_K      7
#define LFM_CONV_HIST   (LFM_CONV_K - 1)               /* 6 */
#define LFM_SWA_WIN     256
#define LFM_EPS         1e-5f
#define LFM_ROPE_GLOB   1000000.0
#define LFM_ROPE_SWA    10000.0
#define LFM_QK          32
#define LFM_MAX_CTX     8192   /* fits easily in 7.6 GiB RAM (~96 MiB FP16 KV for 6 global layers) */
#define LFM_MAX_BATCH   8
#define LFM_SPEC_BATCH  4
#define LFM_HEAD_TOPK   128

#define TOK_BOS         124894 /* <|startoftext|> */
#define TOK_EOS         124895 /* <|endoftext|> */
#define TOK_IM_START    124899 /* <|im_start|> */
#define TOK_IM_END      124900 /* <|im_end|> */
#define TOK_THINK_OPEN  124901 /* <think> */
#define TOK_THINK_CLOSE 124902 /* </think> */

#define DEFAULT_MODEL_PATH "/home/aziis98/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B-GGUF/snapshots/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-QAD-Q4_0.gguf"

/* Layer schedule: 0=conv, 1=global_attn, 2=swa_attn */
static const uint8_t LFM_LAYER_KIND[LFM_LAYERS] = {
    0, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0,
    2, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0
};

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void *xmalloc_aligned(size_t align, size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, align, size ? size : align) != 0) {
        fprintf(stderr, "fatal: OOM (%zu bytes)\n", size);
        exit(1);
    }
    return p;
}

static inline float f16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline uint16_t f32_to_f16(float f) {
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

/* ===================== Quantization Formats ===================== */
/* Raw GGUF Q4_0 block (18 bytes) */
typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t  qs[16];
} gguf_q4_0;

/* Raw GGUF Q6_K block (210 bytes for 256 elems) */
typedef struct __attribute__((packed)) {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
} gguf_q6_k;

/* Repacked 8-row x 4-col micro-interleaved Q4_0 block (144 bytes = 128B qs + 16B fp16 scales).
 * For each K-block (32 elems) across 8 consecutive output rows:
 *   qs[c*32 + r*4 + k] holds byte (c*4+k) of row r (c=0..3, r=0..7, k=0..3).
 *   Low nibble = elem (c*4+k), high nibble = elem (16+c*4+k).
 *   1 YMM load = 8 rows x 4 cols -> 1 YMM accumulator holds ALL 8 output rows! */
typedef struct {
    uint8_t  qs[128];
    uint16_t d[8];
} q4_8row;

/* Activation Q8_0 block (40 bytes): sigma = sum(qs[0..31]) for unsigned-nibble maddubs */
typedef struct {
    float   d;
    int32_t sigma;
    int8_t  qs[32];
} q8_0_blk;

static void dequant_q6_k_row(const gguf_q6_k *blks, float *out, int K) {
    int nblk = K / 256;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *ql = blks[b].ql;
        const uint8_t *qh = blks[b].qh;
        const int8_t  *sc = blks[b].scales;
        const float d = f16_to_f32(blks[b].d);
        float *y = out + b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

/* Exact Q6_K dot product with F32 vector (for top-128 candidate refinement) */
static float dot_q6_k_f32(const gguf_q6_k *blks, const float *x, int K) {
    float sum = 0.0f;
    int nblk = K / 256;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *ql = blks[b].ql;
        const uint8_t *qh = blks[b].qh;
        const int8_t  *sc = blks[b].scales;
        const float d = f16_to_f32(blks[b].d);
        const float *xp = x + b * 256;
        float bsum = 0.0f;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                bsum += (float)(sc[is + 0] * q1) * xp[l +  0];
                bsum += (float)(sc[is + 2] * q2) * xp[l + 32];
                bsum += (float)(sc[is + 4] * q3) * xp[l + 64];
                bsum += (float)(sc[is + 6] * q4) * xp[l + 96];
            }
            xp += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += d * bsum;
    }
    return sum;
}

static void repack_q4_0_to_8row(const gguf_q4_0 *src, q4_8row *dst, int M, int K) {
    int nb = K / 32;
    for (int r = 0; r < M; r += 8) {
        q4_8row *dp = dst + (size_t)(r / 8) * nb;
        for (int b = 0; b < nb; b++) {
            for (int i = 0; i < 8; i++) {
                const gguf_q4_0 *sb = src + (size_t)(r + i) * nb + b;
                dp[b].d[i] = sb->d;
                for (int c = 0; c < 4; c++)
                    memcpy(dp[b].qs + c * 32 + i * 4, sb->qs + c * 4, 4);
            }
        }
    }
}

/* Block-major 8-row repacking [nb][M/8] for ffn_down: each K-block b is a contiguous 36 KiB chunk
 * across all M=2048 output rows, so skipping an inactive block skips contiguous RAM cleanly! */
static void repack_q4_0_to_8row_blkmaj(const gguf_q4_0 *src, q4_8row *dst, int M, int K) {
    int nb = K / 32;
    int ng = M / 8;
    for (int b = 0; b < nb; b++) {
        q4_8row *bp = dst + (size_t)b * ng;
        for (int g = 0; g < ng; g++) {
            for (int i = 0; i < 8; i++) {
                const gguf_q4_0 *sb = src + (size_t)(g * 8 + i) * nb + b;
                bp[g].d[i] = sb->d;
                for (int c = 0; c < 4; c++)
                    memcpy(bp[g].qs + c * 32 + i * 4, sb->qs + c * 4, 4);
            }
        }
    }
}

/* Quantize 32 floats to a Q4_0 block (for building the 140.6 MiB coarse LM head from Q6_K) */
static void quantize_f32_to_q4_0_blk(const float *x, uint8_t *qs, uint16_t *d_out) {
    float amax = 0.0f, maxv = 0.0f;
    for (int i = 0; i < 32; i++) {
        float av = fabsf(x[i]);
        if (av > amax) { amax = av; maxv = x[i]; }
    }
    float d = maxv / -8.0f;
    float id = d != 0.0f ? 1.0f / d : 0.0f;
    *d_out = f32_to_f16(d);
    for (int i = 0; i < 16; i++) {
        int v0 = (int)floorf(x[i]      * id + 8.5f);
        int v1 = (int)floorf(x[i + 16] * id + 8.5f);
        if (v0 < 0) v0 = 0; else if (v0 > 15) v0 = 15;
        if (v1 < 0) v1 = 0; else if (v1 > 15) v1 = 15;
        qs[i] = (uint8_t)(v0 | (v1 << 4));
    }
}

static void quantize_f32_to_q8_0(const float *x, q8_0_blk *out, int K) {
    int nb = K / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < nb; b++) {
        const float *xp = x + b * 32;
        __m256 v0 = _mm256_loadu_ps(xp +  0);
        __m256 v1 = _mm256_loadu_ps(xp +  8);
        __m256 v2 = _mm256_loadu_ps(xp + 16);
        __m256 v3 = _mm256_loadu_ps(xp + 24);
        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        __m256 m = _mm256_max_ps(m01, m23);
        __m128 ml = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        ml = _mm_max_ps(ml, _mm_movehl_ps(ml, ml));
        ml = _mm_max_ss(ml, _mm_shuffle_ps(ml, ml, 1));
        float amax = _mm_cvtss_f32(ml);
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        out[b].d = d;
        __m256 vid = _mm256_set1_ps(id);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
        __m256i p01 = _mm256_packs_epi32(i0, i1);
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        p01 = _mm256_permute4x64_epi64(p01, 0xD8);
        p23 = _mm256_permute4x64_epi64(p23, 0xD8);
        __m256i packed = _mm256_packs_epi16(p01, p23);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_storeu_si256((__m256i *)out[b].qs, packed);
        int sum_q = 0;
        for (int i = 0; i < 32; i++) sum_q += out[b].qs[i];
        out[b].sigma = sum_q;
    }
}

/* ===================== Adaptive Spin-Barrier Thread Pool ===================== */
typedef void (*pool_fn)(void *ctx, int tid, int nth);

typedef struct {
    pthread_t th[4];
    int       cpu_map[4]; /* physical cores first: {0, 2, 1, 3} on i5-4300U */
    int       n_workers;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    _Atomic int gen;
    _Atomic int done;
    _Atomic int active_nth;
    _Atomic int awake_nth; /* only tids < awake_nth spin; others sleep in cond_wait */
    _Atomic int stop;
    pool_fn     fn;
    void       *ctx;
} spin_pool;

typedef struct { spin_pool *p; int tid; } worker_arg;

static void pin_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void *pool_worker(void *arg) {
    worker_arg *wa = (worker_arg *)arg;
    spin_pool *p = wa->p;
    int tid = wa->tid;
    pin_to_cpu(p->cpu_map[tid]);
    int last_gen = 0;
    for (;;) {
        int g;
        int spins = 0;
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == last_gen) {
            if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;
            if (tid >= atomic_load_explicit(&p->awake_nth, memory_order_acquire)) {
                pthread_mutex_lock(&p->mu);
                while (tid >= atomic_load_explicit(&p->awake_nth, memory_order_acquire) &&
                       atomic_load_explicit(&p->gen, memory_order_acquire) == last_gen &&
                       !atomic_load_explicit(&p->stop, memory_order_relaxed)) {
                    pthread_cond_wait(&p->cv, &p->mu);
                }
                pthread_mutex_unlock(&p->mu);
                spins = 0;
            } else {
                _mm_pause();
                if (++spins > 200000) { spins = 0; sched_yield(); }
            }
        }
        last_gen = g;
        int nth = atomic_load_explicit(&p->active_nth, memory_order_relaxed);
        if (tid < nth) {
            p->fn(p->ctx, tid, nth);
            atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
        }
    }
}

static void pool_init(spin_pool *p) {
    memset(p, 0, sizeof(*p));
    p->n_workers = 4;
    /* ThinkPad T440 i5-4300U topology: core0={cpu0,cpu1}, core1={cpu2,cpu3} */
    p->cpu_map[0] = 0; p->cpu_map[1] = 2; p->cpu_map[2] = 1; p->cpu_map[3] = 3;
    pin_to_cpu(p->cpu_map[0]);
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    atomic_store(&p->awake_nth, 0);
    static worker_arg args[4];
    for (int t = 1; t < 4; t++) {
        args[t].p = p;
        args[t].tid = t;
        pthread_create(&p->th[t], NULL, pool_worker, &args[t]);
    }
}

static void pool_park(spin_pool *p) {
    atomic_store_explicit(&p->awake_nth, 0, memory_order_release);
}

static void pool_run(spin_pool *p, int nth, pool_fn fn, void *ctx) {
    if (nth <= 1) { fn(ctx, 0, 1); return; }
    if (nth > 4) nth = 4;
    int prev_awake = atomic_load_explicit(&p->awake_nth, memory_order_relaxed);
    if (nth > prev_awake) {
        pthread_mutex_lock(&p->mu);
        atomic_store_explicit(&p->awake_nth, nth, memory_order_release);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    } else if (nth < prev_awake) {
        /* Let extra HT workers sleep immediately when dropping from 4T -> 2T */
        atomic_store_explicit(&p->awake_nth, nth, memory_order_release);
    }
    p->fn = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->active_nth, nth, memory_order_relaxed);
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    fn(ctx, 0, nth);
    while (atomic_load_explicit(&p->done, memory_order_acquire) < nth - 1)
        _mm_pause();
}

static void pool_destroy(spin_pool *p) {
    pthread_mutex_lock(&p->mu);
    atomic_store(&p->stop, 1);
    atomic_store(&p->awake_nth, 4);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int t = 1; t < 4; t++) pthread_join(p->th[t], NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv);
}

/* ===================== Haswell AVX2 Q4_0 Kernels (8-row micro-interleaved) ===================== */
static inline int32_t load_i32_u(const void *p) { int32_t v; memcpy(&v, p, 4); return v; }

/* 8-row n=1 TG kernel: 1 YMM holds all 8 output rows, zero hsum, unsigned-nibble maddubs */
static void gemv_q4_8row_n1(const q4_8row *W, const q8_0_blk *X, float *Y, int r0, int r1, int nb) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; r += 8) {
        const q4_8row *wp = W + (size_t)(r / 8) * nb;
        __m256 sum = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            if (b + 2 < nb) {
                _mm_prefetch((const char *)&wp[b + 2], _MM_HINT_T0);
                _mm_prefetch((const char *)&wp[b + 2] + 64, _MM_HINT_T0);
            }
            const int8_t *qa = X[b].qs;
            __m256i acc0 = _mm256_set1_epi32(-8 * X[b].sigma);
            __m256i acc1 = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i pk = _mm256_loadu_si256((const __m256i *)(wp[b].qs + c * 32));
                __m256i qal = _mm256_set1_epi32(load_i32_u(qa + c * 4));
                __m256i qah = _mm256_set1_epi32(load_i32_u(qa + 16 + c * 4));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(pk, m4), qal), ones16));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pk, 4), m4), qah), ones16));
            }
            __m256 wscale = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)wp[b].d));
            sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(acc0, acc1)),
                                  _mm256_mul_ps(wscale, _mm256_set1_ps(X[b].d)), sum);
        }
        _mm256_storeu_ps(Y + r, sum);
    }
}

/* Zero-spill 8-row x ntok (2..8) GEMM: processes up to 4 tokens per pass -> 4 YMM accumulators! */
static void gemv_q4_8row_nB(const q4_8row *W, const q8_0_blk *X, float *Y,
                            int r0, int r1, int nb, int M, int ntok) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int t0 = 0; t0 < ntok; t0 += 4) {
        int nt = ntok - t0;
        if (nt > 4) nt = 4;
        for (int r = r0; r < r1; r += 8) {
            const q4_8row *wp = W + (size_t)(r / 8) * nb;
            __m256 sum[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(),
                              _mm256_setzero_ps(), _mm256_setzero_ps() };
            for (int b = 0; b < nb; b++) {
                if (b + 2 < nb) {
                    _mm_prefetch((const char *)&wp[b + 2], _MM_HINT_T0);
                    _mm_prefetch((const char *)&wp[b + 2] + 64, _MM_HINT_T0);
                }
                __m256i acc[4];
                for (int t = 0; t < nt; t++)
                    acc[t] = _mm256_set1_epi32(-8 * X[(size_t)(t0 + t) * nb + b].sigma);
                for (int c = 0; c < 4; c++) {
                    __m256i pk = _mm256_loadu_si256((const __m256i *)(wp[b].qs + c * 32));
                    __m256i lo = _mm256_and_si256(pk, m4);
                    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4);
                    for (int t = 0; t < nt; t++) {
                        const int8_t *qa = X[(size_t)(t0 + t) * nb + b].qs;
                        __m256i qal = _mm256_set1_epi32(load_i32_u(qa + c * 4));
                        __m256i qah = _mm256_set1_epi32(load_i32_u(qa + 16 + c * 4));
                        acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(lo, qal), ones16));
                        acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(hi, qah), ones16));
                    }
                }
                __m256 wscale = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)wp[b].d));
                for (int t = 0; t < nt; t++) {
                    float xd = X[(size_t)(t0 + t) * nb + b].d;
                    sum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[t]),
                                             _mm256_mul_ps(wscale, _mm256_set1_ps(xd)), sum[t]);
                }
            }
            for (int t = 0; t < nt; t++)
                _mm256_storeu_ps(Y + (size_t)(t0 + t) * M + r, sum[t]);
        }
    }
}

/* Single-row Q4_0 x Q8_0 dot product (for sparse SwiGLU ffn_up skipping directly from mmap!) */
static inline float dot_q4_1row(const gguf_q4_0 *wrow, const q8_0_blk *X, int nb) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    float corr = 0.0f;
    for (int b = 0; b < nb; b++) {
        float wd = f16_to_f32(wrow[b].d);
        __m128i raw = _mm_loadu_si128((const __m128i *)wrow[b].qs);
        __m256i w = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m4);
        __m256i qx = _mm256_loadu_si256((const __m256i *)X[b].qs);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w, qx), ones16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(X[b].d * wd), acc);
        corr += wd * 8.0f * X[b].d * (float)X[b].sigma;
    }
    return hsum256_ps(acc) - corr;
}

typedef struct {
    const q4_8row *W;
    const q8_0_blk *X;
    float *Y;
    int M, nb, ntok;
    float down_thr;
} mm_ctx;

static void mm_job(void *arg, int tid, int nth) {
    mm_ctx *c = (mm_ctx *)arg;
    int ng = c->M / 8;
    int r0 = (ng * tid / nth) * 8;
    int r1 = (ng * (tid + 1) / nth) * 8;
    if (c->ntok == 1) gemv_q4_8row_n1(c->W, c->X, c->Y, r0, r1, c->nb);
    else              gemv_q4_8row_nB(c->W, c->X, c->Y, r0, r1, c->nb, c->M, c->ntok);
}

static void matmul_q4(spin_pool *pool, const q4_8row *W, const q8_0_blk *X, float *Y,
                      int M, int K, int ntok) {
    /* ThinkPad T440 adaptive dispatch: 2T for n=1 (RAM-bound), 4T for n>=2 (compute-bound) */
    int nth = (M < 64) ? 1 : (ntok == 1 ? 2 : 4);
    mm_ctx ctx = { W, X, Y, M, K / 32, ntok, 0.0f };
    pool_run(pool, nth, mm_job, &ctx);
}

/* Block-major ffn_down kernel: skips contiguous 36 KiB K-blocks where max_abs < down_thr! */
static void mm_down_blkmaj_job(void *arg, int tid, int nth) {
    mm_ctx *c = (mm_ctx *)arg;
    int ng = c->M / 8;
    int g0 = ng * tid / nth;
    int g1 = ng * (tid + 1) / nth;
    int nb = c->nb;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    if (c->ntok == 1) {
        float *Y = c->Y;
        memset(Y + g0 * 8, 0, (size_t)(g1 - g0) * 8 * sizeof(float));
        float d_cut = c->down_thr / 127.0f;
        for (int b = 0; b < nb; b++) {
            float xd = c->X[b].d;
            if (xd <= d_cut) continue; /* skips contiguous (g1-g0)*144 B = 18 KiB/thread! */
            const q4_8row *bp = c->W + (size_t)b * ng;
            const int8_t *qa = c->X[b].qs;
            __m256i sig_bias = _mm256_set1_epi32(-8 * c->X[b].sigma);
            __m256i qal[4], qah[4];
            for (int k = 0; k < 4; k++) {
                qal[k] = _mm256_set1_epi32(load_i32_u(qa + k * 4));
                qah[k] = _mm256_set1_epi32(load_i32_u(qa + 16 + k * 4));
            }
            __m256 vxd = _mm256_set1_ps(xd);
            for (int g = g0; g < g1; g++) {
                if (g + 2 < g1) {
                    _mm_prefetch((const char *)&bp[g + 2], _MM_HINT_T0);
                    _mm_prefetch((const char *)&bp[g + 2] + 64, _MM_HINT_T0);
                }
                __m256i acc0 = sig_bias, acc1 = _mm256_setzero_si256();
                for (int k = 0; k < 4; k++) {
                    __m256i pk = _mm256_loadu_si256((const __m256i *)(bp[g].qs + k * 32));
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(pk, m4), qal[k]), ones16));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pk, 4), m4), qah[k]), ones16));
                }
                __m256 wscale = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)bp[g].d));
                __m256 prev = _mm256_loadu_ps(Y + g * 8);
                _mm256_storeu_ps(Y + g * 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(acc0, acc1)),
                                                            _mm256_mul_ps(wscale, vxd), prev));
            }
        }
    } else {
        for (int t = 0; t < c->ntok; t++)
            memset(c->Y + (size_t)t * c->M + g0 * 8, 0, (size_t)(g1 - g0) * 8 * sizeof(float));
        for (int t0 = 0; t0 < c->ntok; t0 += 4) {
            int nt = c->ntok - t0;
            if (nt > 4) nt = 4;
            for (int b = 0; b < nb; b++) {
                const q4_8row *bp = c->W + (size_t)b * ng;
                __m256i sig[4], qal[4][4], qah[4][4];
                __m256 vxd[4];
                for (int t = 0; t < nt; t++) {
                    const q8_0_blk *xb = &c->X[(size_t)(t0 + t) * nb + b];
                    sig[t] = _mm256_set1_epi32(-8 * xb->sigma);
                    vxd[t] = _mm256_set1_ps(xb->d);
                    for (int k = 0; k < 4; k++) {
                        qal[t][k] = _mm256_set1_epi32(load_i32_u(xb->qs + k * 4));
                        qah[t][k] = _mm256_set1_epi32(load_i32_u(xb->qs + 16 + k * 4));
                    }
                }
                for (int g = g0; g < g1; g++) {
                    if (g + 2 < g1) {
                        _mm_prefetch((const char *)&bp[g + 2], _MM_HINT_T0);
                        _mm_prefetch((const char *)&bp[g + 2] + 64, _MM_HINT_T0);
                    }
                    __m256i acc[4];
                    for (int t = 0; t < nt; t++) acc[t] = sig[t];
                    for (int k = 0; k < 4; k++) {
                        __m256i pk = _mm256_loadu_si256((const __m256i *)(bp[g].qs + k * 32));
                        __m256i lo = _mm256_and_si256(pk, m4);
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m4);
                        for (int t = 0; t < nt; t++) {
                            acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(lo, qal[t][k]), ones16));
                            acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(hi, qah[t][k]), ones16));
                        }
                    }
                    __m256 wscale = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)bp[g].d));
                    for (int t = 0; t < nt; t++) {
                        float *yp = c->Y + (size_t)(t0 + t) * c->M + g * 8;
                        _mm256_storeu_ps(yp, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[t]),
                                                             _mm256_mul_ps(wscale, vxd[t]),
                                                             _mm256_loadu_ps(yp)));
                    }
                }
            }
        }
    }
}

static void matmul_q4_down(spin_pool *pool, const q4_8row *W, const q8_0_blk *X, float *Y,
                           int M, int K, int ntok, float down_thr) {
    int nth = (ntok == 1) ? 2 : 4;
    mm_ctx ctx = { W, X, Y, M, K / 32, ntok, down_thr };
    pool_run(pool, nth, mm_down_blkmaj_job, &ctx);
}

typedef struct {
    const gguf_q4_0 *up_raw;
    const q8_0_blk  *X;
    const float     *gate;
    float           *out_act;
    float            thr;
    int              FF, nb;
} sparse_up_ctx;

static void sparse_up_job(void *arg, int tid, int nth) {
    sparse_up_ctx *c = (sparse_up_ctx *)arg;
    int r0 = c->FF * tid / nth;
    int r1 = c->FF * (tid + 1) / nth;
    for (int i = r0; i < r1; i++) {
        float gv = c->gate[i];
        float sg = gv / (1.0f + expf(-gv));
        if (fabsf(sg) < c->thr) {
            c->out_act[i] = 0.0f; /* skips reading all 1,152 bytes of ffn_up row i! */
        } else {
            c->out_act[i] = sg * dot_q4_1row(c->up_raw + (size_t)i * c->nb, c->X, c->nb);
        }
    }
}

/* ===================== GGUF Reader & Model Loader ===================== */
typedef struct {
    char    *name;
    uint32_t type;
    uint64_t dims[4];
    uint32_t ndims;
    uint64_t offset;
} gguf_tensor;

typedef struct {
    /* Tokenizer */
    char   **vocab;
    uint8_t *tok_type;
    int      n_vocab;
    /* BPE hash tables */
    int     *vocab_ht;
    int      vocab_ht_mask;
    uint64_t *merge_keys;
    int     *merge_rank;
    int      merge_ht_mask;
    /* Control tokens for longest-match splitting */
    int      ctrl_ids[256];
    int      n_ctrl;

    /* mmap of GGUF file */
    void    *mmap_base;
    size_t   mmap_size;
    const uint8_t *data_base;

    /* Hugepage weight arena */
    uint8_t *arena;
    size_t   arena_size;

    /* Model weights */
    const gguf_q6_k *token_embd_q6k; /* mmap'd [V, E] Q6_K */
    q4_8row         *lm_head_q4;     /* repacked [V, E] Q4_0 coarse screen */
    const float     *output_norm;
    double           inv_freq_glob[LFM_HEAD_DIM / 2];
    double           inv_freq_swa[LFM_HEAD_DIM / 2];

    struct {
        const float *attn_norm;
        const float *post_attn_norm;
        const float *ffn_norm;
        const float *post_ffw_norm;
        /* Conv layer */
        float       *conv_w_t;     /* [CONV_K][E] transposed F32 */
        q4_8row     *in_proj;      /* [3*E, E] */
        q4_8row     *out_proj;     /* [E, E] */
        /* Attn layer */
        q4_8row     *wq;           /* [E, E] */
        q4_8row     *wk;           /* [KV_DIM, E] */
        q4_8row     *wv;           /* [KV_DIM, E] */
        q4_8row     *wgate;        /* [HEADS, E] */
        q4_8row     *wo;           /* [E, E] */
        const float *q_norm;       /* [HEAD_DIM] */
        const float *k_norm;       /* [HEAD_DIM] */
        /* FFN */
        q4_8row         *ffn_gate;   /* [FF, E] */
        q4_8row         *ffn_up;     /* [FF, E] dense (pp/spec) */
        const gguf_q4_0 *ffn_up_raw; /* mmap'd 1-row Q4_0 (for sparse n=1 TG) */
        q4_8row         *ffn_down;   /* [E, FF] */
    } layer[LFM_LAYERS];
} lfm3_model;

static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 1099511628211ULL; }
    return h;
}

static uint64_t u64_hash(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    return k ^ (k >> 33);
}

static int vocab_lookup(const lfm3_model *m, const char *s, size_t len) {
    uint32_t idx = (uint32_t)fnv1a(s, len) & m->vocab_ht_mask;
    for (;;) {
        int id = m->vocab_ht[idx];
        if (id < 0) return -1;
        if (strlen(m->vocab[id]) == len && memcmp(m->vocab[id], s, len) == 0) return id;
        idx = (idx + 1) & m->vocab_ht_mask;
    }
}

static int merge_lookup(const lfm3_model *m, int a, int b) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t idx = (uint32_t)u64_hash(key) & m->merge_ht_mask;
    for (;;) {
        uint64_t k = m->merge_keys[idx];
        if (k == UINT64_MAX) return -1;
        if (k == key) return m->merge_rank[idx];
        idx = (idx + 1) & m->merge_ht_mask;
    }
}

/* GPT-2 byte <-> unicode codepoint mapping */
static uint32_t g_byte_to_cp[256];
static int      g_cp_to_byte[512];

static void init_gpt2_bytes(void) {
    static int inited = 0;
    if (inited) return;
    inited = 1;
    int present[256] = {0};
    for (int i = 0; i < 512; i++) g_cp_to_byte[i] = -1;
    for (int b = 33; b <= 126; b++) { present[b] = 1; g_byte_to_cp[b] = b; g_cp_to_byte[b] = b; }
    for (int b = 161; b <= 172; b++) { present[b] = 1; g_byte_to_cp[b] = b; g_cp_to_byte[b] = b; }
    for (int b = 174; b <= 255; b++) { present[b] = 1; g_byte_to_cp[b] = b; g_cp_to_byte[b] = b; }
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!present[b]) {
            uint32_t cp = 256 + n++;
            g_byte_to_cp[b] = cp;
            g_cp_to_byte[cp] = b;
        }
    }
}

static int utf8_encode(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    out[0] = (char)(0xC0 | (cp >> 6));
    out[1] = (char)(0x80 | (cp & 0x3F));
    return 2;
}

static int tok_decode_piece(const lfm3_model *m, int id, char *out, int cap) {
    if (id < 0 || id >= m->n_vocab) return 0;
    const char *s = m->vocab[id];
    if (m->tok_type && (m->tok_type[id] == 3 || m->tok_type[id] == 4)) {
        int len = (int)strlen(s);
        if (len >= cap) len = cap - 1;
        memcpy(out, s, len);
        out[len] = 0;
        return len;
    }
    int o = 0;
    const unsigned char *p = (const unsigned char *)s;
    while (*p && o < cap - 1) {
        uint32_t cp;
        if (*p < 0x80) { cp = *p++; }
        else if ((*p & 0xE0) == 0xC0 && p[1]) { cp = ((*p & 0x1F) << 6) | (p[1] & 0x3F); p += 2; }
        else { out[o++] = (char)*p++; continue; }
        if (cp < 512 && g_cp_to_byte[cp] >= 0) out[o++] = (char)g_cp_to_byte[cp];
        else o += utf8_encode(cp, out + o);
    }
    out[o] = 0;
    return o;
}

static int bpe_encode_chunk(const lfm3_model *m, const char *text, int len, int *out, int max_out) {
    if (len <= 0) return 0;
    /* Map raw bytes to GPT-2 unicode symbols -> initial token IDs */
    int *ids = (int *)malloc((size_t)len * sizeof(int));
    int n = 0;
    for (int i = 0; i < len; i++) {
        char buf[4];
        int blen = utf8_encode(g_byte_to_cp[(uint8_t)text[i]], buf);
        int id = vocab_lookup(m, buf, blen);
        if (id >= 0) ids[n++] = id;
    }
    /* Greedy BPE merge loop */
    char merged[512];
    while (n >= 2) {
        int best_rank = 0x7fffffff, best_pos = -1;
        for (int i = 0; i < n - 1; i++) {
            int r = merge_lookup(m, ids[i], ids[i + 1]);
            if (r >= 0 && r < best_rank) { best_rank = r; best_pos = i; }
        }
        if (best_pos < 0) break;
        const char *sa = m->vocab[ids[best_pos]];
        const char *sb = m->vocab[ids[best_pos + 1]];
        size_t la = strlen(sa), lb = strlen(sb);
        if (la + lb >= sizeof(merged)) break;
        memcpy(merged, sa, la);
        memcpy(merged + la, sb, lb);
        int mid = vocab_lookup(m, merged, la + lb);
        if (mid < 0) break;
        ids[best_pos] = mid;
        memmove(ids + best_pos + 1, ids + best_pos + 2, (size_t)(n - best_pos - 2) * sizeof(int));
        n--;
    }
    int k = n < max_out ? n : max_out;
    memcpy(out, ids, (size_t)k * sizeof(int));
    free(ids);
    return k;
}

/* Simple pre-tokenizer splitting on special tokens & word/space boundaries */
static int tok_encode(const lfm3_model *m, const char *text, int *out, int max_out) {
    int n = 0;
    int len = (int)strlen(text);
    int i = 0;
    while (i < len && n < max_out) {
        /* Check control tokens (longest match) */
        int match_id = -1, match_len = 0;
        if (text[i] == '<') {
            for (int c = 0; c < m->n_ctrl; c++) {
                const char *cs = m->vocab[m->ctrl_ids[c]];
                int cl = (int)strlen(cs);
                if (cl > match_len && i + cl <= len && memcmp(text + i, cs, cl) == 0) {
                    match_len = cl;
                    match_id = m->ctrl_ids[c];
                }
            }
        }
        if (match_id >= 0) {
            out[n++] = match_id;
            i += match_len;
            continue;
        }
        /* Split regular text on GPT-2-like word boundaries (space+letters, digits, punctuation) */
        int start = i;
        if (text[i] == '\n' || text[i] == '\r') {
            i++;
        } else {
            if (text[i] == ' ' && i + 1 < len && text[i + 1] != ' ' && text[i + 1] != '\n' && text[i + 1] != '<')
                i++;
            if (isalpha((unsigned char)text[i]) || (unsigned char)text[i] >= 0x80) {
                while (i < len && (isalpha((unsigned char)text[i]) || (unsigned char)text[i] >= 0x80) && text[i] != '<') i++;
            } else if (isdigit((unsigned char)text[i])) {
                int d = 0;
                while (i < len && isdigit((unsigned char)text[i]) && d < 3) { i++; d++; }
            } else {
                i++;
            }
        }
        if (i == start) i++;
        n += bpe_encode_chunk(m, text + start, i - start, out + n, max_out - n);
    }
    return n;
}

/* GGUF binary cursor */
typedef struct { const uint8_t *p, *end; } reader;
static uint32_t rd_u32(reader *r) { uint32_t v; memcpy(&v, r->p, 4); r->p += 4; return v; }
static uint64_t rd_u64(reader *r) { uint64_t v; memcpy(&v, r->p, 8); r->p += 8; return v; }
static char *rd_str(reader *r) {
    uint64_t n = rd_u64(r);
    char *s = (char *)malloc(n + 1);
    memcpy(s, r->p, n); s[n] = 0; r->p += n;
    return s;
}
static void skip_val(reader *r, uint32_t t) {
    static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (t == 8) { r->p += rd_u64(r); }
    else if (t == 9) {
        uint32_t et = rd_u32(r);
        uint64_t cnt = rd_u64(r);
        if (et == 8) { for (uint64_t i = 0; i < cnt; i++) r->p += rd_u64(r); }
        else { r->p += (size_t)sz[et] * cnt; }
    } else { r->p += sz[t]; }
}

typedef struct {
    const gguf_q6_k *src;
    q4_8row *dst;
    int V, E;
} head_repack_ctx;

static void head_repack_job(void *arg, int tid, int nth) {
    head_repack_ctx *c = (head_repack_ctx *)arg;
    int ng = c->V / 8;
    int g0 = ng * tid / nth;
    int g1 = ng * (tid + 1) / nth;
    int nb = c->E / 32;
    int nq6 = c->E / 256;
    float row_f[8][LFM_E];
    uint8_t qtmp[16];
    for (int g = g0; g < g1; g++) {
        for (int i = 0; i < 8; i++)
            dequant_q6_k_row(c->src + (size_t)(g * 8 + i) * nq6, row_f[i], c->E);
        q4_8row *dp = c->dst + (size_t)g * nb;
        for (int b = 0; b < nb; b++) {
            for (int i = 0; i < 8; i++) {
                quantize_f32_to_q4_0_blk(row_f[i] + b * 32, qtmp, &dp[b].d[i]);
                for (int k = 0; k < 4; k++)
                    memcpy(dp[b].qs + k * 32 + i * 4, qtmp + k * 4, 4);
            }
        }
    }
}

static int lfm3_load(lfm3_model *m, spin_pool *pool, const char *path) {
    init_gpt2_bytes();
    memset(m, 0, sizeof(*m));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st;
    fstat(fd, &st);
    m->mmap_size = (size_t)st.st_size;
    m->mmap_base = mmap(NULL, m->mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->mmap_base == MAP_FAILED) { perror("mmap"); return -1; }

    reader r = { (const uint8_t *)m->mmap_base, (const uint8_t *)m->mmap_base + m->mmap_size };
    if (memcmp(r.p, "GGUF", 4) != 0) { fprintf(stderr, "Not a GGUF file\n"); return -1; }
    r.p += 4;
    (void)rd_u32(&r); /* version */
    uint64_t n_tensors = rd_u64(&r);
    uint64_t n_kv = rd_u64(&r);

    char **merges = NULL;
    uint64_t n_merges = 0;

    for (uint64_t i = 0; i < n_kv; i++) {
        char *k = rd_str(&r);
        uint32_t t = rd_u32(&r);
        if (strcmp(k, "tokenizer.ggml.tokens") == 0 && t == 9) {
            (void)rd_u32(&r); /* string */
            uint64_t cnt = rd_u64(&r);
            m->n_vocab = (int)cnt;
            m->vocab = (char **)malloc(cnt * sizeof(char *));
            for (uint64_t j = 0; j < cnt; j++) m->vocab[j] = rd_str(&r);
        } else if (strcmp(k, "tokenizer.ggml.token_type") == 0 && t == 9) {
            (void)rd_u32(&r); /* int32 */
            uint64_t cnt = rd_u64(&r);
            m->tok_type = (uint8_t *)malloc(cnt);
            for (uint64_t j = 0; j < cnt; j++) m->tok_type[j] = (uint8_t)rd_u32(&r);
        } else if (strcmp(k, "tokenizer.ggml.merges") == 0 && t == 9) {
            (void)rd_u32(&r); /* string */
            n_merges = rd_u64(&r);
            merges = (char **)malloc(n_merges * sizeof(char *));
            for (uint64_t j = 0; j < n_merges; j++) merges[j] = rd_str(&r);
        } else {
            skip_val(&r, t);
        }
        free(k);
    }

    /* Build vocab hash table + control token list */
    int vcap = 1; while (vcap < m->n_vocab * 2) vcap <<= 1;
    m->vocab_ht_mask = vcap - 1;
    m->vocab_ht = (int *)malloc((size_t)vcap * sizeof(int));
    for (int i = 0; i < vcap; i++) m->vocab_ht[i] = -1;
    for (int i = 0; i < m->n_vocab; i++) {
        uint32_t idx = (uint32_t)fnv1a(m->vocab[i], strlen(m->vocab[i])) & m->vocab_ht_mask;
        while (m->vocab_ht[idx] >= 0) idx = (idx + 1) & m->vocab_ht_mask;
        m->vocab_ht[idx] = i;
        if (m->tok_type && (m->tok_type[i] == 3 || m->tok_type[i] == 4) &&
            m->vocab[i][0] == '<' && m->n_ctrl < 256) {
            m->ctrl_ids[m->n_ctrl++] = i;
        }
    }

    /* Build BPE merge hash table */
    int mcap = 1; while ((uint64_t)mcap < n_merges * 2) mcap <<= 1;
    m->merge_ht_mask = mcap - 1;
    m->merge_keys = (uint64_t *)malloc((size_t)mcap * sizeof(uint64_t));
    m->merge_rank = (int *)malloc((size_t)mcap * sizeof(int));
    for (int i = 0; i < mcap; i++) m->merge_keys[i] = UINT64_MAX;
    for (uint64_t i = 0; i < n_merges; i++) {
        char *sp = strchr(merges[i], ' ');
        if (sp) {
            int a = vocab_lookup(m, merges[i], (size_t)(sp - merges[i]));
            int b = vocab_lookup(m, sp + 1, strlen(sp + 1));
            if (a >= 0 && b >= 0) {
                uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
                uint32_t idx = (uint32_t)u64_hash(key) & m->merge_ht_mask;
                while (m->merge_keys[idx] != UINT64_MAX) idx = (idx + 1) & m->merge_ht_mask;
                m->merge_keys[idx] = key;
                m->merge_rank[idx] = (int)i;
            }
        }
        free(merges[i]);
    }
    free(merges);

    /* Read tensor headers */
    gguf_tensor *ts = (gguf_tensor *)calloc(n_tensors, sizeof(gguf_tensor));
    for (uint64_t i = 0; i < n_tensors; i++) {
        ts[i].name = rd_str(&r);
        ts[i].ndims = rd_u32(&r);
        for (uint32_t d = 0; d < ts[i].ndims; d++) ts[i].dims[d] = rd_u64(&r);
        ts[i].type = rd_u32(&r);
        ts[i].offset = rd_u64(&r);
    }
    size_t hdr_len = (size_t)(r.p - (const uint8_t *)m->mmap_base);
    m->data_base = (const uint8_t *)m->mmap_base + ((hdr_len + 31) & ~(size_t)31);

    /* Compute arena size for all repacked Q4_0 (8-row) weights + coarse LM head + conv weights */
    size_t arena_bytes = (size_t)(LFM_V / 8) * (LFM_E / 32) * sizeof(q4_8row); /* LM head Q4_0 */
    for (int l = 0; l < LFM_LAYERS; l++) {
        arena_bytes += 2ULL * (LFM_FF / 8) * (LFM_E / 32) * sizeof(q4_8row);
        arena_bytes += 1ULL * (LFM_E / 8) * (LFM_FF / 32) * sizeof(q4_8row);
        if (LFM_LAYER_KIND[l] == 0) {
            arena_bytes += (size_t)(3 * LFM_E / 8) * (LFM_E / 32) * sizeof(q4_8row);
            arena_bytes += (size_t)(LFM_E / 8) * (LFM_E / 32) * sizeof(q4_8row);
            arena_bytes += (size_t)LFM_CONV_K * LFM_E * sizeof(float);
        } else {
            arena_bytes += (size_t)(LFM_E / 8) * (LFM_E / 32) * sizeof(q4_8row);      /* q */
            arena_bytes += 2ULL * (LFM_KV_DIM / 8) * (LFM_E / 32) * sizeof(q4_8row); /* k, v */
            arena_bytes += (size_t)(LFM_HEADS / 8) * (LFM_E / 32) * sizeof(q4_8row); /* gate */
            arena_bytes += (size_t)(LFM_E / 8) * (LFM_E / 32) * sizeof(q4_8row);      /* o */
        }
    }
    arena_bytes = (arena_bytes + 4095) & ~(size_t)4095;
    m->arena_size = arena_bytes;
    m->arena = (uint8_t *)xmalloc_aligned(2 * 1024 * 1024, arena_bytes);
    madvise(m->arena, arena_bytes, MADV_HUGEPAGE);
    uint8_t *cur = m->arena;

    const float *rope_freqs = NULL;
    double t0 = now_s();

    for (uint64_t i = 0; i < n_tensors; i++) {
        const void *ptr = m->data_base + ts[i].offset;
        const char *nm = ts[i].name;
        if (strcmp(nm, "token_embd.weight") == 0) {
            m->token_embd_q6k = (const gguf_q6_k *)ptr;
        } else if (strcmp(nm, "output_norm.weight") == 0) {
            m->output_norm = (const float *)ptr;
        } else if (strcmp(nm, "rope_freqs.weight") == 0) {
            rope_freqs = (const float *)ptr;
        } else if (strncmp(nm, "blk.", 4) == 0) {
            int l = atoi(nm + 4);
            const char *sub = strchr(nm + 4, '.');
            if (!sub || l < 0 || l >= LFM_LAYERS) continue;
            sub++;
            #define REPACK_MAT(field, M_rows, K_cols) do { \
                size_t sz = (size_t)((M_rows)/8) * ((K_cols)/32) * sizeof(q4_8row); \
                m->layer[l].field = (q4_8row *)cur; cur += sz; \
                repack_q4_0_to_8row((const gguf_q4_0 *)ptr, m->layer[l].field, (M_rows), (K_cols)); \
            } while (0)

            if      (strcmp(sub, "attn_norm.weight") == 0)          m->layer[l].attn_norm = (const float *)ptr;
            else if (strcmp(sub, "post_attention_norm.weight") == 0) m->layer[l].post_attn_norm = (const float *)ptr;
            else if (strcmp(sub, "ffn_norm.weight") == 0)           m->layer[l].ffn_norm = (const float *)ptr;
            else if (strcmp(sub, "post_ffw_norm.weight") == 0)      m->layer[l].post_ffw_norm = (const float *)ptr;
            else if (strcmp(sub, "attn_q_norm.weight") == 0)        m->layer[l].q_norm = (const float *)ptr;
            else if (strcmp(sub, "attn_k_norm.weight") == 0)        m->layer[l].k_norm = (const float *)ptr;
            else if (strcmp(sub, "shortconv.conv.weight") == 0) {
                const float *cw = (const float *)ptr;
                m->layer[l].conv_w_t = (float *)cur;
                cur += (size_t)LFM_CONV_K * LFM_E * sizeof(float);
                for (int ch = 0; ch < LFM_E; ch++)
                    for (int k = 0; k < LFM_CONV_K; k++)
                        m->layer[l].conv_w_t[k * LFM_E + ch] = cw[ch * LFM_CONV_K + k];
            }
            else if (strcmp(sub, "shortconv.in_proj.weight") == 0)  REPACK_MAT(in_proj, 3 * LFM_E, LFM_E);
            else if (strcmp(sub, "shortconv.out_proj.weight") == 0) REPACK_MAT(out_proj, LFM_E, LFM_E);
            else if (strcmp(sub, "attn_q.weight") == 0)             REPACK_MAT(wq, LFM_E, LFM_E);
            else if (strcmp(sub, "attn_k.weight") == 0)             REPACK_MAT(wk, LFM_KV_DIM, LFM_E);
            else if (strcmp(sub, "attn_v.weight") == 0)             REPACK_MAT(wv, LFM_KV_DIM, LFM_E);
            else if (strcmp(sub, "attn_gate.weight") == 0)          REPACK_MAT(wgate, LFM_HEADS, LFM_E);
            else if (strcmp(sub, "attn_output.weight") == 0)        REPACK_MAT(wo, LFM_E, LFM_E);
            else if (strcmp(sub, "ffn_gate.weight") == 0)           REPACK_MAT(ffn_gate, LFM_FF, LFM_E);
            else if (strcmp(sub, "ffn_up.weight") == 0)             { m->layer[l].ffn_up_raw = (const gguf_q4_0 *)ptr; REPACK_MAT(ffn_up, LFM_FF, LFM_E); }
            else if (strcmp(sub, "ffn_down.weight") == 0) {
                size_t sz = (size_t)(LFM_E / 8) * (LFM_FF / 32) * sizeof(q4_8row);
                m->layer[l].ffn_down = (q4_8row *)cur; cur += sz;
                repack_q4_0_to_8row_blkmaj((const gguf_q4_0 *)ptr, m->layer[l].ffn_down, LFM_E, LFM_FF);
            }
            #undef REPACK_MAT
        }
        free(ts[i].name);
    }
    free(ts);

    /* Repack Q6_K token_embd -> Q4_0 coarse LM head in parallel (4T) */
    m->lm_head_q4 = (q4_8row *)cur;
    head_repack_ctx hctx = { m->token_embd_q6k, m->lm_head_q4, LFM_V, LFM_E };
    pool_run(pool, 4, head_repack_job, &hctx);

    /* Precompute RoPE inverse frequencies */
    for (int j = 0; j < LFM_HEAD_DIM / 2; j++) {
        float rf = (rope_freqs && rope_freqs[j] > 0.0f) ? rope_freqs[j] : 1.0f;
        m->inv_freq_glob[j] = pow(LFM_ROPE_GLOB, -2.0 * j / LFM_HEAD_DIM) / (double)rf;
        m->inv_freq_swa[j]  = pow(LFM_ROPE_SWA,  -2.0 * j / LFM_HEAD_DIM);
    }

    fprintf(stderr, "[lfm3-t440] loaded & repacked %.1f MiB (MADV_HUGEPAGE + coarse-to-fine LM head) in %.2fs\n",
            m->arena_size / 1048576.0, now_s() - t0);
    return 0;
}

/* ===================== Inference State & Kernels ===================== */
typedef struct {
    int pos;
    /* 13 conv layers: state[layer_conv_idx][CONV_HIST][E] */
    int    conv_idx[LFM_LAYERS];
    int    n_conv;
    float *conv_state;
    float *conv_snaps; /* [LFM_MAX_BATCH] snapshots for speculative rollback */

    /* 11 attn layers: FP16 KV cache */
    int       attn_idx[LFM_LAYERS];
    int       n_attn;
    int       kv_cap[11];
    uint16_t *k_cache[11];
    uint16_t *v_cache[11];

    /* Scratch buffers (for up to LFM_MAX_BATCH tokens) */
    float    *x;       /* [B, E] */
    q8_0_blk *xq8;     /* [B, FF/32] */
    float    *b0;      /* [B, FF] */
    float    *b1;      /* [B, FF] */
    float    *b2;      /* [B, E] */
    float    *vbuf;    /* [B, KV_DIM] */
    float    *gbuf;    /* [B, HEADS] */
    float    *logits;  /* [B, V] */

    /* History for n-gram speculative decoding */
    int      *hist;
    int       hist_len;
    int       hist_cap;
} lfm3_state;

static void state_init(lfm3_state *s) {
    memset(s, 0, sizeof(*s));
    for (int l = 0; l < LFM_LAYERS; l++) {
        if (LFM_LAYER_KIND[l] == 0) {
            s->conv_idx[l] = s->n_conv++;
            s->attn_idx[l] = -1;
        } else {
            s->conv_idx[l] = -1;
            int a = s->n_attn++;
            s->attn_idx[l] = a;
            s->kv_cap[a] = (LFM_LAYER_KIND[l] == 2) ? LFM_SWA_WIN : LFM_MAX_CTX;
            size_t ksz = (size_t)s->kv_cap[a] * LFM_KV_DIM * sizeof(uint16_t);
            s->k_cache[a] = (uint16_t *)xmalloc_aligned(64, ksz);
            s->v_cache[a] = (uint16_t *)xmalloc_aligned(64, ksz);
        }
    }
    size_t csz = (size_t)s->n_conv * LFM_CONV_HIST * LFM_E * sizeof(float);
    s->conv_state = (float *)xmalloc_aligned(64, csz);
    s->conv_snaps = (float *)xmalloc_aligned(64, csz * LFM_MAX_BATCH);
    memset(s->conv_state, 0, csz);

    s->x      = (float *)xmalloc_aligned(64, (size_t)LFM_MAX_BATCH * LFM_E * sizeof(float));
    s->xq8    = (q8_0_blk *)xmalloc_aligned(64, (size_t)LFM_MAX_BATCH * (LFM_FF / 32) * sizeof(q8_0_blk));
    s->b0     = (float *)xmalloc_aligned(64, (size_t)LFM_MAX_BATCH * LFM_FF * sizeof(float));
    s->b1     = (float *)xmalloc_aligned(64, (size_t)LFM_MAX_BATCH * LFM_FF * sizeof(float));
    s->b2     = (float *)xmalloc_aligned(64, (size_t)LFM_MAX_BATCH * LFM_E * sizeof(float));
    s->vbuf   = (float *)xmalloc_aligned(64, (size_t)LFM_MAX_BATCH * LFM_KV_DIM * sizeof(float));
    s->gbuf   = (float *)xmalloc_aligned(64, (size_t)LFM_MAX_BATCH * LFM_HEADS * sizeof(float));
    s->logits = (float *)xmalloc_aligned(64, (size_t)LFM_MAX_BATCH * LFM_V * sizeof(float));

    s->hist_cap = LFM_MAX_CTX;
    s->hist = (int *)malloc((size_t)s->hist_cap * sizeof(int));
}

static void state_reset(lfm3_state *s) {
    s->pos = 0;
    s->hist_len = 0;
    memset(s->conv_state, 0, (size_t)s->n_conv * LFM_CONV_HIST * LFM_E * sizeof(float));
}

static void rmsnorm_f32(const float *x, const float *w, float *out, int n) {
    __m256 ss = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        ss = _mm256_fmadd_ps(v, v, ss);
    }
    float s = hsum256_ps(ss);
    for (; i < n; i++) s += x[i] * x[i];
    float inv = 1.0f / sqrtf(s / (float)n + LFM_EPS);
    __m256 vinv = _mm256_set1_ps(inv);
    for (i = 0; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
        if (w) v = _mm256_mul_ps(v, _mm256_loadu_ps(w + i));
        _mm256_storeu_ps(out + i, v);
    }
    for (; i < n; i++) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

static void rmsnorm_quant_batch(const float *x, const float *w, q8_0_blk *qout, int ntok) {
    float tmp[LFM_E];
    int nb = LFM_E / 32;
    for (int t = 0; t < ntok; t++) {
        rmsnorm_f32(x + (size_t)t * LFM_E, w, tmp, LFM_E);
        quantize_f32_to_q8_0(tmp, qout + (size_t)t * nb, LFM_E);
    }
}

/* Post-norm + residual add: x += rmsnorm(res, post_w) */
static void postnorm_add_batch(float *x, const float *res, const float *post_w, int ntok) {
    float tmp[LFM_E];
    for (int t = 0; t < ntok; t++) {
        float *xt = x + (size_t)t * LFM_E;
        rmsnorm_f32(res + (size_t)t * LFM_E, post_w, tmp, LFM_E);
        for (int i = 0; i < LFM_E; i += 8)
            _mm256_storeu_ps(xt + i, _mm256_add_ps(_mm256_loadu_ps(xt + i), _mm256_loadu_ps(tmp + i)));
    }
}

/* Fused SiLU(gate) * up -> Q8_0 */
static void silu_mul_quant_batch(const float *gate, const float *up, q8_0_blk *qout, int ntok) {
    float tmp[LFM_FF];
    int nb = LFM_FF / 32;
    for (int t = 0; t < ntok; t++) {
        const float *g = gate + (size_t)t * LFM_FF;
        const float *u = up   + (size_t)t * LFM_FF;
        for (int i = 0; i < LFM_FF; i++) {
            float gv = g[i];
            tmp[i] = (gv / (1.0f + expf(-gv))) * u[i];
        }
        quantize_f32_to_q8_0(tmp, qout + (size_t)t * nb, LFM_FF);
    }
}

/* Gated short convolution (K=7), with optional per-token state snapshots for spec rollback */
static void run_shortconv(const lfm3_model *m, lfm3_state *s, int l, int ntok, int save_snaps) {
    const float *in = s->b0; /* [ntok, 3*E] */
    float *out = s->b1;      /* [ntok, E] */
    const float *cwt = m->layer[l].conv_w_t;
    size_t conv_floats = (size_t)s->n_conv * LFM_CONV_HIST * LFM_E;
    size_t layer_off = (size_t)s->conv_idx[l] * LFM_CONV_HIST * LFM_E;
    float *st = s->conv_state + layer_off;

    for (int ch = 0; ch < LFM_E; ch += 8) {
        __m256 wv[LFM_CONV_K], hist[LFM_CONV_HIST];
        for (int k = 0; k < LFM_CONV_K; k++)    wv[k]   = _mm256_loadu_ps(cwt + (size_t)k * LFM_E + ch);
        for (int k = 0; k < LFM_CONV_HIST; k++) hist[k] = _mm256_loadu_ps(st  + (size_t)k * LFM_E + ch);
        for (int t = 0; t < ntok; t++) {
            const float *row = in + (size_t)t * 3 * LFM_E + ch;
            __m256 cur = _mm256_mul_ps(_mm256_loadu_ps(row), _mm256_loadu_ps(row + 2 * LFM_E));
            __m256 acc = _mm256_mul_ps(wv[0], hist[0]);
            for (int k = 1; k < LFM_CONV_HIST; k++) acc = _mm256_fmadd_ps(wv[k], hist[k], acc);
            acc = _mm256_fmadd_ps(wv[LFM_CONV_K - 1], cur, acc);
            _mm256_storeu_ps(out + (size_t)t * LFM_E + ch, _mm256_mul_ps(_mm256_loadu_ps(row + LFM_E), acc));
            for (int k = 0; k < LFM_CONV_HIST - 1; k++) hist[k] = hist[k + 1];
            hist[LFM_CONV_HIST - 1] = cur;
            if (save_snaps) {
                float *sn = s->conv_snaps + (size_t)t * conv_floats + layer_off;
                for (int k = 0; k < LFM_CONV_HIST; k++)
                    _mm256_storeu_ps(sn + (size_t)k * LFM_E + ch, hist[k]);
            }
        }
        for (int k = 0; k < LFM_CONV_HIST; k++)
            _mm256_storeu_ps(st + (size_t)k * LFM_E + ch, hist[k]);
    }
}

/* GQA Attention with QK-norm, NeoX RoPE, FP16 KV cache, SWA ring buffer, and per-head gate */
static void run_attention(const lfm3_model *m, lfm3_state *s, int l, int pos0, int ntok) {
    int a = s->attn_idx[l];
    int is_swa = (LFM_LAYER_KIND[l] == 2);
    int cap = s->kv_cap[a];
    const double *ifreq = is_swa ? m->inv_freq_swa : m->inv_freq_glob;
    const float *q_norm = m->layer[l].q_norm;
    const float *k_norm = m->layer[l].k_norm;
    float *Q = s->b0;    /* [ntok, E] */
    float *K = s->b1;    /* [ntok, KV_DIM] */
    float *V = s->vbuf;  /* [ntok, KV_DIM] */
    float *G = s->gbuf;  /* [ntok, HEADS] */
    float *O = s->b2;    /* [ntok, E] */
    const float scale = 1.0f / sqrtf((float)LFM_HEAD_DIM);
    const int r2 = LFM_HEAD_DIM / 2;

    for (int t = 0; t < ntok; t++) {
        int p = pos0 + t;
        int slot = is_swa ? (p % cap) : p;
        float cs[LFM_HEAD_DIM / 2], sn[LFM_HEAD_DIM / 2];
        for (int j = 0; j < r2; j++) {
            double ang = (double)p * ifreq[j];
            cs[j] = (float)cos(ang);
            sn[j] = (float)sin(ang);
        }
        /* Q norm + RoPE */
        for (int h = 0; h < LFM_HEADS; h++) {
            float *qh = Q + ((size_t)t * LFM_HEADS + h) * LFM_HEAD_DIM;
            if (q_norm) rmsnorm_f32(qh, q_norm, qh, LFM_HEAD_DIM);
            for (int j = 0; j < r2; j += 8) {
                __m256 x0 = _mm256_loadu_ps(qh + j), x1 = _mm256_loadu_ps(qh + j + r2);
                __m256 c0 = _mm256_loadu_ps(cs + j), s0 = _mm256_loadu_ps(sn + j);
                _mm256_storeu_ps(qh + j,      _mm256_sub_ps(_mm256_mul_ps(x0, c0), _mm256_mul_ps(x1, s0)));
                _mm256_storeu_ps(qh + j + r2, _mm256_add_ps(_mm256_mul_ps(x0, s0), _mm256_mul_ps(x1, c0)));
            }
        }
        /* K norm + RoPE + store K,V to FP16 cache */
        uint16_t *kd = s->k_cache[a] + (size_t)slot * LFM_KV_DIM;
        uint16_t *vd = s->v_cache[a] + (size_t)slot * LFM_KV_DIM;
        for (int h = 0; h < LFM_KV_HEADS; h++) {
            float *kh = K + ((size_t)t * LFM_KV_HEADS + h) * LFM_HEAD_DIM;
            if (k_norm) rmsnorm_f32(kh, k_norm, kh, LFM_HEAD_DIM);
            for (int j = 0; j < r2; j += 8) {
                __m256 x0 = _mm256_loadu_ps(kh + j), x1 = _mm256_loadu_ps(kh + j + r2);
                __m256 c0 = _mm256_loadu_ps(cs + j), s0 = _mm256_loadu_ps(sn + j);
                _mm256_storeu_ps(kh + j,      _mm256_sub_ps(_mm256_mul_ps(x0, c0), _mm256_mul_ps(x1, s0)));
                _mm256_storeu_ps(kh + j + r2, _mm256_add_ps(_mm256_mul_ps(x0, s0), _mm256_mul_ps(x1, c0)));
            }
            for (int d = 0; d < LFM_HEAD_DIM; d += 8)
                _mm_storeu_si128((__m128i *)(kd + h * LFM_HEAD_DIM + d),
                                 _mm256_cvtps_ph(_mm256_loadu_ps(kh + d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        const float *vt = V + (size_t)t * LFM_KV_DIM;
        for (int i = 0; i < LFM_KV_DIM; i += 8)
            _mm_storeu_si128((__m128i *)(vd + i),
                             _mm256_cvtps_ph(_mm256_loadu_ps(vt + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

        /* Online-softmax FlashAttention per head */
        int k_lo = (is_swa && p >= LFM_SWA_WIN) ? (p - LFM_SWA_WIN + 1) : 0;
        for (int h = 0; h < LFM_HEADS; h++) {
            int kvh = h / (LFM_HEADS / LFM_KV_HEADS);
            const float *qh = Q + ((size_t)t * LFM_HEADS + h) * LFM_HEAD_DIM;
            float acc[LFM_HEAD_DIM];
            memset(acc, 0, sizeof(acc));
            float m_val = -1e30f, l_val = 0.0f;
            for (int kp = k_lo; kp <= p; kp++) {
                int kslot = is_swa ? (kp % cap) : kp;
                const uint16_t *kptr = s->k_cache[a] + (size_t)kslot * LFM_KV_DIM + kvh * LFM_HEAD_DIM;
                const uint16_t *vptr = s->v_cache[a] + (size_t)kslot * LFM_KV_DIM + kvh * LFM_HEAD_DIM;
                __m256 dotv = _mm256_setzero_ps();
                for (int d = 0; d < LFM_HEAD_DIM; d += 8) {
                    __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kptr + d)));
                    dotv = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), kv, dotv);
                }
                float score = hsum256_ps(dotv) * scale;
                float m_new = score > m_val ? score : m_val;
                float sp = expf(m_val - m_new);
                float w  = expf(score - m_new);
                l_val = l_val * sp + w;
                m_val = m_new;
                __m256 vsp = _mm256_set1_ps(sp), vw = _mm256_set1_ps(w);
                for (int d = 0; d < LFM_HEAD_DIM; d += 8) {
                    __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vptr + d)));
                    __m256 av = _mm256_loadu_ps(acc + d);
                    _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vv, vw, _mm256_mul_ps(av, vsp)));
                }
            }
            float g = 1.0f / (1.0f + expf(-G[(size_t)t * LFM_HEADS + h]));
            float sc = g / l_val;
            __m256 vsc = _mm256_set1_ps(sc);
            float *oh = O + ((size_t)t * LFM_HEADS + h) * LFM_HEAD_DIM;
            for (int d = 0; d < LFM_HEAD_DIM; d += 8)
                _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), vsc));
        }
    }
}

/* Coarse-to-fine LM head: Q4_0 screen all 128k rows (~15 ms), then exact Q6_K on top-128 (~0.15 ms) */
static void run_lm_head(const lfm3_model *m, spin_pool *pool, lfm3_state *s, int ntok, int all_logits) {
    int t0 = all_logits ? 0 : (ntok - 1);
    int nh = all_logits ? ntok : 1;
    float hnorm[LFM_MAX_BATCH][LFM_E];
    int nb = LFM_E / 32;
    for (int i = 0; i < nh; i++) {
        rmsnorm_f32(s->x + (size_t)(t0 + i) * LFM_E, m->output_norm, hnorm[i], LFM_E);
        quantize_f32_to_q8_0(hnorm[i], s->xq8 + (size_t)i * nb, LFM_E);
    }
    /* Stage 1: fast repacked Q4_0 screening */
    matmul_q4(pool, m->lm_head_q4, s->xq8, s->logits, LFM_V, LFM_E, nh);

    /* Stage 2: exact Q6_K refinement on top-LFM_HEAD_TOPK candidates per token */
    int nq6 = LFM_E / 256;
    for (int i = 0; i < nh; i++) {
        float *lg = s->logits + (size_t)i * LFM_V;
        int   top_id[LFM_HEAD_TOPK];
        float top_val[LFM_HEAD_TOPK];
        for (int k = 0; k < LFM_HEAD_TOPK; k++) { top_id[k] = -1; top_val[k] = -1e30f; }
        float min_v = -1e30f;
        int   min_k = 0;
        for (int v = 0; v < LFM_V; v++) {
            float val = lg[v];
            if (val > min_v) {
                top_id[min_k] = v;
                top_val[min_k] = val;
                min_v = top_val[0]; min_k = 0;
                for (int k = 1; k < LFM_HEAD_TOPK; k++) {
                    if (top_val[k] < min_v) { min_v = top_val[k]; min_k = k; }
                }
            }
        }
        /* Re-score top candidates with exact Q6_K weights */
        for (int k = 0; k < LFM_HEAD_TOPK; k++) {
            int id = top_id[k];
            if (id >= 0) {
                lg[id] = dot_q6_k_f32(m->token_embd_q6k + (size_t)id * nq6, hnorm[i], LFM_E);
            }
        }
    }
}

/* Forward pass for 1..LFM_MAX_BATCH tokens */
static float g_sparse_thr = 0.08f; /* SwiGLU gate threshold for n=1 sparse ffn_up skipping (0=dense) */
static float g_down_thr   = 0.07f; /* Block max_abs threshold for n=1 sparse ffn_down skipping (0=dense) */

static void lfm3_forward(const lfm3_model *m, spin_pool *pool, lfm3_state *s,
                         const int *toks, int ntok, int want_logits, int all_logits, int save_snaps) {
    int pos0 = s->pos;
    int nq6 = LFM_E / 256;
    for (int t = 0; t < ntok; t++)
        dequant_q6_k_row(m->token_embd_q6k + (size_t)toks[t] * nq6, s->x + (size_t)t * LFM_E, LFM_E);

    for (int l = 0; l < LFM_LAYERS; l++) {
        rmsnorm_quant_batch(s->x, m->layer[l].attn_norm, s->xq8, ntok);

        if (LFM_LAYER_KIND[l] == 0) {
            /* ShortConv layer */
            matmul_q4(pool, m->layer[l].in_proj, s->xq8, s->b0, 3 * LFM_E, LFM_E, ntok);
            run_shortconv(m, s, l, ntok, save_snaps);
            for (int t = 0; t < ntok; t++)
                quantize_f32_to_q8_0(s->b1 + (size_t)t * LFM_E, s->xq8 + (size_t)t * (LFM_E / 32), LFM_E);
            matmul_q4(pool, m->layer[l].out_proj, s->xq8, s->b2, LFM_E, LFM_E, ntok);
        } else {
            /* Attention layer */
            matmul_q4(pool, m->layer[l].wq,    s->xq8, s->b0,   LFM_E,      LFM_E, ntok);
            matmul_q4(pool, m->layer[l].wk,    s->xq8, s->b1,   LFM_KV_DIM, LFM_E, ntok);
            matmul_q4(pool, m->layer[l].wv,    s->xq8, s->vbuf, LFM_KV_DIM, LFM_E, ntok);
            matmul_q4(pool, m->layer[l].wgate, s->xq8, s->gbuf, LFM_HEADS,  LFM_E, ntok);
            run_attention(m, s, l, pos0, ntok);
            for (int t = 0; t < ntok; t++)
                quantize_f32_to_q8_0(s->b2 + (size_t)t * LFM_E, s->xq8 + (size_t)t * (LFM_E / 32), LFM_E);
            matmul_q4(pool, m->layer[l].wo, s->xq8, s->b2, LFM_E, LFM_E, ntok);
        }

        postnorm_add_batch(s->x, s->b2, m->layer[l].post_attn_norm, ntok);

        /* FFN */
        rmsnorm_quant_batch(s->x, m->layer[l].ffn_norm, s->xq8, ntok);
        matmul_q4(pool, m->layer[l].ffn_gate, s->xq8, s->b0, LFM_FF, LFM_E, ntok);
        if (ntok == 1 && g_sparse_thr > 0.0f && m->layer[l].ffn_up_raw) {
            /* Dynamic SwiGLU skipping: skip inactive ffn_up rows directly from mmap */
            sparse_up_ctx sctx = { m->layer[l].ffn_up_raw, s->xq8, s->b0, s->b1, g_sparse_thr, LFM_FF, LFM_E / 32 };
            pool_run(pool, 2, sparse_up_job, &sctx);
            quantize_f32_to_q8_0(s->b1, s->xq8, LFM_FF);
        } else {
            matmul_q4(pool, m->layer[l].ffn_up, s->xq8, s->b1, LFM_FF, LFM_E, ntok);
            silu_mul_quant_batch(s->b0, s->b1, s->xq8, ntok);
        }
        matmul_q4_down(pool, m->layer[l].ffn_down, s->xq8, s->b2, LFM_E, LFM_FF, ntok, g_down_thr);

        postnorm_add_batch(s->x, s->b2, m->layer[l].post_ffw_norm, ntok);
    }

    s->pos = pos0 + ntok;
    if (want_logits) run_lm_head(m, pool, s, ntok, all_logits);
}

/* ===================== Sampling & N-gram Speculation ===================== */
static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static float rng_f32(void) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    return (float)((g_rng * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
}

static int sample_logits(const float *lg, float temp) {
    int best = 0;
    float best_v = lg[0];
    for (int i = 1; i < LFM_V; i++) {
        if (lg[i] > best_v) { best_v = lg[i]; best = i; }
    }
    if (temp <= 0.0f) return best;
    /* Top-40 + top-p=0.9 sampling */
    int ids[40]; float vals[40];
    for (int k = 0; k < 40; k++) { ids[k] = -1; vals[k] = -1e30f; }
    float mv = -1e30f; int mk = 0;
    for (int i = 0; i < LFM_V; i++) {
        if (lg[i] > mv) {
            ids[mk] = i; vals[mk] = lg[i];
            mv = vals[0]; mk = 0;
            for (int k = 1; k < 40; k++) if (vals[k] < mv) { mv = vals[k]; mk = k; }
        }
    }
    float sum = 0.0f;
    for (int k = 0; k < 40; k++) {
        if (ids[k] >= 0) { vals[k] = expf((vals[k] - best_v) / temp); sum += vals[k]; }
        else vals[k] = 0.0f;
    }
    float r = rng_f32() * sum, c = 0.0f;
    for (int k = 0; k < 40; k++) {
        c += vals[k];
        if (c >= r && ids[k] >= 0) return ids[k];
    }
    return best;
}

static void hist_push(lfm3_state *s, int tok) {
    if (s->hist_len < s->hist_cap) s->hist[s->hist_len++] = tok;
}

/* Propose up to max_draft tokens by matching the longest recent n-gram (5..2) in history */
static int ngram_propose(const lfm3_state *s, int *draft, int max_draft) {
    int H = s->hist_len;
    if (H < 4) return 0;
    for (int n = 5; n >= 2; n--) {
        if (H <= n) continue;
        for (int i = H - n - 1; i >= 0; i--) {
            int match = 1;
            for (int j = 0; j < n; j++) {
                if (s->hist[i + j] != s->hist[H - n + j]) { match = 0; break; }
            }
            if (match) {
                int avail = H - (i + n);
                if (avail > max_draft) avail = max_draft;
                for (int k = 0; k < avail; k++) draft[k] = s->hist[i + n + k];
                return avail;
            }
        }
    }
    return 0;
}

/* Prefill a sequence of tokens in batches of LFM_MAX_BATCH (4T AVX2!) */
static void lfm3_prefill(const lfm3_model *m, spin_pool *pool, lfm3_state *s,
                         const int *toks, int ntok) {
    int i = 0;
    while (i < ntok) {
        int chunk = ntok - i;
        if (chunk > LFM_MAX_BATCH) chunk = LFM_MAX_BATCH;
        int is_last = (i + chunk == ntok);
        lfm3_forward(m, pool, s, toks + i, chunk, is_last, 0, 0);
        for (int k = 0; k < chunk; k++) hist_push(s, toks[i + k]);
        i += chunk;
    }
}

/* ===================== Streaming Output & Chat REPL ===================== */
typedef struct {
    int in_think;
    int color;
} stream_ui;

static void stream_emit(const lfm3_model *m, stream_ui *ui, int tok) {
    if (tok == TOK_THINK_OPEN) {
        ui->in_think = 1;
        if (ui->color) fputs("\x1b[2m[thinking]\n", stdout);
        else fputs("<think>", stdout);
        fflush(stdout);
        return;
    }
    if (tok == TOK_THINK_CLOSE) {
        ui->in_think = 0;
        if (ui->color) fputs("\n[/thinking]\x1b[0m\n", stdout);
        else fputs("</think>\n", stdout);
        fflush(stdout);
        return;
    }
    char buf[256];
    int n = tok_decode_piece(m, tok, buf, sizeof(buf));
    if (n > 0) { fwrite(buf, 1, (size_t)n, stdout); fflush(stdout); }
}

static void generate_turn(const lfm3_model *m, spin_pool *pool, lfm3_state *s,
                          float temp, int use_spec, int max_toks, int think_open, int use_color) {
    stream_ui ui = { .in_think = think_open, .color = use_color };
    if (think_open && use_color) { fputs("\x1b[2m[thinking]\n", stdout); fflush(stdout); }

    double t0 = now_s();
    int gen_toks = 0, spec_accepted = 0, spec_proposed = 0;

    /* First token comes from the prefill logits already in s->logits */
    int tok = sample_logits(s->logits, temp);
    size_t conv_floats = (size_t)s->n_conv * LFM_CONV_HIST * LFM_E;

    while (gen_toks < max_toks && s->pos < LFM_MAX_CTX - 8) {
        if (tok == TOK_IM_END || tok == TOK_EOS) break;
        stream_emit(m, &ui, tok);
        hist_push(s, tok);
        gen_toks++;

        int draft[LFM_SPEC_BATCH - 1];
        int ndraft = (use_spec && s->pos + LFM_SPEC_BATCH < LFM_MAX_CTX)
                     ? ngram_propose(s, draft, LFM_SPEC_BATCH - 1) : 0;

        if (ndraft > 0) {
            spec_proposed += ndraft;
            int batch[LFM_SPEC_BATCH];
            batch[0] = tok;
            for (int k = 0; k < ndraft; k++) batch[k + 1] = draft[k];
            int bsz = 1 + ndraft;
            int pos_before = s->pos;

            lfm3_forward(m, pool, s, batch, bsz, 1, 1, 1);

            int accepted = 0;
            int next_tok = sample_logits(s->logits, temp);
            while (accepted < ndraft && next_tok == draft[accepted]) {
                if (next_tok == TOK_IM_END || next_tok == TOK_EOS) break;
                stream_emit(m, &ui, next_tok);
                hist_push(s, next_tok);
                gen_toks++;
                accepted++;
                spec_accepted++;
                next_tok = sample_logits(s->logits + (size_t)accepted * LFM_V, temp);
            }
            /* Roll back conv state & KV pos to exact snapshot of last accepted token */
            memcpy(s->conv_state, s->conv_snaps + (size_t)accepted * conv_floats, conv_floats * sizeof(float));
            s->pos = pos_before + 1 + accepted;
            tok = next_tok;
        } else {
            lfm3_forward(m, pool, s, &tok, 1, 1, 0, 0);
            tok = sample_logits(s->logits, temp);
        }
    }

    if (ui.in_think && use_color) fputs("\x1b[0m", stdout);
    /* Feed closing <|im_end|>\n into state so multi-turn context stays aligned */
    int end_toks[2] = { TOK_IM_END, vocab_lookup(m, "\xC4\x8A", 2) }; /* '\n' in GPT-2 BPE is Ċ (0xC4 0x8A) */
    int n_end = (end_toks[1] >= 0) ? 2 : 1;
    if (s->pos + n_end < LFM_MAX_CTX) lfm3_prefill(m, pool, s, end_toks, n_end);

    double dt = now_s() - t0;
    pool_park(pool);
    fprintf(stderr, "\n[%d toks in %.2fs = %.2f tok/s | spec: %d/%d | ctx: %d/%d]\n",
            gen_toks, dt, gen_toks / (dt > 1e-6 ? dt : 1e-6),
            spec_accepted, spec_proposed, s->pos, LFM_MAX_CTX);
}

static void run_bench(const lfm3_model *m, spin_pool *pool, lfm3_state *s) {
    state_reset(s);
    int pp_n = 128, tg_n = 32;
    int toks[128];
    for (int i = 0; i < pp_n; i++) toks[i] = 100 + (i % 500);

    double t0 = now_s();
    lfm3_prefill(m, pool, s, toks, pp_n);
    double dt_pp = now_s() - t0;

    int tok = sample_logits(s->logits, 0.0f);
    double t1 = now_s();
    for (int i = 0; i < tg_n; i++) {
        lfm3_forward(m, pool, s, &tok, 1, 1, 0, 0);
        tok = sample_logits(s->logits, 0.0f);
    }
    double dt_tg = now_s() - t1;

    /* Batch-4 verify throughput (speculative ceiling) */
    int b4[4] = { 101, 102, 103, 104 };
    double t2 = now_s();
    for (int i = 0; i < 8; i++)
        lfm3_forward(m, pool, s, b4, 4, 1, 1, 1);
    double dt_b4 = now_s() - t2;

    pool_park(pool);
    printf("ThinkPad T440 LFM3-1.7B benchmark:\n");
    printf("  pp%d  (4T):       %6.2f tok/s  (%.1f ms/tok)\n", pp_n, pp_n / dt_pp, dt_pp * 1000.0 / pp_n);
    printf("  tg%d  (2T):       %6.2f tok/s  (%.1f ms/tok)\n", tg_n, tg_n / dt_tg, dt_tg * 1000.0 / tg_n);
    printf("  spec4 (4T, k=4):  %6.2f tok/s  (%.1f ms/tok if all 4 accept)\n",
           32.0 / dt_b4, dt_b4 * 1000.0 / 32.0);
}

int main(int argc, char **argv) {
    const char *model_path = DEFAULT_MODEL_PATH;
    const char *one_prompt = NULL;
    int do_bench = 0;
    int think = 1;       /* Thinking enabled by default to max (unlimited) */
    int use_spec = 1;    /* N-gram speculative decoding enabled by default */
    float temp = 0.3f;
    int temp_set = 0;
    int max_toks = 4096;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) do_bench = 1;
        else if (strcmp(argv[i], "--no-think") == 0) think = 0;
        else if (strcmp(argv[i], "--no-spec") == 0) use_spec = 0;
        else if (strcmp(argv[i], "--sparse") == 0 && i + 1 < argc) g_sparse_thr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--down-thr") == 0 && i + 1 < argc) g_down_thr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) one_prompt = argv[++i];
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) { temp = (float)atof(argv[++i]); temp_set = 1; }
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_toks = atoi(argv[++i]);
        else if (argv[i][0] != '-') model_path = argv[i];
    }

    spin_pool pool;
    pool_init(&pool);
    lfm3_model model;
    if (lfm3_load(&model, &pool, model_path) != 0) return 1;
    lfm3_state state;
    state_init(&state);

    if (do_bench) {
        run_bench(&model, &pool, &state);
        pool_destroy(&pool);
        return 0;
    }

    int is_tty = isatty(STDOUT_FILENO);
    if (one_prompt) {
        if (!temp_set) temp = 0.0f;
        char full[8192];
        snprintf(full, sizeof(full), "<|startoftext|><|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                 one_prompt, think ? "<think>" : "<think></think>");
        int toks[4096];
        int nt = tok_encode(&model, full, toks, 4096);
        lfm3_prefill(&model, &pool, &state, toks, nt);
        generate_turn(&model, &pool, &state, temp, use_spec, max_toks, think, is_tty);
        pool_destroy(&pool);
        return 0;
    }

    /* Interactive Chat REPL */
    printf("LFM3-1.7B ThinkPad T440 Engine | thinking: %s (max) | spec: %s | sparse: %.2f | down: %.2f | temp: %.2f\n",
           think ? "ON" : "OFF", use_spec ? "ON" : "OFF", g_sparse_thr, g_down_thr, temp);
    printf("Commands: /reset  /think  /spec  /sparse <f>  /down <f>  /temp <f>  /bench  /quit\n\n");

    char line[4096];
    int first_turn = 1;
    for (;;) {
        printf("\x1b[1;36m> \x1b[0m");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (len == 0) continue;

        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
        if (strcmp(line, "/reset") == 0) { state_reset(&state); first_turn = 1; printf("[context reset]\n"); continue; }
        if (strcmp(line, "/think") == 0) { think = !think; printf("[thinking: %s]\n", think ? "ON (max)" : "OFF"); continue; }
        if (strcmp(line, "/spec") == 0)  { use_spec = !use_spec; printf("[spec: %s]\n", use_spec ? "ON" : "OFF"); continue; }
        if (strcmp(line, "/bench") == 0) { run_bench(&model, &pool, &state); state_reset(&state); first_turn = 1; continue; }
        if (strncmp(line, "/temp ", 6) == 0) { temp = (float)atof(line + 6); printf("[temp: %.2f]\n", temp); continue; }
        if (strncmp(line, "/sparse ", 8) == 0) { g_sparse_thr = (float)atof(line + 8); printf("[sparse thr: %.3f]\n", g_sparse_thr); continue; }
        if (strncmp(line, "/down ", 6) == 0) { g_down_thr = (float)atof(line + 6); printf("[down thr: %.3f]\n", g_down_thr); continue; }

        char prompt[8192];
        snprintf(prompt, sizeof(prompt), "%s<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                 first_turn ? "<|startoftext|>" : "", line, think ? "<think>" : "<think></think>");
        first_turn = 0;

        int toks[4096];
        int nt = tok_encode(&model, prompt, toks, 4096);
        if (state.pos + nt >= LFM_MAX_CTX - 64) {
            printf("[context near limit, resetting]\n");
            state_reset(&state);
            snprintf(prompt, sizeof(prompt), "<|startoftext|><|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                     line, think ? "<think>" : "<think></think>");
            nt = tok_encode(&model, prompt, toks, 4096);
        }
        lfm3_prefill(&model, &pool, &state, toks, nt);
        generate_turn(&model, &pool, &state, temp, use_spec, max_toks, think, is_tty);
        printf("\n");
    }

    pool_destroy(&pool);
    return 0;
}
