/* The portable DAC kernels are always available. On x86 GCC/Clang, only
 * explicitly targeted functions use AVX/FMA, even in a baseline build. */
#include "dac_model.h"
#include "model_loader.h"
#include "../include/tsac.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <malloc.h>
typedef HANDLE tsac_thread_t;
typedef void *(*tsac_thread_fn)(void *);
typedef struct { tsac_thread_fn fn; void *arg; } tsac_win_trampoline_t;
static DWORD WINAPI tsac_win_thread_proc(LPVOID p) {
    tsac_win_trampoline_t t = *(tsac_win_trampoline_t *)p;
    free(p);
    t.fn(t.arg);
    return 0;
}
static inline int tsac_thread_create(tsac_thread_t *th, tsac_thread_fn fn, void *arg) {
    tsac_win_trampoline_t *t = (tsac_win_trampoline_t *)malloc(sizeof(*t));
    if (!t) return -1;
    t->fn = fn; t->arg = arg;
    *th = CreateThread(NULL, 0, tsac_win_thread_proc, t, 0, NULL);
    if (!*th) { free(t); return -1; }
    return 0;
}
static inline void tsac_thread_join(tsac_thread_t th) {
    if (th) { WaitForSingleObject(th, INFINITE); CloseHandle(th); }
}
#else
#include <pthread.h>
#include <alloca.h>
typedef pthread_t tsac_thread_t;
typedef void *(*tsac_thread_fn)(void *);
static inline int tsac_thread_create(tsac_thread_t *th, tsac_thread_fn fn, void *arg) {
    return pthread_create(th, NULL, fn, arg);
}
static inline void tsac_thread_join(tsac_thread_t th) {
    pthread_join(th, NULL);
}
#endif

/* Run any shard the OS cannot schedule on the calling thread.  Only
 * successful launches occupy slots in the array passed to join(). */
static void tsac_start_or_run(tsac_thread_t *ids, int *launched,
                              tsac_thread_fn fn, void *job) {
    if (tsac_thread_create(&ids[*launched], fn, job) == 0)
        ++*launched;
    else
        fn(job);
}

#if !defined(TSAC_SCALAR_ONLY) && !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))
/* MSVC lacks function target attributes. Only the explicit AVX2 build
 * should compile these intrinsics there, never the portable binary. */
#if (defined(_MSC_VER) && defined(__AVX2__)) || \
    (!defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__)))
#include <immintrin.h>
#define TSAC_X86_KERNELS 1
#endif
#endif

#define BATCH_FRAMES    16
#define CONTEXT_PAD     10
#define DEBUG_DECODER    0

#if DEBUG_DECODER
#define DBG(...) fprintf(stderr, __VA_ARGS__)
#else
#define DBG(...) ((void)0)
#endif

extern void conv1d_s(float*, const float*, const float*, const float*, int, int, int, int);
extern void convt1d_s(float*, const float*, const float*, int, int, int, int, int, int);
extern void snake_s(float*, const float*, const float*, int, int);

typedef struct {
    int oc_start, oc_end;
    float *o;
    const float *x, *w, *b;
    int T, K, Ci, Co;
    void (*kernel)(float*,const float*,const float*,const float*,int,int,int,int);
} Conv1dJob;
#include "cpu_threads.inc"
    for (int t = 0; t < nt; t++) {
        jobs[t] = (AddJob){
            .start = t * per,
            .end   = (t + 1) * per < n ? (t + 1) * per : n,
            .o = o, .x = x, .y = y
        };
        tsac_start_or_run(tid, &launched, add_thread, &jobs[t]);
    }
    for (int t = 0; t < launched; t++) tsac_thread_join(tid[t]);
    free(tid);
    free(jobs);
}

/* ================================================================ */
/*  CPU feature detection                                           */
/* ================================================================ */

typedef enum { SIMD_SCALAR, SIMD_AVX, SIMD_AVX2, SIMD_AVX512 } SimdLevel;

static SimdLevel cpu_simd_level(void) {
#ifdef TSAC_X86_KERNELS
#ifdef _MSC_VER
    /* /arch:AVX2 is an explicit minimum target, not a portable build. */
    return SIMD_AVX2;
#else
    /* These predicates include OS support for saving the vector state.
     * AVX alone (e.g. Sandy Bridge) is NOT sufficient for our FMA kernels. */
    if (__builtin_cpu_supports("avx") && __builtin_cpu_supports("fma")) {
#ifdef __AVX512F__
        if (__builtin_cpu_supports("avx512f")) return SIMD_AVX512;
#endif
        if (__builtin_cpu_supports("avx2")) return SIMD_AVX2;
        return SIMD_AVX;
    }
#endif
#endif
    /* ARM and RISC-V prototype kernels do not yet agree with the scalar
     * tensor layout. Do not advertise or dispatch them, even on SVE/RVV. */
    return SIMD_SCALAR;
}

const char *cpu_simd_name(void) {
    switch (cpu_simd_level()) {
        case SIMD_AVX512: return "AVX-512F";
        case SIMD_AVX2: return "AVX2+FMA";
        case SIMD_AVX: return "AVX+FMA";
        default: return "scalar";
    }
}

/* ================================================================ */
/*  Tensor finder                                                   */
#include "cpu_simd.inc"

typedef struct {
    void (*conv1d)(float*,const float*,const float*,const float*,int,int,int,int);
    void (*conv_transpose1d)(float*,const float*,const float*,int,int,int,int,int,int);
    void (*group_norm)(float*,const float*,const float*,const float*,int,int,int,float);
    void (*snake)(float*,const float*,const float*,int,int);
    void (*add)(float*,const float*,const float*,int);
} CPUOps;

static CPUOps get_ops(void) {
    CPUOps ops = { conv1d_s, convt1d_s, gn_s, snake_s, NULL };
#ifdef TSAC_X86_KERNELS
    switch (cpu_simd_level()) {
#ifdef __AVX512F__
        case SIMD_AVX512:
            ops.conv1d = conv1d_avx512;
            ops.conv_transpose1d = convt1d_avx512;
            ops.snake = snake_avx512;
            ops.add = add_avx512;
            break;
#endif
        case SIMD_AVX2:
            ops.conv1d = conv1d_avx2;
            ops.conv_transpose1d = convt1d_avx2;
            ops.snake = snake_avx2;
            ops.add = add_avx2;
            break;
        case SIMD_AVX:
            ops.conv1d = conv1d_avx;
            ops.conv_transpose1d = convt1d_avx;
            ops.snake = snake_avx;
            ops.add = add_avx;
            break;
        default: break;
    }
#endif
    return ops;
}

/* ================================================================ */
/*  BF8 Dequantization                                              */
/* ================================================================ */

/* Dequantize BF8/float32 weight tensor with L2 normalization.
 * Handles 3 formats: float32, uint8, grouped BF8 with scale bytes.
 * Detects convtranspose via is_ct flag (bias dims match).
 * Output layout: [Co, Ci, K] for all conv types. */
static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* Dequantize a libnc tensor (F32, BF16, BF8 gs=32, BF8L gs=256) into flat [d2][d1][d0] float32. */
int tsac_dequant_tensor_f32(const DACTensor *t, float *dst) {
    if (!t || !dst) return -1;
    int total = 1;
    for (int i = 0; i < t->ndims; i++) total *= t->dims[i];
    if (total <= 0) return -1;

    uint32_t nt = t->nc_type;
    if (nt == 0 || t->elem_size == 4) {
        if (t->data_size < total * 4) return -1;
        memcpy(dst, t->data, (size_t)total * sizeof(float));
        return 0;
    }
    if (nt == 1) {
        if (t->data_size < total * 2) return -1;
        const uint16_t *src = (const uint16_t *)t->data;
        for (int i = 0; i < total; i++) dst[i] = bf16_to_f32(src[i]);
        return 0;
    }
    if (nt == 11 || nt == 14) {
        int gs = (nt == 11) ? 32 : 256;
        int d0 = t->dims[0];
        int d1 = (t->ndims >= 2) ? t->dims[1] : 1;
        int d2 = 1;
        for (int i = 2; i < t->ndims; i++) d2 *= t->dims[i];
        if (d0 % gs != 0) return -1;

        size_t val_bytes = ((size_t)d0 * (size_t)d1 * (size_t)d2 + 255U) & ~(size_t)255U;
        int n_g = d0 / gs;
        int d1_pad = (d1 + 7) & ~7;
        size_t scale_elems = (size_t)d2 * (size_t)n_g * (size_t)d1_pad;
        if ((size_t)t->data_size < val_bytes + scale_elems * 2U) return -1;

        const int8_t *vals = (const int8_t *)t->data;
        const uint16_t *scales = (const uint16_t *)(t->data + val_bytes);

        for (int i2 = 0; i2 < d2; i2++) {
            for (int i1 = 0; i1 < d1; i1++) {
                size_t row_off = ((size_t)i2 * (size_t)d1 + (size_t)i1) * (size_t)d0;
                for (int g = 0; g < n_g; g++) {
                    uint16_t s_u16 = scales[((size_t)i2 * (size_t)n_g + (size_t)g) * (size_t)d1_pad + (size_t)i1];
                    float scale = bf16_to_f32(s_u16);
                    size_t base = row_off + (size_t)g * (size_t)gs;
                    for (int j = 0; j < gs; j++) {
                        dst[base + (size_t)j] = (float)vals[base + (size_t)j] * scale;
                    }
                }
            }
        }
        return 0;
    }
    return -1;
}

float *dequant_weights(const DACTensor *weight_v, const DACTensor *weight_g,
                       const DACTensor *bias,
                       int *out_Ci, int *out_K, int *out_Co, int *is_conv_transpose) {
    if (!weight_v || weight_v->ndims != 3) return NULL;

    int d0 = weight_v->dims[0];
    int d1 = weight_v->dims[1];
    int d2 = weight_v->dims[2];

    const char *name = weight_v->name;
    int is_ct = (d0 != d2 && bias && bias->dims[0] == d0 &&
                 !(name && strstr(name, "block.4.weight_v"))) ? 1 : 0;
    int Co = is_ct ? d0 : d2;
    int K  = d1;
    int Ci = is_ct ? d2 : d0;

    if (is_conv_transpose) *is_conv_transpose = is_ct;
    *out_Ci = Ci;
    *out_K  = K;
    *out_Co = Co;

    size_t total_size = (size_t)d0 * (size_t)d1 * (size_t)d2;
    float *w_f32 = (float *)malloc(total_size * sizeof(float));
    if (!w_f32) return NULL;

    if (weight_v->elem_size == 0) {
        memcpy(w_f32, weight_v->data, total_size * sizeof(float));
        return w_f32;
    }

    float *src_f32 = (float *)malloc(total_size * sizeof(float));
    if (!src_f32) { free(w_f32); return NULL; }

    if (tsac_dequant_tensor_f32(weight_v, src_f32) != 0) {
        free(src_f32);
        free(w_f32);
        return NULL;
    }

    /* Apply standard PyTorch weight_norm uniformly across d2:
     * src_f32 is in libnc column-major [d2][d1][d0].
     * For Conv1d: [Co][K][Ci], weight_g has d2=Co entries.
     * For ConvTranspose1d: [Ci][K][Co], weight_g has d2=Ci entries. */
    if (weight_g && weight_g->data) {
        const float *g_data = (const float *)weight_g->data;
        size_t slice_len = (size_t)d1 * (size_t)d0;
        for (int i2 = 0; i2 < d2; i2++) {
            float *sl = src_f32 + (size_t)i2 * slice_len;
            double sum2 = 0.0;
            for (size_t j = 0; j < slice_len; j++) sum2 += (double)sl[j] * (double)sl[j];
            float scale = g_data[i2] / sqrtf((float)sum2 + 1e-12f);
            for (size_t j = 0; j < slice_len; j++) sl[j] *= scale;
        }
    }

    /* Transpose from [d2][d1][d0] into kernel layout:
     * - Conv1d (is_ct=0): src [Co][K][Ci] -> dst [Co][Ci][K]
     * - ConvT1d (is_ct=1): src [Ci][K][Co] -> dst [Co][K][Ci] */
    if (is_ct) {
        for (int ci = 0; ci < Ci; ci++) {
            for (int k = 0; k < K; k++) {
                for (int co = 0; co < Co; co++) {
                    w_f32[((size_t)co * K + k) * Ci + ci] =
                        src_f32[((size_t)ci * K + k) * Co + co];
                }
            }
        }
    } else {
        for (int co = 0; co < Co; co++) {
            for (int k = 0; k < K; k++) {
                for (int ci = 0; ci < Ci; ci++) {
                    w_f32[((size_t)co * Ci + ci) * K + k] =
                        src_f32[((size_t)co * K + k) * Ci + ci];
                }
            }
        }
    }

    free(src_f32);
    return w_f32;
}

/* ================================================================ */
/*  Activation dump (for GDB comparison with original tsac)         */
/* ================================================================ */

#if DEBUG_DECODER
static int dump_count = 0;

static void dump_activation(const float *data, int n, const char *name) {
    char path[256];
    snprintf(path, sizeof(path), "/tmp/act_%s.bin", name);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(data, sizeof(float), n, f);
        fclose(f);
    }
    float max_v = 0, sum = 0, sum2 = 0;
    for (int i = 0; i < n; i++) { float a = fabsf(data[i]); if (a > max_v) max_v = a; sum += data[i]; sum2 += data[i]*data[i]; }
    fprintf(stderr, "[ACT] %s: n=%d max_abs=%.2f rms=%.4f mean=%.4f\n", name, n, max_v, sqrtf(sum2/n), sum/n);
}

static int count_nan(const float *data, int n) {
    int count = 0;
    for (int i = 0; i < n; i++) if (isnan(data[i])) count++;
    return count;
}

#define DUMP_ACT(data, n, name) dump_activation(data, n, name)
#else
#define DUMP_ACT(data, n, name) ((void)0)
#endif

/* Decode one batch of codebook indices through the full DAC graph.
 * RVQ lookup → model.0 conv1d → 4× ResidualBlock → model.5 snake → model.6 conv1d → tanh.
 * Returns TSAC_OK or error code. */
static int decode_batch(DACTensor *ts, int nt,
                        const int *codes, int n_cb, int code_offset,
                        int ctx_frames, int n_threads,
                        float *pcm, int n_samples, int ch,
                        int batch_start, int batch_frames,
                        int total_upscale, CPUOps ops)
{
    int rvq_dim = 1024;

    /* RVQ lookup for ctx_frames starting at code_offset */
    float *rvq_out = (float *)calloc(1024 * ctx_frames, sizeof(float));
    if (!rvq_out) return TSAC_ERR_MEMORY;

    for (int cb = 0; cb < n_cb && cb < 12; cb++) {
        char cb_name[128], op_wv_name[128], op_wg_name[128], op_b_name[128];
        snprintf(cb_name, sizeof(cb_name), "quantizer.quantizers.%d.codebook.weight", cb);
        snprintf(op_wv_name, sizeof(op_wv_name), "quantizer.quantizers.%d.out_proj.weight_v", cb);
        snprintf(op_wg_name, sizeof(op_wg_name), "quantizer.quantizers.%d.out_proj.weight_g", cb);
        snprintf(op_b_name, sizeof(op_b_name), "quantizer.quantizers.%d.out_proj.bias", cb);

        DACTensor *cb_t = tf(ts, nt, cb_name);
        DACTensor *op_wv = tf(ts, nt, op_wv_name);
        DACTensor *op_wg = tf(ts, nt, op_wg_name);
        DACTensor *op_b  = tf(ts, nt, op_b_name);
        if (!cb_t || !op_wv) continue;

        int op_Ci, op_K, op_Co, dummy;
        float *op_f32 = dequant_weights(op_wv, op_wg, op_b, &op_Ci, &op_K, &op_Co, &dummy);
        if (!op_f32) continue;

        const float *cb_data = (const float *)cb_t->data; /* [1024][8] */
        const float *op_b_data = op_b ? (const float *)op_b->data : NULL;
        int vocab = cb_t->dims[1];
        int emb_dim = cb_t->dims[0];

        for (int f = 0; f < ctx_frames; f++) {
            int code_idx = (code_offset + f) * n_cb + cb;
            int raw = codes[code_idx];
            if (raw < 0) raw = 0;
            if (raw >= vocab) raw = vocab - 1;
            const float *emb = cb_data + (size_t)raw * emb_dim;

            for (int d = 0; d < op_Co && d < rvq_dim; d++) {
                float sum = op_b_data ? op_b_data[d] : 0.0f;
                const float *wrow = op_f32 + (size_t)d * op_Ci;
                for (int o = 0; o < emb_dim && o < op_Ci; o++)
                    sum += emb[o] * wrow[o];
                rvq_out[d * ctx_frames + f] += sum;
            }
        }
        free(op_f32);
    }

    DUMP_ACT(rvq_out, 1024*ctx_frames, "rvq_out");
    DBG("[DEBUG] RVQ NaN: %d/%d\n", count_nan(rvq_out, 1024*ctx_frames), 1024*ctx_frames);

    /* model.0 conv1d */
    DACTensor *m0_wv = tf(ts, nt, "decoder.model.0.weight_v");
    DACTensor *m0_wg = tf(ts, nt, "decoder.model.0.weight_g");
    DACTensor *m0_b  = tf(ts, nt, "decoder.model.0.bias");

    int m0_Ci = 1024, m0_K = 7, m0_Co = 1536;
    float *m0_w = dequant_weights(m0_wv, m0_wg, m0_b, &m0_Ci, &m0_K, &m0_Co, NULL);
    const float *m0_b_data = m0_b ? (const float *)m0_b->data : NULL;

    float *buf0 = (float *)malloc((size_t)m0_Co * ctx_frames * sizeof(float));
    if (!buf0) { free(rvq_out); free(m0_w); return TSAC_ERR_MEMORY; }
    memset(buf0, 0, (size_t)m0_Co * ctx_frames * sizeof(float));

    if (m0_w) {
        conv1d_parallel(ops.conv1d, buf0, rvq_out, m0_w, m0_b_data,
                        ctx_frames, m0_K, m0_Ci, m0_Co, n_threads);
    }
    free(rvq_out);
    free(m0_w);
    DUMP_ACT(buf0, m0_Co*ctx_frames, "m0_conv1d");

    DBG("[DEBUG] After m0 conv1d NaN: %d/%d\n", count_nan(buf0, m0_Co*ctx_frames), m0_Co*ctx_frames);
    {
        float max_v = 0;
        for (int i = 0; i < m0_Co * ctx_frames; i++) { float a = fabsf(buf0[i]); if (a > max_v) max_v = a; }
        DBG("[DEBUG] After m0 conv1d max_abs=%.2f\n", max_v);
        DBG("[DEBUG] After m0 conv1d [0..5]: %.4f %.4f %.4f %.4f %.4f %.4f\n", buf0[0],buf0[1],buf0[2],buf0[3],buf0[4],buf0[5]);
    }

    float *current = buf0;
#include "cpu_tail.inc"
