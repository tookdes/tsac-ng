/*
 * tsac_normal_decode.c — Normal-mode TSAC Transformer + Range Coder encode & decode.
 *
 * CPU entropy path shared by the public CPU and Vulkan codecs:
 *   - Supports single-stream & multi-stream (n_streams >= 1, n_ch_streams >= 1)
 *   - Exact n_ctx (1024) KV-cache reset + n_ctx/4 (256) frame re-prefill
 *   - Persistent multi-threaded worker pool across streams on Windows and POSIX
 *   - Binary-tree range coding over 1024-symbol BF16 probability distribution
 *   - MPEG-2 CRC32 (0x04C11DB7, init 0xFFFFFFFF) over little-endian int32_t
 */
#include "tsac_transformer.h"
#include "range_coder.h"
#include "tsac.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

/* ======================== Multi-Stream Worker Pool ======================== */

typedef enum {
    TF_JOB_NONE = 0,
    TF_JOB_TEMPORAL = 1,
    TF_JOB_CODEBOOK = 2,
    TF_JOB_QUIT = 3
} TfJobType;

typedef struct {
    const TSACTransformer *tf;
    TfStreamState         *states;       /* [B] */
    TfWorkerScratch       *scratches;    /* [n_workers] */
    float                 *h_t_all;      /* [B * d_model] */
    float                 *cb_sum_all;   /* [B * codebook_dim] */
    float                 *probs_all;    /* [B * vocab_size] */
    const int             *all_idx;      /* [n_frames * n_ch_streams * n_cb] */
    int                    n_streams;
    int                    n_ch_streams;
    int                    n_cb;
    int                    q_len;
    int                    rem_len;
    int                    B;

    /* Current dispatch parameters */
    TfJobType              job_type;
    int                    cur_t;
    int                    cur_cb;
    int                    n_workers;
    int                    generation;
    int                    done_count;

#ifdef _WIN32
    CRITICAL_SECTION       cs;
    CONDITION_VARIABLE     cv_start;
    CONDITION_VARIABLE     cv_done;
    HANDLE                *threads;
#else
    pthread_mutex_t        mtx;
    pthread_cond_t         cv_start;
    pthread_cond_t         cv_done;
    pthread_t             *threads;
#endif
} TfPool;

static void run_stream_range(TfPool *p, int tid, int b_start, int b_end) {
    const TSACTransformer *tf = p->tf;
    TfWorkerScratch *ws = &p->scratches[tid];
    int dm   = tf->d_model;
    int cdim = tf->codebook_dim;
    int voc  = tf->vocab_size;
    int n_cb = p->n_cb;
    int n_ch = p->n_ch_streams;
    int t    = p->cur_t;

    if (p->job_type == TF_JOB_TEMPORAL) {
        int prefill_len = tf->n_ctx / 4;
        for (int b = b_start; b < b_end; b++) {
            int s  = b / n_ch;
            int ch = b % n_ch;
            int start_s = s * p->q_len + (s < p->rem_len ? s : p->rem_len);
            int len_s   = p->q_len + (s < p->rem_len ? 1 : 0);
            if (t >= len_s) continue;

            TfStreamState *st = &p->states[b];
            float *h_t = p->h_t_all + (size_t)b * dm;

            if (st->t_pos >= tf->n_ctx) {
                /* Official 0x22c0: reset KV cache and re-prefill last n_ctx/4 frames */
                tsac_stream_state_reset(st);
                for (int k = 0; k < prefill_len; k++) {
                    int prev_t = t - prefill_len + k;
                    const int *prev_syms = NULL;
                    if (prev_t >= 0 && prev_t < len_s) {
                        prev_syms = p->all_idx + ((size_t)(start_s + prev_t) * n_ch + ch) * n_cb;
                    }
                    tsac_transformer_step_temporal_ex(tf, st, ws, k, prev_syms, n_cb,
                                                      prefill_len > 64, h_t);
                }
            } else {
                int prev_t = t - 1;
                const int *prev_syms = NULL;
                if (prev_t >= 0 && prev_t < len_s) {
                    prev_syms = p->all_idx + ((size_t)(start_s + prev_t) * n_ch + ch) * n_cb;
                }
                tsac_transformer_step_temporal_ex(tf, st, ws, st->t_pos, prev_syms, n_cb, 0, h_t);
            }
        }
    } else if (p->job_type == TF_JOB_CODEBOOK) {
        int cb = p->cur_cb;
        for (int b = b_start; b < b_end; b++) {
            int s = b / n_ch;
            int len_s = p->q_len + (s < p->rem_len ? 1 : 0);
            if (t >= len_s) continue;

            tsac_transformer_step_codebook_ex(
                tf, &p->states[b], ws, cb,
                p->h_t_all + (size_t)b * dm,
                p->cb_sum_all + (size_t)b * cdim,
                p->probs_all + (size_t)b * voc);
        }
    }
}

typedef struct {
    TfPool *pool;
    int     tid;
} TfWorkerArg;

#ifdef _WIN32
static DWORD WINAPI tf_worker_proc(LPVOID arg) {
    TfWorkerArg *wa = (TfWorkerArg *)arg;
    TfPool *p = wa->pool;
    int tid = wa->tid;
    free(wa);

    int last_gen = 0;
    for (;;) {
        EnterCriticalSection(&p->cs);
        while (p->generation == last_gen) {
            SleepConditionVariableCS(&p->cv_start, &p->cs, INFINITE);
        }
        last_gen = p->generation;
        TfJobType jt = p->job_type;
        LeaveCriticalSection(&p->cs);

        if (jt == TF_JOB_QUIT) break;

        int B = p->B;
        int nw = p->n_workers;
        int b0 = (tid * B) / nw;
        int b1 = ((tid + 1) * B) / nw;
        if (b0 < b1) run_stream_range(p, tid, b0, b1);

        EnterCriticalSection(&p->cs);
        p->done_count++;
        if (p->done_count == nw - 1) {
            WakeConditionVariable(&p->cv_done);
        }
        LeaveCriticalSection(&p->cs);
    }
    return 0;
}
#else
static void *tf_worker_proc(void *arg) {
    TfWorkerArg *wa = (TfWorkerArg *)arg;
    TfPool *p = wa->pool;
    int tid = wa->tid;
    free(wa);

    int last_gen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mtx);
        while (p->generation == last_gen) {
            pthread_cond_wait(&p->cv_start, &p->mtx);
        }
        last_gen = p->generation;
        TfJobType jt = p->job_type;
        pthread_mutex_unlock(&p->mtx);

        if (jt == TF_JOB_QUIT) break;

        int B = p->B;
        int nw = p->n_workers;
        int b0 = (tid * B) / nw;
        int b1 = ((tid + 1) * B) / nw;
        if (b0 < b1) run_stream_range(p, tid, b0, b1);

        pthread_mutex_lock(&p->mtx);
        p->done_count++;
        if (p->done_count == nw - 1) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mtx);
    }
    return NULL;
}
#endif

static void pool_dispatch(TfPool *p, TfJobType jt, int t, int cb) {
    p->job_type = jt;
    p->cur_t    = t;
    p->cur_cb   = cb;
    if (p->n_workers <= 1) {
        run_stream_range(p, 0, 0, p->B);
        return;
    }
#ifdef _WIN32
    EnterCriticalSection(&p->cs);
    p->done_count = 0;
    p->generation++;
    WakeAllConditionVariable(&p->cv_start);
    LeaveCriticalSection(&p->cs);

    /* Main thread executes worker 0 slice */
    int b0 = 0;
    int b1 = p->B / p->n_workers;
    if (b0 < b1) run_stream_range(p, 0, b0, b1);

    EnterCriticalSection(&p->cs);
    while (p->done_count < p->n_workers - 1) {
        SleepConditionVariableCS(&p->cv_done, &p->cs, INFINITE);
    }
    LeaveCriticalSection(&p->cs);
#else
    pthread_mutex_lock(&p->mtx);
    p->done_count = 0;
    p->generation++;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mtx);

    int b0 = 0;
    int b1 = p->B / p->n_workers;
    if (b0 < b1) run_stream_range(p, 0, b0, b1);

    pthread_mutex_lock(&p->mtx);
    while (p->done_count < p->n_workers - 1) {
        pthread_cond_wait(&p->cv_done, &p->mtx);
    }
    pthread_mutex_unlock(&p->mtx);
#endif
}

/* ======================== Normal-Mode Decode ======================== */

int tsac_normal_decode(const uint8_t *compressed, size_t comp_len,
                       TSACTransformer *tf,
                       int n_frames, int n_cb,
                       int n_streams, int n_ch_streams, int n_threads,
                       uint32_t expected_crc, int check_crc,
                       int **indices_out, int *out_frames) {
    if (!compressed || !tf || !tf->loaded || !indices_out || !out_frames)
        return TSAC_ERR_PARAM;
    *indices_out = NULL;
    *out_frames = 0;
    if (n_frames <= 0 || n_cb <= 0 || n_cb > tf->n_codebooks ||
        n_cb > tf->n_cb_embeds || n_cb > TF_MAX_CB)
        return TSAC_ERR_PARAM;
    if (n_streams < 1) n_streams = 1;
    if (n_ch_streams < 1) n_ch_streams = 1;
    if (n_streams > n_frames) n_streams = n_frames; /* trailing streams would be empty */
    if (n_ch_streams > 127 || n_streams > UINT16_MAX ||
        (size_t)n_frames > SIZE_MAX / sizeof(int) / n_cb / n_ch_streams)
        return TSAC_ERR_FORMAT;

    int B = n_streams * n_ch_streams;
    int nw = (n_threads > 1) ? n_threads : 1;
    if (nw > B) nw = B;
    if (nw > 32) nw = 32;
    const int allocated_workers = nw;

    fprintf(stderr, "[trf_dec] CPU frames=%d cb=%d streams=%d ch_streams=%d threads=%d\n",
            n_frames, n_cb, n_streams, n_ch_streams, nw);

    size_t total_idx = (size_t)n_frames * n_ch_streams * n_cb;
    int *all_idx = (int *)calloc(total_idx, sizeof(int));
    TfStreamState *states = (TfStreamState *)calloc((size_t)B, sizeof(TfStreamState));
    TfWorkerScratch *scratches = (TfWorkerScratch *)calloc((size_t)nw, sizeof(TfWorkerScratch));
    float *h_t_all    = (float *)malloc((size_t)B * tf->d_model * sizeof(float));
    float *cb_sum_all = (float *)malloc((size_t)B * tf->codebook_dim * sizeof(float));
    float *probs_all  = (float *)malloc((size_t)B * tf->vocab_size * sizeof(float));

    if (!all_idx || !states || !scratches || !h_t_all || !cb_sum_all || !probs_all) {
        free(all_idx); free(states); free(scratches);
        free(h_t_all); free(cb_sum_all); free(probs_all);
        return TSAC_ERR_MEMORY;
    }

    for (int b = 0; b < B; b++) {
        if (tsac_stream_state_alloc(tf, &states[b]) != TSAC_OK) {
            for (int j = 0; j < b; j++) tsac_stream_state_free(&states[j]);
            free(all_idx); free(states); free(scratches);
            free(h_t_all); free(cb_sum_all); free(probs_all);
            return TSAC_ERR_MEMORY;
        }
    }
    for (int w = 0; w < nw; w++) {
        if (tsac_worker_scratch_alloc(tf, &scratches[w]) != TSAC_OK) {
            for (int j = 0; j < w; j++) tsac_worker_scratch_free(&scratches[j]);
            for (int j = 0; j < B; j++) tsac_stream_state_free(&states[j]);
            free(all_idx); free(states); free(scratches);
            free(h_t_all); free(cb_sum_all); free(probs_all);
            return TSAC_ERR_MEMORY;
        }
    }

    RangeCoder rc;
    int ret = rc_decoder_init(&rc, compressed, comp_len);
    if (ret != TSAC_OK) {
        for (int w = 0; w < allocated_workers; w++) tsac_worker_scratch_free(&scratches[w]);
        for (int b = 0; b < B; b++) tsac_stream_state_free(&states[b]);
        free(all_idx); free(states); free(scratches);
        free(h_t_all); free(cb_sum_all); free(probs_all);
        return ret;
    }

    int q_len   = n_frames / n_streams;
    int rem_len = n_frames % n_streams;
    int max_len = q_len + (rem_len != 0 ? 1 : 0);

    TfPool pool;
    memset(&pool, 0, sizeof(pool));
    pool.tf           = tf;
    pool.states       = states;
    pool.scratches    = scratches;
    pool.h_t_all      = h_t_all;
    pool.cb_sum_all   = cb_sum_all;
    pool.probs_all    = probs_all;
    pool.all_idx      = all_idx;
    pool.n_streams    = n_streams;
    pool.n_ch_streams = n_ch_streams;
    pool.n_cb         = n_cb;
    pool.q_len        = q_len;
    pool.rem_len      = rem_len;
    pool.B            = B;
    pool.n_workers    = nw;

    if (nw > 1) {
#ifdef _WIN32
        InitializeCriticalSection(&pool.cs);
        InitializeConditionVariable(&pool.cv_start);
        InitializeConditionVariable(&pool.cv_done);
        pool.threads = (HANDLE *)calloc((size_t)(nw - 1), sizeof(HANDLE));
        int created = 0;
        if (pool.threads) {
            for (int w = 1; w < nw; w++) {
                TfWorkerArg *wa = (TfWorkerArg *)malloc(sizeof(TfWorkerArg));
                if (!wa) break;
                wa->pool = &pool;
                wa->tid  = w;
                HANDLE h = CreateThread(NULL, 0, tf_worker_proc, wa, 0, NULL);
                if (!h) { free(wa); break; }
                pool.threads[created++] = h;
            }
        }
        if (created < nw - 1) {
            EnterCriticalSection(&pool.cs);
            pool.job_type = TF_JOB_QUIT;
            pool.generation++;
            WakeAllConditionVariable(&pool.cv_start);
            LeaveCriticalSection(&pool.cs);
            if (created > 0) WaitForMultipleObjects((DWORD)created, pool.threads, TRUE, INFINITE);
            for (int w = 0; w < created; w++) CloseHandle(pool.threads[w]);
            free(pool.threads);
            pool.threads = NULL;
            DeleteCriticalSection(&pool.cs);
            pool.n_workers = 1;
            nw = 1;
        }
#else
        pthread_mutex_init(&pool.mtx, NULL);
        pthread_cond_init(&pool.cv_start, NULL);
        pthread_cond_init(&pool.cv_done, NULL);
        pool.threads = (pthread_t *)calloc((size_t)(nw - 1), sizeof(pthread_t));
        int created = 0;
        if (pool.threads) {
            for (int w = 1; w < nw; w++) {
                TfWorkerArg *wa = (TfWorkerArg *)malloc(sizeof(TfWorkerArg));
                if (!wa) break;
                wa->pool = &pool;
                wa->tid  = w;
                if (pthread_create(&pool.threads[created], NULL, tf_worker_proc, wa) != 0) {
                    free(wa);
                    break;
                }
                created++;
            }
        }
        if (created < nw - 1) {
            pthread_mutex_lock(&pool.mtx);
            pool.job_type = TF_JOB_QUIT;
            pool.generation++;
            pthread_cond_broadcast(&pool.cv_start);
            pthread_mutex_unlock(&pool.mtx);
            for (int w = 0; w < created; w++) pthread_join(pool.threads[w], NULL);
            free(pool.threads);
            pool.threads = NULL;
            pthread_cond_destroy(&pool.cv_start);
            pthread_cond_destroy(&pool.cv_done);
            pthread_mutex_destroy(&pool.mtx);
            pool.n_workers = 1;
            nw = 1;
        }
#endif
    }

    int last_pct = -1;
    int decode_err = TSAC_OK;

    for (int t = 0; t < max_len; t++) {
        pool_dispatch(&pool, TF_JOB_TEMPORAL, t, 0);

        memset(cb_sum_all, 0, (size_t)B * tf->codebook_dim * sizeof(float));

        for (int cb = 0; cb < n_cb; cb++) {
            pool_dispatch(&pool, TF_JOB_CODEBOOK, t, cb);

            for (int s = 0; s < n_streams; s++) {
                int len_s = q_len + (s < rem_len ? 1 : 0);
                if (t >= len_s) continue;
                int start_s = s * q_len + (s < rem_len ? s : rem_len);
                int fr = start_s + t;
                for (int ch = 0; ch < n_ch_streams; ch++) {
                    int b = s * n_ch_streams + ch;
                    int sym = rc_decode_sym_probs(&rc, probs_all + (size_t)b * tf->vocab_size, tf->vocab_size);
                    if (sym < 0 || sym >= tf->vocab_size) {
                        decode_err = TSAC_ERR_CODEC;
                        break;
                    }
                    all_idx[((size_t)fr * n_ch_streams + ch) * n_cb + cb] = sym;
                    tsac_transformer_accum_cb(tf, cb, sym, cb_sum_all + (size_t)b * tf->codebook_dim);
                }
                if (decode_err != TSAC_OK) break;
            }
            if (decode_err != TSAC_OK) break;
        }
        if (decode_err != TSAC_OK) break;

        if (max_len >= 100) {
            int pct = (int)(((long long)(t + 1) * 100) / max_len);
            if (pct != last_pct) {
                fprintf(stderr, " %3d%%\r", pct);
                fflush(stderr);
                last_pct = pct;
            }
        }
    }
    if (max_len >= 100) fprintf(stderr, "\n");

    if (nw > 1) {
#ifdef _WIN32
        EnterCriticalSection(&pool.cs);
        pool.job_type = TF_JOB_QUIT;
        pool.generation++;
        WakeAllConditionVariable(&pool.cv_start);
        LeaveCriticalSection(&pool.cs);
        WaitForMultipleObjects((DWORD)(nw - 1), pool.threads, TRUE, INFINITE);
        for (int w = 0; w < nw - 1; w++) CloseHandle(pool.threads[w]);
        free(pool.threads);
        DeleteCriticalSection(&pool.cs);
#else
        pthread_mutex_lock(&pool.mtx);
        pool.job_type = TF_JOB_QUIT;
        pool.generation++;
        pthread_cond_broadcast(&pool.cv_start);
        pthread_mutex_unlock(&pool.mtx);
        for (int w = 0; w < nw - 1; w++) pthread_join(pool.threads[w], NULL);
        free(pool.threads);
        pthread_cond_destroy(&pool.cv_start);
        pthread_cond_destroy(&pool.cv_done);
        pthread_mutex_destroy(&pool.mtx);
#endif
    }

    for (int w = 0; w < allocated_workers; w++) tsac_worker_scratch_free(&scratches[w]);
    for (int b = 0; b < B; b++) tsac_stream_state_free(&states[b]);
    free(states);
    free(scratches);
    free(h_t_all);
    free(cb_sum_all);
    free(probs_all);

    if (decode_err != TSAC_OK) {
        free(all_idx);
        return decode_err;
    }

    if (check_crc && tsac_check_indices_crc32(all_idx, total_idx, expected_crc) != TSAC_OK) {
        free(all_idx);
        return TSAC_ERR_CRC;
    }

    *indices_out = all_idx;
    *out_frames  = n_frames;
    return TSAC_OK;
}

/* ======================== Normal-Mode Encode ======================== */

int tsac_normal_encode(const int *indices, int n_frames, int n_cb,
                       TSACTransformer *tf,
                       uint8_t **payload_out, size_t *payload_len,
                       uint32_t *crc_out) {
    if (!indices || !tf || !tf->loaded || !payload_out || !payload_len || !crc_out)
        return TSAC_ERR_PARAM;
    if (n_frames <= 0 || n_cb <= 0 || n_cb > tf->n_codebooks ||
        n_cb > tf->n_cb_embeds || n_cb > TF_MAX_CB)
        return TSAC_ERR_PARAM;

    fprintf(stderr, "[trf_enc] CPU frames=%d cb=%d streams=1\n", n_frames, n_cb);
    TfStreamState st;
    TfWorkerScratch ws;
    if (tsac_stream_state_alloc(tf, &st) != TSAC_OK) return TSAC_ERR_MEMORY;
    if (tsac_worker_scratch_alloc(tf, &ws) != TSAC_OK) {
        tsac_stream_state_free(&st);
        return TSAC_ERR_MEMORY;
    }

    float *h_t = (float *)malloc((size_t)tf->d_model * sizeof(float));
    float *cb_sum = (float *)malloc((size_t)tf->codebook_dim * sizeof(float));
    float *probs = (float *)malloc((size_t)tf->vocab_size * sizeof(float));
    if (!h_t || !cb_sum || !probs) {
        free(h_t); free(cb_sum); free(probs);
        tsac_worker_scratch_free(&ws);
        tsac_stream_state_free(&st);
        return TSAC_ERR_MEMORY;
    }

    RangeEncoder re;
    int ret = rc_encoder_init(&re, (size_t)n_frames * n_cb + 256);
    if (ret != TSAC_OK) {
        free(h_t); free(cb_sum); free(probs);
        tsac_worker_scratch_free(&ws);
        tsac_stream_state_free(&st);
        return ret;
    }

    int prefill_len = tf->n_ctx / 4;

    for (int fr = 0; fr < n_frames; fr++) {
        if (st.t_pos >= tf->n_ctx) {
            tsac_stream_state_reset(&st);
            for (int k = 0; k < prefill_len; k++) {
                int prev_fr = fr - prefill_len + k;
                const int *prev_syms = (prev_fr >= 0) ? (indices + (size_t)prev_fr * n_cb) : NULL;
                tsac_transformer_step_temporal_ex(tf, &st, &ws, k, prev_syms, n_cb,
                                                  prefill_len > 64, h_t);
            }
        } else {
            const int *prev_syms = (fr > 0) ? (indices + (size_t)(fr - 1) * n_cb) : NULL;
            tsac_transformer_step_temporal_ex(tf, &st, &ws, st.t_pos, prev_syms, n_cb, 0, h_t);
        }

        memset(cb_sum, 0, (size_t)tf->codebook_dim * sizeof(float));
        for (int cb = 0; cb < n_cb; cb++) {
            tsac_transformer_step_codebook_ex(tf, &st, &ws, cb, h_t, cb_sum, probs);
            int sym = indices[(size_t)fr * n_cb + cb];
            ret = rc_encode_sym_probs(&re, probs, tf->vocab_size, sym);
            if (ret != TSAC_OK) {
                rc_encoder_free(&re);
                free(h_t); free(cb_sum); free(probs);
                tsac_worker_scratch_free(&ws);
                tsac_stream_state_free(&st);
                return ret;
            }
            tsac_transformer_accum_cb(tf, cb, sym, cb_sum);
        }
    }

    ret = rc_encoder_flush(&re);
    free(h_t);
    free(cb_sum);
    free(probs);
    tsac_worker_scratch_free(&ws);
    tsac_stream_state_free(&st);
    if (ret != TSAC_OK) {
        rc_encoder_free(&re);
        return ret;
    }

    *crc_out = tsac_indices_crc32(indices, (size_t)n_frames * n_cb);
    *payload_out = re.buf;
    *payload_len = re.buf_len;
    return TSAC_OK;
}
