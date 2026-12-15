/* tsac codec — tsac-ng neural audio codec component. */
#include "tsac.h"
#include "tsac_codec.h"
#include "dac_model.h"
#include "txc_format.h"
#include "model_loader.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "tsac_transformer.h"

extern int cpu_encoder_run(DACTensor *tensors, int n_tensors,
                           const float *pcm, int n_samples, int channels,
                           int n_codebooks, int block_len,
                           int **codebook_indices, int *n_frames);

struct TSACContext {
    TSACBackend      backend;
    int              n_threads;
    char            *model_path;
    char            *trf_model_path;
    int              fast_mode;
    DACModel        *model;
    TSACTransformer *trf;
    int              initialized;
    void            *backend_priv;
};

void tsac_set_fast_mode(TSACContext *ctx, int fast)
{
    if (ctx) ctx->fast_mode = fast ? 1 : 0;
}

int tsac_set_trf_model(TSACContext *ctx, const char *trf_model_path)
{
    if (!ctx) return TSAC_ERR_PARAM;
    free(ctx->trf_model_path);
    ctx->trf_model_path = trf_model_path ? strdup(trf_model_path) : NULL;
    return TSAC_OK;
}

static int ensure_transformer_loaded(TSACContext *ctx, int stereo)
{
    if (ctx->trf && ctx->trf->loaded) return TSAC_OK;
    if (!ctx->model || !ctx->model->tensors || ctx->model->n_tensors <= 0)
        return TSAC_ERR_MODEL;

    char trf_path[1024];
    if (ctx->trf_model_path && ctx->trf_model_path[0]) {
        snprintf(trf_path, sizeof(trf_path), "%s", ctx->trf_model_path);
    } else if (ctx->model_path && ctx->model_path[0]) {
        const char *slash1 = strrchr(ctx->model_path, '/');
        const char *slash2 = strrchr(ctx->model_path, '\\');
        const char *slash  = (slash2 > slash1) ? slash2 : slash1;
        size_t mplen = strlen(ctx->model_path);
        int is_file = (mplen > 4 && strcmp(ctx->model_path + mplen - 4, ".bin") == 0);
        const char *fname = stereo ? "tsac_stereo_q8.bin" : "tsac_mono_q8.bin";
        if (is_file && slash) {
            size_t dlen = (size_t)(slash - ctx->model_path);
            snprintf(trf_path, sizeof(trf_path), "%.*s/%s", (int)dlen, ctx->model_path, fname);
        } else if (is_file) {
            snprintf(trf_path, sizeof(trf_path), "%s", fname);
        } else {
            snprintf(trf_path, sizeof(trf_path), "%s/%s", ctx->model_path, fname);
        }
    } else {
        snprintf(trf_path, sizeof(trf_path), "TSAC/%s",
                 stereo ? "tsac_stereo_q8.bin" : "tsac_mono_q8.bin");
    }

    if (!ctx->trf) {
        ctx->trf = (TSACTransformer *)calloc(1, sizeof(TSACTransformer));
        if (!ctx->trf) return TSAC_ERR_MEMORY;
    }
    return tsac_transformer_load_file(ctx->trf, trf_path,
                                      ctx->model->tensors, ctx->model->n_tensors);
}

TSACContext *tsac_init(TSACBackend backend, int n_threads, const char *model_path)
{
    TSACContext *ctx = (TSACContext *)calloc(1, sizeof(TSACContext));
    if (!ctx) return NULL;

    ctx->backend    = backend;
    ctx->n_threads  = (n_threads < 1) ? 1 : n_threads;
    ctx->model_path = model_path ? strdup(model_path) : NULL;
    ctx->model      = NULL;
    ctx->initialized = 0;
    ctx->backend_priv = NULL;

    if (!ctx->model_path) {
        if (model_path) {
            tsac_free(ctx);
            return NULL;
        }
    }

    if (backend == TSAC_BACKEND_CUDA) {
        int ret = tsac_cuda_init(&ctx->backend_priv);
        if (ret != TSAC_OK) {
            fprintf(stderr, "Warning: CUDA init failed, falling back to CPU\n");
            ctx->backend = TSAC_BACKEND_CPU;
        }
    } else if (backend == TSAC_BACKEND_HIP) {
        int ret = tsac_hip_init(&ctx->backend_priv);
        if (ret != TSAC_OK) {
            fprintf(stderr, "Warning: HIP init failed, falling back to CPU\n");
            ctx->backend = TSAC_BACKEND_CPU;
        }
    } else if (backend == TSAC_BACKEND_VULKAN) {
        int ret = tsac_vk_init(&ctx->backend_priv);
        if (ret != TSAC_OK) {
            fprintf(stderr, "Warning: Vulkan init failed, falling back to CPU\n");
            ctx->backend = TSAC_BACKEND_CPU;
        }
    } else if (backend == TSAC_BACKEND_LLVM) {
        int ret = tsac_llvm_init(&ctx->backend_priv);
        if (ret != TSAC_OK) {
            fprintf(stderr, "Warning: LLVM JIT init failed, falling back to CPU\n");
            ctx->backend = TSAC_BACKEND_CPU;
        }
    }

    ctx->model = dac_model_create();
    if (!ctx->model) {
        tsac_free(ctx);
        return NULL;
    }

    if (model_path) {
        char dac_path[1024];
        size_t mplen = strlen(model_path);
        int is_file_path = (mplen > 4 && strcmp(model_path + mplen - 4, ".bin") == 0);
#include "tsac_last.inc"
        if (max_mem < 0.08) max_mem = 0.08;
        fprintf(stderr, "bitrate=%.2f kb/s, max_memory=%.2f GB\n", bitrate, max_mem);
        double avg_cb_bits = (n_samples > 0 && n_codebooks > 0)
            ? ((double)out_size * 8.0 / (((double)n_samples / 512.0) * (double)n_codebooks))
            : 0.0;
        fprintf(stderr, "CB.   AVG_BITS\n");
        for (int cb = 0; cb < n_codebooks && cb < 12; cb++)
            fprintf(stderr, " %d    %7.3f\n", cb + 1, avg_cb_bits);

        return TSAC_OK;
    }

    return ret;
}

/* Decompress a TXC file to WAV.
 * Reads TXC from in_txc, decodes with DAC model, writes float32 PCM WAV to out_wav. */
int tsac_decompress_file(TSACContext *ctx, const char *in_txc, const char *out_wav)
{
    if (!ctx || !in_txc || !out_wav)
        return TSAC_ERR_PARAM;

    FILE *f = fopen(in_txc, "rb");
    if (!f) return TSAC_ERR_FILE;

    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    if (file_size < 0) { fclose(f); return TSAC_ERR_FILE; }
    fseek(f, 0, SEEK_SET);

    uint8_t *txc_data = (uint8_t *)malloc((size_t)file_size);
    if (!txc_data) { fclose(f); return TSAC_ERR_MEMORY; }

    if ((long)fread(txc_data, 1, (size_t)file_size, f) != file_size) {
        free(txc_data);
        fclose(f);
        return TSAC_ERR_FILE;
    }
    fclose(f);

    /* Parse header to get sample rate before decompressing */
    TSCHeader hdr;
    int ret = txc_parse_header(txc_data, (size_t)file_size, &hdr, NULL, NULL, NULL, NULL);
    uint32_t sample_rate = 44100;
    if (ret == TSAC_OK) {
        sample_rate = hdr.sample_rate ? hdr.sample_rate : 44100;
    }

    /* Decompress the TXC data to PCM */
#include "tsac_io.inc"
                model_mb += (double)ctx->model->tensors[t].data_size;
        }
        double max_mem = (model_mb * 3.0) / (1024.0 * 1024.0 * 1024.0);
        if (max_mem < 0.08) max_mem = 0.08;
        fprintf(stderr, "bitrate=%.2f kb/s, max_memory=%.2f GB\n", bitrate, max_mem);
    }

    return TSAC_OK;
}

void tsac_free_buffer(void *ptr)
{
    free(ptr);
}

const char *tsac_version(void)
{
    return TSAC_NG_VERSION;
}
