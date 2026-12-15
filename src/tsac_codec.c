/* tsac codec — tsac-ng neural audio codec component. */
#include "tsac.h"
#include "tsac_codec.h"
#include "dac_model.h"
#include "txc_format.h"
#include "model_loader.h"
#include "tsac_transformer.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

extern int cpu_encoder_run(DACTensor *tensors, int n_tensors,
                           const float *pcm, int n_samples, int channels,
                           int n_codebooks, int block_len,
                           int **codebook_indices, int *n_frames, int n_threads);

struct TSACContext {
    TSACBackend      backend;
    int              n_threads;
    char            *model_path;   /* explicit DAC or directory, NULL for search */
    char            *dac_path;     /* resolved path for the current channel mode */
    char            *trf_model_path;
    int              model_channels;
    int              fast_mode;
    int              vulkan_transformer;
    DACModel        *model;
    TSACTransformer *trf;
    int              initialized;
    void            *backend_priv;
};

#include "tsac_last.inc"

void tsac_set_fast_mode(TSACContext *ctx, int fast)
{
    if (ctx) ctx->fast_mode = fast ? 1 : 0;
}

static int has_vulkan_backend(const TSACContext *ctx)
{
    return ctx->backend == TSAC_BACKEND_VULKAN && ctx->backend_priv != NULL;
}

int tsac_set_vulkan_transformer(TSACContext *ctx, int enabled)
{
    if (!ctx || !ctx->initialized) return TSAC_ERR_PARAM;
    if (enabled && !has_vulkan_backend(ctx))
        return TSAC_ERR_VK_UNAVAILABLE;
    ctx->vulkan_transformer = enabled != 0;
    return TSAC_OK;
}

TSACContext *tsac_init(TSACBackend backend, int n_threads, const char *model_path)
{
    if (backend != TSAC_BACKEND_CPU && backend != TSAC_BACKEND_VULKAN) {
        fprintf(stderr, "tsac-ng: unsupported backend; choose CPU or Vulkan\n");
        return NULL;
    }
    TSACContext *ctx = (TSACContext *)calloc(1, sizeof(TSACContext));
    if (!ctx) return NULL;
    ctx->backend = backend;
    ctx->n_threads = n_threads < 1 ? 1 : n_threads;
    if (model_path && *model_path) {
        ctx->model_path = strdup(model_path);
        if (!ctx->model_path || (model_file_path(model_path) &&
            load_dac(ctx, strdup(model_path), 0) != TSAC_OK)) {
            tsac_free(ctx);
            return NULL;
        }
    }
    if (backend == TSAC_BACKEND_VULKAN) {
        if (tsac_vk_init(&ctx->backend_priv) != TSAC_OK) {
            fprintf(stderr, "Warning: Vulkan init failed, falling back to CPU\n");
            ctx->backend = TSAC_BACKEND_CPU;
        } else {
            ctx->vulkan_transformer = 1;
        }
    }
    ctx->initialized = 1;
    return ctx;
}

void tsac_free(TSACContext *ctx)
{
    if (!ctx) return;
    if (ctx->backend == TSAC_BACKEND_VULKAN && ctx->backend_priv)
        tsac_vk_shutdown(ctx->backend_priv);
    reset_transformer(ctx);
    dac_model_destroy(ctx->model);
    free(ctx->model_path);
    free(ctx->dac_path);
    free(ctx->trf_model_path);
    free(ctx);
}

#include "tsac_helpers.inc"
#include "tsac_wrap.inc"
#include "tsac_io.inc"

void tsac_free_buffer(void *ptr)
{
    free(ptr);
}

const char *tsac_version(void)
{
    return TSAC_NG_VERSION;
}
