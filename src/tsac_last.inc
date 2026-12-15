/* Model lifecycle. Explicit files are pinned; directories can switch models
 * between operations. The channel count here is per DAC, not output channels. */
static int model_file_path(const char *path)
{
    size_t n = path ? strlen(path) : 0;
    return n >= 4 && path[n - 4] == '.' &&
           (path[n - 3] == 'b' || path[n - 3] == 'B') &&
           (path[n - 2] == 'i' || path[n - 2] == 'I') &&
           (path[n - 1] == 'n' || path[n - 1] == 'N');
}

static char *model_filename(const char *base, int is_file, const char *name)
{
    const char *end = base + strlen(base);
    if (is_file) {
        while (end != base && end[-1] != '/' && end[-1] != '\\') --end;
    }
    size_t n = (size_t)(end - base);
    char *s = (char *)malloc(n + strlen(name) + 2);
    if (!s) return NULL;
    memcpy(s, base, n);
    if (n && s[n - 1] != '/' && s[n - 1] != '\\') s[n++] = '/';
    strcpy(s + n, name);
    return s;
}

static void reset_transformer(TSACContext *ctx)
{
    if (ctx->trf) {
        tsac_transformer_free(ctx->trf);
        free(ctx->trf);
        ctx->trf = NULL;
    }
}

int tsac_set_trf_model(TSACContext *ctx, const char *path)
{
    if (!ctx) return TSAC_ERR_PARAM;
    char *next = path && *path ? strdup(path) : NULL;
    if (path && *path && !next) return TSAC_ERR_MEMORY;
    reset_transformer(ctx);
    free(ctx->trf_model_path);
    ctx->trf_model_path = next;
    return TSAC_OK;
}

static int load_dac(TSACContext *ctx, char *path, int channels)
{
    if (!path) return TSAC_ERR_MEMORY;
    DACModel *model = dac_model_create();
    if (!model) { free(path); return TSAC_ERR_MEMORY; }
    int ret = model_loader_load(path, model);
    const DACTensor *input = dac_model_find(model, "encoder.block.0.weight_v");
    if (ret != TSAC_OK || !input || (channels && channels != input->dims[0])) {
        fprintf(stderr, "tsac-ng: cannot load matching DAC '%s' (code %d)\n",
                path, ret != TSAC_OK ? ret : TSAC_ERR_MODEL);
        free(path);
        dac_model_destroy(model);
        return ret != TSAC_OK ? ret : TSAC_ERR_MODEL;
    }
    if (ctx->model && ctx->backend == TSAC_BACKEND_VULKAN)
        tsac_vk_reset_models(ctx->backend_priv);
    reset_transformer(ctx);
    dac_model_destroy(ctx->model);
    free(ctx->dac_path);
    ctx->dac_path = path;
    ctx->model = model;
    ctx->model_channels = input->dims[0];
    return TSAC_OK;
}

static int ensure_dac_loaded(TSACContext *ctx, int channels)
{
    if (ctx->model && ctx->model_channels == channels) return TSAC_OK;
    if (model_file_path(ctx->model_path)) {
        fprintf(stderr, "tsac-ng: %d-channel audio requires a %d-channel DAC; "
                        "pass the correct -m file or a model directory\n", channels, channels);
        return TSAC_ERR_MODEL;
    }
    const char *name = channels == 2 ? "dac_stereo_q8.bin" : "dac_mono_q8.bin";
    if (ctx->model_path)
        return load_dac(ctx, model_filename(ctx->model_path, 0, name), channels);
    static const char *const dirs[] = {
        "TSAC", "models/tsac", "/usr/share/tsac", "/usr/lib/tsac",
        "/data/data/com.termux/files/usr/share/tsac", NULL
    };
    for (int i = 0; dirs[i]; ++i) {
        char *path = model_filename(dirs[i], 0, name);
        if (!path) return TSAC_ERR_MEMORY;
        FILE *f = fopen(path, "rb");
        if (f) {
            fclose(f);
            return load_dac(ctx, path, channels);
        }
        free(path);
    }
    fprintf(stderr, "tsac-ng: cannot find %s; specify -m file or directory\n", name);
    return TSAC_ERR_MODEL;
}

static int ensure_transformer_loaded(TSACContext *ctx, int stereo)
{
    if (ctx->trf && ctx->trf->loaded) return TSAC_OK;
    if (!ctx->model || !ctx->dac_path) return TSAC_ERR_MODEL;
    const char *name = stereo ? "tsac_stereo_q8.bin" : "tsac_mono_q8.bin";
    char *sibling = ctx->trf_model_path ? NULL : model_filename(ctx->dac_path, 1, name);
    const char *path = ctx->trf_model_path ? ctx->trf_model_path : sibling;
    if (!path) return TSAC_ERR_MEMORY;
    ctx->trf = (TSACTransformer *)calloc(1, sizeof(*ctx->trf));
    if (!ctx->trf) { free(sibling); return TSAC_ERR_MEMORY; }
    int ret = tsac_transformer_load_file(ctx->trf, path, ctx->model->tensors, ctx->model->n_tensors);
    if (ret == TSAC_OK && (ctx->trf->n_codebooks != (stereo ? 12 : 9) ||
                           ctx->trf->n_cb_embeds != ctx->trf->n_codebooks))
        ret = TSAC_ERR_MODEL;
    if (ret != TSAC_OK) {
        fprintf(stderr, "tsac-ng: cannot load matching Transformer '%s' (code %d)\n", path, ret);
        reset_transformer(ctx);
    }
    free(sibling);
    return ret;
}
