/*
 * tsac_transformer.c — Standalone C11 + AVX2/FMA two-stage audiozip Transformer.
 *
 * TSAC Transformer evaluation:
 *   - BF8L (gs=256) linear layers with dynamic BF16 -> BF8L activation quantization
 *   - int8 x int8 -> int32 per-256-group dot product (AVX2 accelerated, zero overflow)
 *   - BF16 RNE rounding at every operator boundary
 *   - Interleaved RoPE in temporal layers, learned wpe in codebook decoder layers
 *   - Precomputed DAC codebook embeddings: codebook.weight @ out_proj(weight_norm)^T + bias
 */
#include "tsac_transformer.h"
#include "range_coder.h"
#include "tsac.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <limits.h>
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "TSAC Transformer probabilities require precise floating-point semantics"
#endif
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#define TF_HAS_AVX2 1
#else
#define TF_HAS_AVX2 0
#endif

/* ======================== BF16 Helpers ======================== */

static inline uint16_t f32_to_bf16_u16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return (uint16_t)(u >> 16);
}

static inline float bf16_u16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1U;
    u = (u + 0x7FFFU + lsb) & 0xFFFF0000U;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* ======================== JSON Helper ======================== */

static int parse_json_int(const char *json, const char *key, int def_val) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return def_val;
    p = strchr(p + strlen(pat), ':');
    if (!p) return def_val;
    char *end;
    errno = 0;
    long value = strtol(p + 1, &end, 10);
    if (errno || end == p + 1 || value <= 0 || value > INT_MAX) return -1;
    return (int)value;
}

/* ======================== Binary NC Loader ======================== */

typedef struct {
    char     name[128];
    uint32_t nc_type;
    uint32_t ndims;
    uint32_t dims[4];
    int8_t  *bf8_vals;
    float   *bf8_scales;
    float   *f32_data;
} RawTensor;

static void free_raw_tensors(RawTensor *arr, int n) {
    if (!arr) return;
    for (int i = 0; i < n; i++) {
        free(arr[i].bf8_vals);
        free(arr[i].bf8_scales);
        free(arr[i].f32_data);
    }
    free(arr);
}

static RawTensor *find_raw(RawTensor *arr, int n, const char *name) {
    for (int i = 0; i < n; i++) {
        if (strcmp(arr[i].name, name) == 0) return &arr[i];
    }
    return NULL;
}

static int bind_linear(TfLinear *lin, RawTensor *arr, int n,
                       const char *w_name, const char *b_name, int in, int out) {
    RawTensor *tw = find_raw(arr, n, w_name);
    if (!tw || !tw->bf8_vals || !tw->bf8_scales || tw->nc_type != 14 ||
        tw->ndims != 2 || tw->dims[0] != (uint32_t)in || tw->dims[1] != (uint32_t)out) {
        fprintf(stderr, "tsac-ng: missing or incompatible BF8L tensor '%s'\n", w_name);
        return TSAC_ERR_MODEL;
    }
    lin->in_dim   = (int)tw->dims[0];
    lin->out_dim  = (int)tw->dims[1];
    lin->n_groups = lin->in_dim / TF_BF8L_GS;
    lin->vals     = tw->bf8_vals;   tw->bf8_vals   = NULL;
    lin->scales   = tw->bf8_scales; tw->bf8_scales = NULL;
    lin->bias     = NULL;
    if (b_name) {
        RawTensor *tb = find_raw(arr, n, b_name);
        if (!tb || !tb->f32_data || tb->ndims != 1 || tb->dims[0] != (uint32_t)out) {
            fprintf(stderr, "tsac-ng: missing or incompatible bias tensor '%s'\n", b_name);
            return TSAC_ERR_MODEL;
        }
        lin->bias = tb->f32_data; tb->f32_data = NULL;
    }
    return TSAC_OK;
}

static int bind_ln(TfLayerNorm *ln, RawTensor *arr, int n,
                   const char *g_name, const char *b_name) {
    RawTensor *tg = find_raw(arr, n, g_name);
    RawTensor *tb = find_raw(arr, n, b_name);
    if (!tg || !tb || !tg->f32_data || !tb->f32_data ||
        tg->ndims != 1 || tb->ndims != 1 || tg->dims[0] != 512 || tb->dims[0] != 512) {
        fprintf(stderr, "tsac-ng: missing or incompatible LayerNorm '%s'/'%s'\n", g_name, b_name);
        return TSAC_ERR_MODEL;
    }
    ln->g = tg->f32_data; tg->f32_data = NULL;
    ln->b = tb->f32_data; tb->f32_data = NULL;
    return TSAC_OK;
}

static void free_linear(TfLinear *lin) {
    free(lin->vals);
    free(lin->scales);
    free(lin->bias);
    memset(lin, 0, sizeof(*lin));
}

static void free_ln(TfLayerNorm *ln) {
    free(ln->g);
    free(ln->b);
    memset(ln, 0, sizeof(*ln));
}

static void free_block(TfBlock *blk) {
    free_ln(&blk->ln1);
    free_linear(&blk->c_attn);
    free_linear(&blk->c_proj);
    free_ln(&blk->ln2);
    free_linear(&blk->c_fc);
    free_linear(&blk->mlp_proj);
}

/* Build cb_embeds[cb] [1024 x 1024] BF16 from DAC quantizer tensors */
static DACTensor *find_dac_tensor(DACTensor *t, int n, const char *name) {
    for (int i = 0; i < n; i++) {
        if (strcmp(t[i].name, name) == 0) return &t[i];
    }
    return NULL;
}

static int build_cb_embeds(TSACTransformer *tf, DACTensor *dac_t, int n_dac) {
    float *w_buf = (float *)malloc((size_t)1024 * 8 * sizeof(float));
    if (!w_buf) return TSAC_ERR_MEMORY;

    tf->n_cb_embeds = 0;
    for (int cb = 0; cb < tf->n_codebooks && cb < TF_MAX_CB; cb++) {
        char n_cb[96], n_wv[96], n_wg[96], n_b[96];
        snprintf(n_cb, sizeof(n_cb), "quantizer.quantizers.%d.codebook.weight", cb);
        snprintf(n_wv, sizeof(n_wv), "quantizer.quantizers.%d.out_proj.weight_v", cb);
        snprintf(n_wg, sizeof(n_wg), "quantizer.quantizers.%d.out_proj.weight_g", cb);
        snprintf(n_b,  sizeof(n_b),  "quantizer.quantizers.%d.out_proj.bias", cb);

        DACTensor *t_cb = find_dac_tensor(dac_t, n_dac, n_cb);
        DACTensor *t_wv = find_dac_tensor(dac_t, n_dac, n_wv);
        DACTensor *t_wg = find_dac_tensor(dac_t, n_dac, n_wg);
        DACTensor *t_b  = find_dac_tensor(dac_t, n_dac, n_b);
        /* Embeddings are read directly as F32, not generic quantized tensors. */
        if (!t_cb || !t_wv || !t_wg || !t_b ||
            t_cb->nc_type || t_wv->nc_type || t_wg->nc_type || t_b->nc_type ||
            !t_cb->data || !t_wv->data || !t_wg->data || !t_b->data ||
            t_cb->data_size != 1024 * 8 * 4 || t_wv->data_size != 1024 * 8 * 4 ||
            t_wg->data_size != 1024 * 4 || t_b->data_size != 1024 * 4 ||
            t_cb->ndims != 2 || t_cb->dims[0] != 8 || t_cb->dims[1] != 1024 ||
            t_wv->ndims != 3 || t_wv->dims[0] != 8 ||
            t_wv->dims[1] != 1 || t_wv->dims[2] != 1024)
            break;

        const float *codebook = (const float *)t_cb->data; /* [1024, 8] */
        const float *wv       = (const float *)t_wv->data; /* [1024, 8] */
        const float *wg       = (const float *)t_wg->data; /* [1024] */
        const float *bias     = (const float *)t_b->data;  /* [1024] */

        /* Exact weight_norm matching tsac.exe @ 0x436a..0x43d2:
         * nc_rms_norm(wv, 0) * (1 / sqrtf(8)) * wg */
        float inv_sqrt8 = 1.0f / sqrtf(8.0f);
        for (int j = 0; j < 1024; j++) {
            float sq8[8];
            for (int k = 0; k < 8; k++) {
                float v = wv[j * 8 + k];
                sq8[k] = v * v;
            }
            float mean_sq = rc_vec_sum_f32(sq8, 8) * (1.0f / 8.0f);
            float inv_rms = 1.0f / sqrtf(mean_sq);
            for (int k = 0; k < 8; k++) {
                float rn = wv[j * 8 + k] * inv_rms;
                w_buf[j * 8 + k] = (rn * inv_sqrt8) * wg[j];
            }
        }

        uint16_t *emb = (uint16_t *)malloc((size_t)1024 * 1024 * sizeof(uint16_t));
        if (!emb) { free(w_buf); return TSAC_ERR_MEMORY; }

        /* Exact sequential F32 dot product + bias -> BF16 RNE */
        for (int s = 0; s < 1024; s++) {
            const float *c = codebook + s * 8;
            uint16_t *dst = emb + s * 1024;
            for (int j = 0; j < 1024; j++) {
                const float *w = w_buf + j * 8;
                float acc = 0.0f;
                for (int k = 0; k < 8; k++)
                    acc = fmaf(c[k], w[k], acc);
                acc += bias[j];
                dst[j] = f32_to_bf16_u16(acc);
            }
        }
        tf->cb_embeds[cb] = emb;
        tf->n_cb_embeds = cb + 1;
    }

    free(w_buf);
    if (tf->n_cb_embeds != tf->n_codebooks) {
        fprintf(stderr, "tsac-ng: failed to build codebook embeddings from DAC model\n");
        return TSAC_ERR_MODEL;
    }
    return TSAC_OK;
}

int tsac_transformer_load_file(TSACTransformer *tf, const char *trf_path,
                               DACTensor *dac_tensors, int n_dac_tensors) {
    if (!tf || !trf_path || !dac_tensors || n_dac_tensors <= 0)
        return TSAC_ERR_PARAM;

    memset(tf, 0, sizeof(*tf));

    FILE *f = fopen(trf_path, "rb");
    if (!f) {
        fprintf(stderr, "tsac-ng: cannot open transformer model '%s'\n", trf_path);
        return TSAC_ERR_FILE;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return TSAC_ERR_FILE; }
    long fsize = ftell(f);
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return TSAC_ERR_FILE; }
    if (fsize < 16) { fclose(f); return TSAC_ERR_FORMAT; }

    uint8_t *buf = (uint8_t *)malloc((size_t)fsize);
    if (!buf) { fclose(f); return TSAC_ERR_MEMORY; }
    if ((long)fread(buf, 1, (size_t)fsize, f) != fsize) {
        free(buf); fclose(f); return TSAC_ERR_FILE;
    }
    fclose(f);

    uint32_t magic, hdr_len;
    memcpy(&magic, buf, 4);
    memcpy(&hdr_len, buf + 4, 4);
    if (magic != 0x23f4aefbU || !hdr_len || hdr_len >= (size_t)fsize - 8) {
        free(buf);
        return TSAC_ERR_FORMAT;
    }

    char *json = (char *)malloc((size_t)hdr_len + 1);
    if (!json) { free(buf); return TSAC_ERR_MEMORY; }
    memcpy(json, buf + 8, hdr_len);
    json[hdr_len] = '\0';

    tf->n_ctx        = parse_json_int(json, "n_ctx", 1024);
    tf->n_layer      = parse_json_int(json, "n_layer", 12);
    tf->d_model      = parse_json_int(json, "d_model", 512);
    tf->d_key        = parse_json_int(json, "d_key", 128);
    tf->n_head       = parse_json_int(json, "n_head", 4);
    tf->d_inner      = parse_json_int(json, "d_inner", 2048);
    tf->vocab_size   = parse_json_int(json, "vocab_size", 1024);
    tf->n_codebooks  = parse_json_int(json, "n_codebooks", 12);
    tf->codebook_dim = parse_json_int(json, "codebook_dim", 1024);
    tf->n_cb_layer   = parse_json_int(json, "n_codebook_layer", 3);
    free(json);

    /* Only the model geometry implemented by the kernels is supported. */
    if (tf->n_layer < 1 || tf->n_layer > TF_MAX_LAYERS ||
        tf->n_cb_layer < 1 || tf->n_cb_layer > TF_MAX_CB_LAYERS ||
        tf->n_ctx != 1024 || tf->d_model != 512 || tf->d_inner != 2048 ||
        (tf->d_key != 64 && tf->d_key != 128) || tf->n_head != 512 / tf->d_key ||
        tf->codebook_dim != TF_CB_DIM || tf->vocab_size != TF_VOCAB ||
        tf->n_codebooks < 1 || tf->n_codebooks > TF_MAX_CB) {
        free(buf);
        return TSAC_ERR_FORMAT;
    }

    /* Parse all tensors in NC binary stream */
    int cap = 256, n_raw = 0;
    RawTensor *raw = (RawTensor *)calloc((size_t)cap, sizeof(RawTensor));
    if (!raw) { free(buf); return TSAC_ERR_MEMORY; }

    int ret = TSAC_OK;
    size_t pos = 8 + (size_t)hdr_len;
    while (pos < (size_t)fsize) {
        if ((size_t)fsize - pos < 16) goto bad_tensor;
        uint32_t f0, f1, nd, nl;
        memcpy(&f0, buf + pos +  0, 4);
        memcpy(&f1, buf + pos +  4, 4);
        memcpy(&nd, buf + pos +  8, 4);
        memcpy(&nl, buf + pos + 12, 4);
        pos += 16;
        if (f0 != 0x23f4aefaU || !nd || nd > 2 || !nl || nl >= sizeof(raw->name) ||
            4 * nd + nl > (size_t)fsize - pos) goto bad_tensor;

        if (n_raw >= cap) {
            cap *= 2;
            RawTensor *nr = (RawTensor *)realloc(raw, (size_t)cap * sizeof(RawTensor));
            if (!nr) { free_raw_tensors(raw, n_raw); free(buf); return TSAC_ERR_MEMORY; }
            memset(nr + n_raw, 0, (size_t)(cap - n_raw) * sizeof(RawTensor));
            raw = nr;
        }
        RawTensor *rt = &raw[n_raw++];
        rt->nc_type = f1 & 0xFFFFU;
        rt->ndims   = nd;
        for (uint32_t i = 0; i < nd; i++) {
            memcpy(&rt->dims[i], buf + pos, 4);
            pos += 4;
            if (rt->dims[i] == 0 || rt->dims[i] > 2048) goto bad_tensor;
        }
        memcpy(rt->name, buf + pos, nl);
        rt->name[nl] = '\0';
        pos += nl;

        size_t d0 = nd >= 1 ? rt->dims[0] : 1;
        size_t d1 = nd >= 2 ? rt->dims[1] : 1;
        size_t nel = d0 * d1;
        size_t remaining = (size_t)fsize - pos;

        if (rt->nc_type == 0 || rt->nc_type == 1) {
            size_t nb = nel * (rt->nc_type == 0 ? 4 : 2);
            if (nb > remaining) goto bad_tensor;
            rt->f32_data = (float *)malloc(nel * sizeof(float));
            if (!rt->f32_data) goto no_memory;
            if (rt->nc_type == 0) {
                memcpy(rt->f32_data, buf + pos, nb);
            } else {
                for (size_t i = 0; i < nel; i++) {
                    uint16_t h;
                    memcpy(&h, buf + pos + i * 2, 2);
                    rt->f32_data[i] = bf16_u16_to_f32(h);
                }
            }
            pos += nb;
        } else if (rt->nc_type == 14) {
            /* Only BF8L (gs=256) is implemented by mm_bf8l. Tensor names
             * precede the payload, so BF16 scales may be unaligned. */
            if (nd != 2 || d0 % TF_BF8L_GS) goto bad_tensor;
            size_t groups = d0 / TF_BF8L_GS;
            size_t rows = (d1 + 7) & ~(size_t)7;
            size_t scale_bytes = groups * rows * 2;
            if (nel + scale_bytes > remaining) goto bad_tensor;
            rt->bf8_vals = (int8_t *)malloc(nel);
            rt->bf8_scales = (float *)malloc(d1 * groups * sizeof(float));
            if (!rt->bf8_vals || !rt->bf8_scales) goto no_memory;
            memcpy(rt->bf8_vals, buf + pos, nel);
            for (size_t r = 0; r < d1; r++) {
                for (size_t g = 0; g < groups; g++) {
                    uint16_t h;
                    memcpy(&h, buf + pos + nel + (g * rows + r) * 2, 2);
                    rt->bf8_scales[r * groups + g] = bf16_u16_to_f32(h);
                }
            }
            pos += nel + scale_bytes;
        } else {
            goto bad_tensor;
        }
    }
    free(buf);

    /* Bind temporal stage tensors */
    ret = bind_linear(&tf->cb_proj, raw, n_raw, "cb_proj", NULL, TF_CB_DIM, tf->d_model);
    if (ret != TSAC_OK) goto fail;

    RawTensor *t_rope = find_raw(raw, n_raw, "rotary_embed");
    if (!t_rope || !t_rope->f32_data || t_rope->ndims != 2 ||
        t_rope->dims[0] != (uint32_t)tf->d_key || t_rope->dims[1] != (uint32_t)tf->n_ctx) {
        ret = TSAC_ERR_MODEL; goto fail;
    }
    tf->rotary_embed = t_rope->f32_data; t_rope->f32_data = NULL;

    for (int l = 0; l < tf->n_layer; l++) {
        char n1[64], n2[64];
        snprintf(n1, sizeof(n1), "h%d/ln_1/g", l); snprintf(n2, sizeof(n2), "h%d/ln_1/b", l);
        if ((ret = bind_ln(&tf->layers[l].ln1, raw, n_raw, n1, n2)) != TSAC_OK) goto fail;
        snprintf(n1, sizeof(n1), "h%d/attn/c_attn/w", l); snprintf(n2, sizeof(n2), "h%d/attn/c_attn/b", l);
        if ((ret = bind_linear(&tf->layers[l].c_attn, raw, n_raw, n1, n2, tf->d_model, 3 * tf->d_model)) != TSAC_OK) goto fail;
        snprintf(n1, sizeof(n1), "h%d/attn/c_proj/w", l); snprintf(n2, sizeof(n2), "h%d/attn/c_proj/b", l);
        if ((ret = bind_linear(&tf->layers[l].c_proj, raw, n_raw, n1, n2, tf->d_model, tf->d_model)) != TSAC_OK) goto fail;
        snprintf(n1, sizeof(n1), "h%d/ln_2/g", l); snprintf(n2, sizeof(n2), "h%d/ln_2/b", l);
        if ((ret = bind_ln(&tf->layers[l].ln2, raw, n_raw, n1, n2)) != TSAC_OK) goto fail;
        snprintf(n1, sizeof(n1), "h%d/mlp/c_fc/w", l); snprintf(n2, sizeof(n2), "h%d/mlp/c_fc/b", l);
        if ((ret = bind_linear(&tf->layers[l].c_fc, raw, n_raw, n1, n2, tf->d_model, tf->d_inner)) != TSAC_OK) goto fail;
        snprintf(n1, sizeof(n1), "h%d/mlp/c_proj/w", l); snprintf(n2, sizeof(n2), "h%d/mlp/c_proj/b", l);
        if ((ret = bind_linear(&tf->layers[l].mlp_proj, raw, n_raw, n1, n2, tf->d_inner, tf->d_model)) != TSAC_OK) goto fail;
    }
    if ((ret = bind_ln(&tf->ln_f, raw, n_raw, "ln_f/g", "ln_f/b")) != TSAC_OK) goto fail;

    /* Bind codebook decoder stage tensors */
    if ((ret = bind_linear(&tf->cb_dec_proj, raw, n_raw, "codebook_decoder.cb_proj", NULL, TF_CB_DIM, tf->d_model)) != TSAC_OK)
        goto fail;

    RawTensor *t_wpe = find_raw(raw, n_raw, "codebook_decoder.wpe");
    if (!t_wpe || !t_wpe->f32_data || t_wpe->ndims != 2 ||
        t_wpe->dims[0] != (uint32_t)tf->d_model || t_wpe->dims[1] != (uint32_t)tf->n_codebooks) {
        ret = TSAC_ERR_MODEL; goto fail;
    }
    tf->cb_dec_wpe = t_wpe->f32_data; t_wpe->f32_data = NULL;
    for (int i = 0; i < tf->n_codebooks * tf->d_model; i++)
        tf->cb_dec_wpe[i] = bf16_rne(tf->cb_dec_wpe[i]);

    for (int l = 0; l < tf->n_cb_layer; l++) {
        char n1[80], n2[80];
        snprintf(n1, sizeof(n1), "codebook_decoder.h%d/ln_1/g", l);
        snprintf(n2, sizeof(n2), "codebook_decoder.h%d/ln_1/b", l);
        if ((ret = bind_ln(&tf->cb_layers[l].ln1, raw, n_raw, n1, n2)) != TSAC_OK) goto fail;
        snprintf(n1, sizeof(n1), "codebook_decoder.h%d/attn/c_attn/w", l);
        snprintf(n2, sizeof(n2), "codebook_decoder.h%d/attn/c_attn/b", l);
        if ((ret = bind_linear(&tf->cb_layers[l].c_attn, raw, n_raw, n1, n2, tf->d_model, 3 * tf->d_model)) != TSAC_OK) goto fail;
        snprintf(n1, sizeof(n1), "codebook_decoder.h%d/attn/c_proj/w", l);
        snprintf(n2, sizeof(n2), "codebook_decoder.h%d/attn/c_proj/b", l);
        if ((ret = bind_linear(&tf->cb_layers[l].c_proj, raw, n_raw, n1, n2, tf->d_model, tf->d_model)) != TSAC_OK) goto fail;
        snprintf(n1, sizeof(n1), "codebook_decoder.h%d/ln_2/g", l);
        snprintf(n2, sizeof(n2), "codebook_decoder.h%d/ln_2/b", l);
        if ((ret = bind_ln(&tf->cb_layers[l].ln2, raw, n_raw, n1, n2)) != TSAC_OK) goto fail;
        snprintf(n1, sizeof(n1), "codebook_decoder.h%d/mlp/c_fc/w", l);
        snprintf(n2, sizeof(n2), "codebook_decoder.h%d/mlp/c_fc/b", l);
        if ((ret = bind_linear(&tf->cb_layers[l].c_fc, raw, n_raw, n1, n2, tf->d_model, tf->d_inner)) != TSAC_OK) goto fail;
        snprintf(n1, sizeof(n1), "codebook_decoder.h%d/mlp/c_proj/w", l);
        snprintf(n2, sizeof(n2), "codebook_decoder.h%d/mlp/c_proj/b", l);
        if ((ret = bind_linear(&tf->cb_layers[l].mlp_proj, raw, n_raw, n1, n2, tf->d_inner, tf->d_model)) != TSAC_OK) goto fail;
    }
    if ((ret = bind_ln(&tf->cb_ln_f, raw, n_raw,
                       "codebook_decoder.ln_f/g", "codebook_decoder.ln_f/b")) != TSAC_OK) goto fail;
    if ((ret = bind_linear(&tf->proj_f, raw, n_raw, "proj_f/w", "proj_f/b", tf->d_model, TF_VOCAB)) != TSAC_OK) goto fail;

    free_raw_tensors(raw, n_raw);
    raw = NULL;

    /* Build DAC codebook embeddings */
    if ((ret = build_cb_embeds(tf, dac_tensors, n_dac_tensors)) != TSAC_OK) goto fail;

    /* Allocate KV caches and scratch */
    size_t tk_sz = (size_t)tf->n_layer * tf->n_ctx * tf->d_model;
    size_t ck_sz = (size_t)tf->n_cb_layer * tf->n_codebooks * tf->d_model;
    tf->kv_tk = (float *)calloc(tk_sz, sizeof(float));
    tf->kv_tv = (float *)calloc(tk_sz, sizeof(float));
    tf->kv_ck = (float *)calloc(ck_sz, sizeof(float));
    tf->kv_cv = (float *)calloc(ck_sz, sizeof(float));
    tf->scratch  = (float *)malloc(16384 * sizeof(float));
    tf->q_buf    = (int8_t *)malloc(4096);
    tf->q_scales = (float *)malloc(64 * sizeof(float));
    if (!tf->kv_tk || !tf->kv_tv || !tf->kv_ck || !tf->kv_cv ||
        !tf->scratch || !tf->q_buf || !tf->q_scales) {
        ret = TSAC_ERR_MEMORY;
        goto fail;
    }

    tf->loaded = 1;
    tf->t_pos  = 0;
    return TSAC_OK;

bad_tensor:
    free(buf);
    ret = TSAC_ERR_FORMAT;
    goto fail;
no_memory:
    free(buf);
    ret = TSAC_ERR_MEMORY;
fail:
    free_raw_tensors(raw, n_raw);
    tsac_transformer_free(tf);
    return ret;
}

void tsac_transformer_reset(TSACTransformer *tf) {
    if (!tf || !tf->loaded) return;
    tf->t_pos = 0;
}

void tsac_transformer_free(TSACTransformer *tf) {
    if (!tf) return;
    free_linear(&tf->cb_proj);
    free(tf->rotary_embed);
    for (int l = 0; l < TF_MAX_LAYERS; l++) free_block(&tf->layers[l]);
    free_ln(&tf->ln_f);

    free_linear(&tf->cb_dec_proj);
    free(tf->cb_dec_wpe);
    for (int l = 0; l < TF_MAX_CB_LAYERS; l++) free_block(&tf->cb_layers[l]);
    free_ln(&tf->cb_ln_f);
    free_linear(&tf->proj_f);

    for (int cb = 0; cb < TF_MAX_CB; cb++) free(tf->cb_embeds[cb]);
    free(tf->kv_tk);
    free(tf->kv_tv);
    free(tf->kv_ck);
    free(tf->kv_cv);
    free(tf->scratch);
    free(tf->q_buf);
    free(tf->q_scales);
    memset(tf, 0, sizeof(*tf));
}

/* ======================== Core Math Operators ======================== */

static void quant_bf8l_vec(const float *x, int n, int8_t *q_out, float *sc_out) {
    int ng = n / TF_BF8L_GS;
    for (int g = 0; g < ng; g++) {
        const float *seg = x + g * TF_BF8L_GS;
        float amax = 0.0f;
        for (int i = 0; i < TF_BF8L_GS; i++) {
            float a = fabsf(seg[i]);
            if (a > amax) amax = a;
        }
        float sc = bf16_rne(amax / 127.0f);
        sc_out[g] = sc;
        int8_t *qd = q_out + g * TF_BF8L_GS;
        if (sc == 0.0f) {
            memset(qd, 0, TF_BF8L_GS);
        } else {
            float inv = 1.0f / sc;
            for (int i = 0; i < TF_BF8L_GS; i++) {
                long v = lrintf(seg[i] * inv);
                if (v >  127) v =  127;
                if (v < -128) v = -128;
                qd[i] = (int8_t)v;
            }
        }
    }
}

static inline int32_t dot_i8_256(const int8_t *a, const int8_t *b) {
#if TF_HAS_AVX2
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (int i = 0; i < 256; i += 32) {
        __m128i a0 = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i b0 = _mm_loadu_si128((const __m128i *)(b + i));
        __m256i a0_16 = _mm256_cvtepi8_epi16(a0);
        __m256i b0_16 = _mm256_cvtepi8_epi16(b0);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0_16, b0_16));

        __m128i a1 = _mm_loadu_si128((const __m128i *)(a + i + 16));
        __m128i b1 = _mm_loadu_si128((const __m128i *)(b + i + 16));
        __m256i a1_16 = _mm256_cvtepi8_epi16(a1);
        __m256i b1_16 = _mm256_cvtepi8_epi16(b1);
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1_16, b1_16));
    }
    __m256i sum = _mm256_add_epi32(acc0, acc1);
    __m128i lo = _mm256_castsi256_si128(sum);
    __m128i hi = _mm256_extracti128_si256(sum, 1);
    __m128i s4 = _mm_add_epi32(lo, hi);
    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s1);
#else
    int32_t s = 0;
    for (int i = 0; i < 256; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
#endif
}

static void mm_bf8l(const TfLinear *lin, const float *x, float *y,
                    int8_t *q_buf, float *q_scales) {
    int in_d  = lin->in_dim;
    int out_d = lin->out_dim;
    int ng    = lin->n_groups;

    quant_bf8l_vec(x, in_d, q_buf, q_scales);

    const int8_t *w_vals   = lin->vals;
    const float  *w_scales = lin->scales;
    const float  *bias     = lin->bias;

    for (int o = 0; o < out_d; o++) {
        const int8_t *wr = w_vals + (size_t)o * in_d;
        const float  *ws = w_scales + (size_t)o * ng;
        float acc = 0.0f;
        for (int g = 0; g < ng; g++) {
            int32_t d = dot_i8_256(wr + g * TF_BF8L_GS, q_buf + g * TF_BF8L_GS);
            acc = fmaf((float)d, ws[g] * q_scales[g], acc);
        }
        if (bias) acc += bias[o];
        y[o] = bf16_rne(acc);
    }
}

static void layer_norm_bf16(const float *x, const TfLayerNorm *ln, int d, float *out) {
    float inv_d = 1.0f / (float)d;
    float mean = inv_d * rc_vec_sum_f32(x, (size_t)d);
    float neg_mean = -mean;
    float sq[1024];
    for (int i = 0; i < d; i++) {
        sq[i] = x[i] * x[i];
    }
    float var = fmaf(mean, neg_mean, rc_vec_sum_f32(sq, (size_t)d) * inv_d);
    float inv_std = 1.0f / sqrtf(var + 1e-5f);
    float b_shift = neg_mean * inv_std;
    for (int i = 0; i < d; i++) {
        float norm = fmaf(inv_std, x[i], b_shift);
        out[i] = bf16_rne(fmaf(norm, ln->g[i], ln->b[i]));
    }
}

/* Exact AVX2/FMA expf polynomial matching libnc.dll vec_sum_exp_f32 @ 0x3a6af */
static inline float nc_expf(float x) {
    if (x >  87.0f) x =  87.0f;
    if (x < -88.0f) x = -88.0f;
    const float c_log2e = 1.44269504088896341f; /* 0x3fb8aa3b */
    const float c_ln2hi = 0.693359375f;         /* 0x3f318000 */
    const float c_ln2lo = -0.000212194440f;     /* 0xb95e8083 */
    int32_t n = (int32_t)lrintf(x * c_log2e);
    float fn = (float)n;
    float r = fmaf(-fn, c_ln2hi, x);
    r = fmaf(-fn, c_ln2lo, r);
    float p = 0.000198412698f;                  /* 0x39500d01 */
    p = fmaf(p, r, 0.00138888892f);             /* 0x3ab60b61 */
    p = fmaf(p, r, 0.00833333377f);             /* 0x3c088889 */
    p = fmaf(p, r, 0.0416666679f);              /* 0x3d2aaaab */
    p = fmaf(p, r, 0.166666672f);               /* 0x3e2aaaab */
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r * r, r) + 1.0f;
    uint32_t u;
    memcpy(&u, &p, 4);
    u += (uint32_t)((uint32_t)n << 23);
    float out;
    memcpy(&out, &u, 4);
    return out;
}

/* Exact GELU matching libnc.dll @ 0x32200 (2/(1+exp(-2u)) - 1 using nc_expf) */
static void gelu_bf16(float *x, int n) {
    const float c0 = 0.0356774069f; /* 0x3d122279 = sqrt(2/pi) * 0.044715 */
    const float c1 = 0.797884583f;  /* 0x3f4c422a = sqrt(2/pi) */
    for (int i = 0; i < n; i++) {
        float z = x[i];
        float t = fmaf(z * c0, z, c1);
        float u = (t * z) * (-2.0f);
        float e = nc_expf(u);
        float th = (2.0f / (1.0f + e)) + (-1.0f);
        x[i] = bf16_rne((th + 1.0f) * (z * 0.5f));
    }
}

static void apply_rope_bf16(float *v, const float *rope, int n_head, int d_head) {
    for (int h = 0; h < n_head; h++) {
        float *vh = v + h * d_head;
        for (int i = 0; i < d_head; i += 2) {
            float c = rope[i];
            float s = rope[i + 1];
            float v0 = vh[i];
            float v1 = vh[i + 1];
            vh[i]     = bf16_rne(fmaf(v0, c, -(v1 * s)));
            vh[i + 1] = bf16_rne(fmaf(v1, c, v0 * s));
        }
    }
}

/* Exact 64-tile FlashAttention matching libnc.dll cpu_fused_attention (BF16, RVA 0x3cd7e) */
static void causal_attention_bf16(const float *q, const float *K, const float *V,
                                  int seq_len, int n_head, int d_head,
                                  float *out, float *sc_buf) {
    int d_model = n_head * d_head;
    float inv_sqrt = 1.0f / sqrtf((float)d_head);

    for (int h = 0; h < n_head; h++) {
        const float *qh = q + h * d_head;
        float *oh = out + h * d_head;
        memset(oh, 0, (size_t)d_head * sizeof(float));

        float m_cur = -1e38f;
        float l_cur = 0.0f;

        for (int t0 = 0; t0 < seq_len; t0 += 64) {
            int tile_len = seq_len - t0;
            if (tile_len > 64) tile_len = 64;

            float m_blk = -1e38f;
            for (int j = 0; j < tile_len; j++) {
                const float *kh = K + (size_t)(t0 + j) * d_model + h * d_head;
                float dot = 0.0f;
                for (int d = 0; d < d_head; d++) {
                    dot = fmaf(qh[d], kh[d], dot);
                }
                float s = dot * inv_sqrt;
                sc_buf[j] = s;
                if (s > m_blk) m_blk = s;
            }

            for (int j = 0; j < tile_len; j++) {
                sc_buf[j] = nc_expf(sc_buf[j] - m_blk);
            }
            float l_blk = rc_vec_sum_f32(sc_buf, (size_t)tile_len);

            float delta = -fabsf(m_blk - m_cur);
            float alpha = nc_expf(delta);
            float scale_old, scale_new;
            if (m_cur > m_blk) {
                scale_old = 1.0f;
                scale_new = alpha;
            } else {
                scale_old = alpha;
                scale_new = 1.0f;
                m_cur = m_blk;
            }
            l_cur = fmaf(l_blk, scale_new, l_cur * scale_old);

            if (seq_len <= 64) {
                for (int d = 0; d < d_head; d++) {
                    float acc = 0.0f;
                    for (int j = 0; j < tile_len; j++) {
                        const float *vh = V + (size_t)(t0 + j) * d_model + h * d_head;
                        acc = fmaf(sc_buf[j], vh[d], acc);
                    }
                    oh[d] = acc;
                }
            } else {
                for (int d = 0; d < d_head; d++) {
                    float acc = 0.0f;
                    for (int j = 0; j < tile_len; j++) {
                        const float *vh = V + (size_t)(t0 + j) * d_model + h * d_head;
                        acc = fmaf(sc_buf[j], vh[d], acc);
                    }
                    acc = bf16_rne(acc);
                    oh[d] = fmaf(acc, scale_new, oh[d] * scale_old);
                }
            }
        }

        float inv_l = 1.0f / l_cur;
        for (int d = 0; d < d_head; d++) {
            oh[d] = bf16_rne(oh[d] * inv_l);
        }
    }
}

static void softmax_bf16(const float *logits, int n, float *probs) {
    float max_v = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > max_v) max_v = logits[i];
    for (int i = 0; i < n; i++) probs[i] = nc_expf(logits[i] - max_v);
    float sum = rc_vec_sum_f32(probs, (size_t)n);
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < n; i++) probs[i] = bf16_rne(probs[i] * inv_sum);
}

/* ======================== Stream State & Scratch ======================== */

int tsac_stream_state_alloc(const TSACTransformer *tf, TfStreamState *st) {
    if (!tf || !tf->loaded || !st) return TSAC_ERR_PARAM;
    memset(st, 0, sizeof(*st));
    size_t tk_sz = (size_t)tf->n_layer * tf->n_ctx * tf->d_model;
    size_t ck_sz = (size_t)tf->n_cb_layer * tf->n_codebooks * tf->d_model;
    st->kv_tk = (uint16_t *)calloc(tk_sz, sizeof(uint16_t));
    st->kv_tv = (uint16_t *)calloc(tk_sz, sizeof(uint16_t));
    st->kv_ck = (uint16_t *)calloc(ck_sz, sizeof(uint16_t));
    st->kv_cv = (uint16_t *)calloc(ck_sz, sizeof(uint16_t));
    if (!st->kv_tk || !st->kv_tv || !st->kv_ck || !st->kv_cv) {
        tsac_stream_state_free(st);
        return TSAC_ERR_MEMORY;
    }
    st->t_pos = 0;
    return TSAC_OK;
}

void tsac_stream_state_reset(TfStreamState *st) {
    if (st) st->t_pos = 0;
}

void tsac_stream_state_free(TfStreamState *st) {
    if (!st) return;
    free(st->kv_tk);
    free(st->kv_tv);
    free(st->kv_ck);
    free(st->kv_cv);
    memset(st, 0, sizeof(*st));
}

int tsac_worker_scratch_alloc(const TSACTransformer *tf, TfWorkerScratch *ws) {
    if (!tf || !tf->loaded || !ws) return TSAC_ERR_PARAM;
    memset(ws, 0, sizeof(*ws));
    size_t scratch_floats = (size_t)tf->codebook_dim + tf->d_model * 7 + tf->d_inner + tf->n_ctx + tf->vocab_size + 64;
    int max_in = tf->d_inner > tf->codebook_dim ? tf->d_inner : tf->codebook_dim;
    if (tf->d_model > max_in) max_in = tf->d_model;
    ws->scratch  = (float *)calloc(scratch_floats, sizeof(float));
    ws->q_buf    = (int8_t *)malloc((size_t)max_in);
    ws->q_scales = (float *)malloc((size_t)(max_in / TF_BF8L_GS + 4) * sizeof(float));
    if (!ws->scratch || !ws->q_buf || !ws->q_scales) {
        tsac_worker_scratch_free(ws);
        return TSAC_ERR_MEMORY;
    }
    return TSAC_OK;
}

void tsac_worker_scratch_free(TfWorkerScratch *ws) {
    if (!ws) return;
    free(ws->scratch);
    free(ws->q_buf);
    free(ws->q_scales);
    memset(ws, 0, sizeof(*ws));
}

/* Exact 64-tile FlashAttention over BF16 (uint16_t) KV cache matching libnc.dll (RVA 0x3cd7e) */
static void causal_attention_bf16_u16(const float *q, const uint16_t *K, const uint16_t *V,
                                      int seq_len, int n_head, int d_head,
                                      int force_bf16_tile,
                                      float *out, float *sc_buf) {
    int d_model = n_head * d_head;
    float inv_sqrt = 1.0f / sqrtf((float)d_head);

    for (int h = 0; h < n_head; h++) {
        const float *qh = q + h * d_head;
        float *oh = out + h * d_head;
        memset(oh, 0, (size_t)d_head * sizeof(float));

        float m_cur = -1e38f;
        float l_cur = 0.0f;

        for (int t0 = 0; t0 < seq_len; t0 += 64) {
            int tile_len = seq_len - t0;
            if (tile_len > 64) tile_len = 64;

            float m_blk = -1e38f;
            for (int j = 0; j < tile_len; j++) {
                const uint16_t *kh = K + (size_t)(t0 + j) * d_model + h * d_head;
                float dot = 0.0f;
                for (int d = 0; d < d_head; d++) {
                    dot = fmaf(qh[d], bf16_u16_to_f32(kh[d]), dot);
                }
                float s = dot * inv_sqrt;
                sc_buf[j] = s;
                if (s > m_blk) m_blk = s;
            }

            for (int j = 0; j < tile_len; j++) {
                sc_buf[j] = nc_expf(sc_buf[j] - m_blk);
            }
            float l_blk = rc_vec_sum_f32(sc_buf, (size_t)tile_len);

            float delta = -fabsf(m_blk - m_cur);
            float alpha = nc_expf(delta);
            float scale_old, scale_new;
            if (m_cur > m_blk) {
                scale_old = 1.0f;
                scale_new = alpha;
            } else {
                scale_old = alpha;
                scale_new = 1.0f;
                m_cur = m_blk;
            }
            l_cur = fmaf(l_blk, scale_new, l_cur * scale_old);

            if (!force_bf16_tile && seq_len <= 64) {
#if TF_HAS_AVX2
                int d = 0;
                for (; d + 8 <= d_head; d += 8) {
                    __m256 acc = _mm256_setzero_ps();
                    const uint16_t *vp = V + (size_t)t0 * d_model + h * d_head + d;
                    for (int j = 0; j < tile_len; j++, vp += d_model) {
                        __m128i v16 = _mm_loadu_si128((const __m128i *)vp);
                        __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16));
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(sc_buf[j]), vf, acc);
                    }
                    _mm256_storeu_ps(oh + d, acc);
                }
                for (; d < d_head; d++) {
                    float acc = 0.0f;
                    for (int j = 0; j < tile_len; j++) {
                        const uint16_t *vh = V + (size_t)(t0 + j) * d_model + h * d_head;
                        acc = fmaf(sc_buf[j], bf16_u16_to_f32(vh[d]), acc);
                    }
                    oh[d] = acc;
                }
#else
                for (int d = 0; d < d_head; d++) {
                    float acc = 0.0f;
                    for (int j = 0; j < tile_len; j++) {
                        const uint16_t *vh = V + (size_t)(t0 + j) * d_model + h * d_head;
                        acc = fmaf(sc_buf[j], bf16_u16_to_f32(vh[d]), acc);
                    }
                    oh[d] = acc;
                }
#endif
            } else {
#if TF_HAS_AVX2
                int d = 0;
                for (; d + 8 <= d_head; d += 8) {
                    __m256 acc = _mm256_setzero_ps();
                    const uint16_t *vp = V + (size_t)t0 * d_model + h * d_head + d;
                    for (int j = 0; j < tile_len; j++, vp += d_model) {
                        __m128i v16 = _mm_loadu_si128((const __m128i *)vp);
                        __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16));
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(sc_buf[j]), vf, acc);
                    }
                    float tmp[8];
                    _mm256_storeu_ps(tmp, acc);
                    for (int i = 0; i < 8; i++) {
                        oh[d + i] = fmaf(bf16_rne(tmp[i]), scale_new, oh[d + i] * scale_old);
                    }
                }
                for (; d < d_head; d++) {
                    float acc = 0.0f;
                    for (int j = 0; j < tile_len; j++) {
                        const uint16_t *vh = V + (size_t)(t0 + j) * d_model + h * d_head;
                        acc = fmaf(sc_buf[j], bf16_u16_to_f32(vh[d]), acc);
                    }
                    acc = bf16_rne(acc);
                    oh[d] = fmaf(acc, scale_new, oh[d] * scale_old);
                }
#else
                for (int d = 0; d < d_head; d++) {
                    float acc = 0.0f;
                    for (int j = 0; j < tile_len; j++) {
                        const uint16_t *vh = V + (size_t)(t0 + j) * d_model + h * d_head;
                        acc = fmaf(sc_buf[j], bf16_u16_to_f32(vh[d]), acc);
                    }
                    acc = bf16_rne(acc);
                    oh[d] = fmaf(acc, scale_new, oh[d] * scale_old);
                }
#endif
            }
        }

        float inv_l = 1.0f / l_cur;
        for (int d = 0; d < d_head; d++) {
            oh[d] = bf16_rne(oh[d] * inv_l);
        }
    }
}

static void run_block_u16(const TfBlock *blk, float *x,
                          uint16_t *K_cache, uint16_t *V_cache,
                          int pos, const float *rope,
                          int d_model, int n_head, int d_head, int d_inner,
                          int force_bf16_tile,
                          float *scratch, int8_t *q_buf, float *q_scales) {
    float *h    = scratch;                 /* [d_model] */
    float *qkv  = h + d_model;             /* [3 * d_model] */
    float *ao   = qkv + 3 * d_model;       /* [d_model] */
    float *ff   = ao + d_model;            /* [d_inner] */
    float *sc   = ff + d_inner;            /* [n_ctx] */

    layer_norm_bf16(x, &blk->ln1, d_model, h);
    mm_bf8l(&blk->c_attn, h, qkv, q_buf, q_scales);

    float *q = qkv;
    float *k = qkv + d_model;
    float *v = qkv + 2 * d_model;
    if (rope) {
        apply_rope_bf16(q, rope, n_head, d_head);
        apply_rope_bf16(k, rope, n_head, d_head);
    }

    uint16_t *k_dst = K_cache + (size_t)pos * d_model;
    uint16_t *v_dst = V_cache + (size_t)pos * d_model;
    for (int i = 0; i < d_model; i++) {
        k_dst[i] = f32_to_bf16_u16(k[i]);
        v_dst[i] = f32_to_bf16_u16(v[i]);
    }

    causal_attention_bf16_u16(q, K_cache, V_cache, pos + 1, n_head, d_head, force_bf16_tile, ao, sc);

    mm_bf8l(&blk->c_proj, ao, h, q_buf, q_scales);
    for (int i = 0; i < d_model; i++) x[i] = bf16_rne(x[i] + h[i]);

    layer_norm_bf16(x, &blk->ln2, d_model, h);
    mm_bf8l(&blk->c_fc, h, ff, q_buf, q_scales);
    gelu_bf16(ff, d_inner);
    mm_bf8l(&blk->mlp_proj, ff, h, q_buf, q_scales);
    for (int i = 0; i < d_model; i++) x[i] = bf16_rne(x[i] + h[i]);
}

/* ======================== Forward Pass ======================== */

void tsac_transformer_accum_cb(const TSACTransformer *tf, int cb, int sym,
                               float *cb_sum_bf16) {
    const uint16_t *emb = tf->cb_embeds[cb] + (size_t)sym * tf->codebook_dim;
    int dim = tf->codebook_dim;
    for (int i = 0; i < dim; i++) {
        cb_sum_bf16[i] = bf16_rne(cb_sum_bf16[i] + bf16_u16_to_f32(emb[i]));
    }
}

void tsac_transformer_step_temporal_ex(const TSACTransformer *tf,
                                       TfStreamState *st, TfWorkerScratch *ws,
                                       int pos, const int *prev_syms, int n_cb,
                                       int force_bf16_tile,
                                       float *h_t_out) {
    int dm  = tf->d_model;
    int dim = tf->codebook_dim;

    float *x_sum = ws->scratch;             /* [1024] */
    float *x     = x_sum + dim;             /* [512] */
    float *blk_s = x + dm;                  /* block scratch */

    memset(x_sum, 0, (size_t)dim * sizeof(float));
    for (int cb = 0; cb < n_cb; cb++) {
        int s = prev_syms ? prev_syms[cb] : 0;
        tsac_transformer_accum_cb(tf, cb, s, x_sum);
    }

    mm_bf8l(&tf->cb_proj, x_sum, x, ws->q_buf, ws->q_scales);

    const float *rope = tf->rotary_embed + (size_t)pos * tf->d_key;
    size_t layer_stride = (size_t)tf->n_ctx * dm;

    for (int l = 0; l < tf->n_layer; l++) {
        run_block_u16(&tf->layers[l], x,
                      st->kv_tk + l * layer_stride,
                      st->kv_tv + l * layer_stride,
                      pos, rope, dm, tf->n_head, tf->d_key, tf->d_inner,
                      force_bf16_tile,
                      blk_s, ws->q_buf, ws->q_scales);
    }

    layer_norm_bf16(x, &tf->ln_f, dm, h_t_out);
    st->t_pos = pos + 1;
}

void tsac_transformer_step_codebook_ex(const TSACTransformer *tf,
                                       TfStreamState *st, TfWorkerScratch *ws,
                                       int cb, const float *h_t,
                                       const float *cb_sum_bf16,
                                       float *probs_out) {
    int dm = tf->d_model;
    float *xc     = ws->scratch;            /* [512] */
    float *hc     = xc + dm;                /* [512] */
    float *logits = hc + dm;                /* [1024] */
    float *blk_s  = logits + tf->vocab_size;

    if (cb == 0) {
        memcpy(xc, h_t, (size_t)dm * sizeof(float));
    } else {
        mm_bf8l(&tf->cb_dec_proj, cb_sum_bf16, xc, ws->q_buf, ws->q_scales);
    }

    const float *wpe = tf->cb_dec_wpe + (size_t)cb * dm;
    for (int i = 0; i < dm; i++) xc[i] = bf16_rne(xc[i] + wpe[i]);

    size_t layer_stride = (size_t)tf->n_codebooks * dm;
    for (int l = 0; l < tf->n_cb_layer; l++) {
        run_block_u16(&tf->cb_layers[l], xc,
                      st->kv_ck + l * layer_stride,
                      st->kv_cv + l * layer_stride,
                      cb, NULL, dm, tf->n_head, tf->d_key, tf->d_inner,
                      0,
                      blk_s, ws->q_buf, ws->q_scales);
    }

    layer_norm_bf16(xc, &tf->cb_ln_f, dm, hc);
    mm_bf8l(&tf->proj_f, hc, logits, ws->q_buf, ws->q_scales);
    softmax_bf16(logits, tf->vocab_size, probs_out);
}

static void run_block(const TfBlock *blk, float *x,
                      float *K_cache, float *V_cache,
                      int pos, const float *rope,
                      int d_model, int n_head, int d_head, int d_inner,
                      float *scratch, int8_t *q_buf, float *q_scales) {
    float *h    = scratch;                 /* [d_model] */
    float *qkv  = h + d_model;             /* [3 * d_model] */
    float *ao   = qkv + 3 * d_model;       /* [d_model] */
    float *ff   = ao + d_model;            /* [d_inner] */
    float *sc   = ff + d_inner;            /* [n_ctx] */

    layer_norm_bf16(x, &blk->ln1, d_model, h);
    mm_bf8l(&blk->c_attn, h, qkv, q_buf, q_scales);

    float *q = qkv;
    float *k = qkv + d_model;
    float *v = qkv + 2 * d_model;
    if (rope) {
        apply_rope_bf16(q, rope, n_head, d_head);
        apply_rope_bf16(k, rope, n_head, d_head);
    }

    memcpy(K_cache + (size_t)pos * d_model, k, (size_t)d_model * sizeof(float));
    memcpy(V_cache + (size_t)pos * d_model, v, (size_t)d_model * sizeof(float));

    causal_attention_bf16(q, K_cache, V_cache, pos + 1, n_head, d_head, ao, sc);

    mm_bf8l(&blk->c_proj, ao, h, q_buf, q_scales);
    for (int i = 0; i < d_model; i++) x[i] = bf16_rne(x[i] + h[i]);

    layer_norm_bf16(x, &blk->ln2, d_model, h);
    mm_bf8l(&blk->c_fc, h, ff, q_buf, q_scales);
    gelu_bf16(ff, d_inner);
    mm_bf8l(&blk->mlp_proj, ff, h, q_buf, q_scales);
    for (int i = 0; i < d_model; i++) x[i] = bf16_rne(x[i] + h[i]);
}

void tsac_transformer_step_temporal(TSACTransformer *tf, int frame_idx,
                                    const int *prev_syms, int n_cb,
                                    float *h_t_out) {
    int dm  = tf->d_model;
    int dim = tf->codebook_dim;
    int pos = frame_idx % tf->n_ctx;

    float *x_sum = tf->scratch;             /* [1024] */
    float *x     = x_sum + dim;             /* [512] */
    float *blk_s = x + dm;                  /* block scratch */

    memset(x_sum, 0, (size_t)dim * sizeof(float));
    for (int cb = 0; cb < n_cb; cb++) {
        int s = (frame_idx > 0 && prev_syms) ? prev_syms[cb] : 0;
        tsac_transformer_accum_cb(tf, cb, s, x_sum);
    }

    mm_bf8l(&tf->cb_proj, x_sum, x, tf->q_buf, tf->q_scales);

    const float *rope = tf->rotary_embed + (size_t)pos * tf->d_key;
    size_t layer_stride = (size_t)tf->n_ctx * dm;

    for (int l = 0; l < tf->n_layer; l++) {
        run_block(&tf->layers[l], x,
                  tf->kv_tk + l * layer_stride,
                  tf->kv_tv + l * layer_stride,
                  pos, rope, dm, tf->n_head, tf->d_key, tf->d_inner,
                  blk_s, tf->q_buf, tf->q_scales);
    }

    layer_norm_bf16(x, &tf->ln_f, dm, h_t_out);
    tf->t_pos = pos + 1;
}

void tsac_transformer_step_codebook(TSACTransformer *tf, int cb,
                                    const float *h_t, const float *cb_sum_bf16,
                                    float *probs_out) {
    int dm = tf->d_model;
    float *xc     = tf->scratch;            /* [512] */
    float *hc     = xc + dm;                /* [512] */
    float *logits = hc + dm;                /* [1024] */
    float *blk_s  = logits + tf->vocab_size;

    if (cb == 0) {
        memcpy(xc, h_t, (size_t)dm * sizeof(float));
    } else {
        mm_bf8l(&tf->cb_dec_proj, cb_sum_bf16, xc, tf->q_buf, tf->q_scales);
    }

    const float *wpe = tf->cb_dec_wpe + (size_t)cb * dm;
    for (int i = 0; i < dm; i++) xc[i] = bf16_rne(xc[i] + wpe[i]);

    size_t layer_stride = (size_t)tf->n_codebooks * dm;
    for (int l = 0; l < tf->n_cb_layer; l++) {
        run_block(&tf->cb_layers[l], xc,
                  tf->kv_ck + l * layer_stride,
                  tf->kv_cv + l * layer_stride,
                  cb, NULL, dm, tf->n_head, tf->d_key, tf->d_inner,
                  blk_s, tf->q_buf, tf->q_scales);
    }

    layer_norm_bf16(xc, &tf->cb_ln_f, dm, hc);
    mm_bf8l(&tf->proj_f, hc, logits, tf->q_buf, tf->q_scales);
    softmax_bf16(logits, tf->vocab_size, probs_out);
}
