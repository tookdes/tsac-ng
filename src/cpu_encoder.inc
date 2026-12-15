/* CPU encoder entry point: full DAC encoder + RVQ quantizer (float32 PCM -> TXC indices). */

typedef struct {
    int oc_start, oc_end;
    float *o;
    const float *x, *w, *b;
    int T_in, T_out, K, Ci, Co, stride, dilation, pad;
} EncConvJob;

static void *enc_conv_thread(void *arg) {
    EncConvJob *j = (EncConvJob *)arg;
    int T_in = j->T_in, T_out = j->T_out, K = j->K, Ci = j->Ci;
    int stride = j->stride, dil = j->dilation, pad = j->pad;
    for (int oc = j->oc_start; oc < j->oc_end; oc++) {
        float bias = j->b ? j->b[oc] : 0.0f;
        float *out_row = j->o + (size_t)oc * T_out;
        const float *w_oc = j->w + (size_t)oc * Ci * K;
        for (int oi = 0; oi < T_out; oi++) {
            out_row[oi] = bias;
        }
        for (int ic = 0; ic < Ci; ic++) {
            const float *x_ic = j->x + (size_t)ic * T_in;
            const float *w_ic = w_oc + (size_t)ic * K;
            for (int k = 0; k < K; k++) {
                float wv = w_ic[k];
                if (wv == 0.0f) continue;
                int off = k * dil - pad;
                if (stride == 1) {
                    int oi_lo = (off < 0) ? -off : 0;
                    int oi_hi = T_in - off;
                    if (oi_hi > T_out) oi_hi = T_out;
                    for (int oi = oi_lo; oi < oi_hi; oi++) {
                        out_row[oi] += x_ic[oi + off] * wv;
                    }
                } else {
                    for (int oi = 0; oi < T_out; oi++) {
                        int ii = oi * stride + off;
                        if (ii >= 0 && ii < T_in) {
                            out_row[oi] += x_ic[ii] * wv;
                        }
                    }
                }
            }
        }
    }
    return NULL;
}

static void enc_conv1d_mt(float *o, const float *x, const float *w, const float *b,
                          int T_in, int T_out, int K, int Ci, int Co,
                          int stride, int dilation, int pad, int n_threads) {
    int nt = n_threads;
    if (nt < 1) nt = 1;
    if (nt > Co) nt = Co;
    if (nt == 1 || (size_t)Co * T_out * Ci * K < 262144) {
        EncConvJob j = { 0, Co, o, x, w, b, T_in, T_out, K, Ci, Co, stride, dilation, pad };
        enc_conv_thread(&j);
        return;
    }
    tsac_thread_t *tid = (tsac_thread_t *)malloc((size_t)nt * sizeof(tsac_thread_t));
    EncConvJob *jobs = (EncConvJob *)malloc((size_t)nt * sizeof(EncConvJob));
    if (!tid || !jobs) {
        free(tid); free(jobs);
        EncConvJob j = { 0, Co, o, x, w, b, T_in, T_out, K, Ci, Co, stride, dilation, pad };
        enc_conv_thread(&j);
        return;
    }
    int per = (Co + nt - 1) / nt;
    int launched = 0;
    for (int t = 0; t < nt; t++) {
        int s = t * per;
        int e = s + per;
        if (s >= Co) break;
        if (e > Co) e = Co;
        jobs[launched] = (EncConvJob){ s, e, o, x, w, b, T_in, T_out, K, Ci, Co, stride, dilation, pad };
        tsac_thread_create(&tid[launched], enc_conv_thread, &jobs[launched]);
        launched++;
    }
    for (int t = 0; t < launched; t++) tsac_thread_join(tid[t]);
    free(tid);
    free(jobs);
}

static int enc_default_threads(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
    if (n < 1) n = 1;
    if (n > 8) n = 8;
    return n;
#else
    return 4;
#endif
}

typedef struct {
    float *w;
    const float *b;
    int Ci, K, Co;
} EncConvLayer;

typedef struct {
    const float *a0; int a0_C;
    EncConvLayer c1; /* K=7, dilated */
    const float *a2; int a2_C;
    EncConvLayer c3; /* K=1 */
} EncResUnit;

typedef struct {
    EncResUnit ru[3];
    const float *a3; int a3_C;
    EncConvLayer down; /* strided conv */
    int stride;
} EncBlock;

typedef struct {
    EncConvLayer e0;
    EncBlock blk[4];
    const float *e5_a; int e5_C;
    EncConvLayer e6;
} EncWeights;

static int load_enc_conv(DACTensor *ts, int nt, const char *prefix, EncConvLayer *L) {
    char wvn[128], wgn[128], bn[128];
    snprintf(wvn, sizeof(wvn), "%s.weight_v", prefix);
    snprintf(wgn, sizeof(wgn), "%s.weight_g", prefix);
    snprintf(bn,  sizeof(bn),  "%s.bias",     prefix);
    DACTensor *wv = tf(ts, nt, wvn);
    DACTensor *wg = tf(ts, nt, wgn);
    DACTensor *b  = tf(ts, nt, bn);
    if (!wv) return -1;
    L->w = dequant_weights(wv, wg, b, &L->Ci, &L->K, &L->Co, NULL);
    L->b = b ? (const float *)b->data : NULL;
    return L->w ? 0 : -1;
}

static void free_enc_weights(EncWeights *W) {
    free(W->e0.w);
    for (int b = 0; b < 4; b++) {
        for (int u = 0; u < 3; u++) {
            free(W->blk[b].ru[u].c1.w);
            free(W->blk[b].ru[u].c3.w);
        }
        free(W->blk[b].down.w);
    }
    free(W->e6.w);
    memset(W, 0, sizeof(*W));
}

int cpu_encoder_run(DACTensor *ts, int nt,
                    const float *pcm, int n_samples, int channels,
                    int n_codebooks, int block_len,
                    int **codebook_indices, int *n_frames) {
    if (!ts || !pcm || !codebook_indices || !n_frames || block_len <= 0)
        return TSAC_ERR_PARAM;

    int nf = (n_samples + block_len - 1) / block_len;
    if (nf < 1) nf = 1;
    *n_frames = nf;

    int n_threads = enc_default_threads();
    int rvq_dim = 1024;
    int padded_samples = nf * block_len;

    fprintf(stderr, "[cpu_enc] SIMD=%s frames=%d cb=%d ch=%d blk=%d threads=%d\n",
            cpu_simd_name(), nf, n_codebooks, channels, block_len, n_threads);

    /* Pre-dequantize all encoder conv weights once */
    EncWeights W;
    memset(&W, 0, sizeof(W));
    if (load_enc_conv(ts, nt, "encoder.block.0", &W.e0) != 0) {
        free_enc_weights(&W);
        return TSAC_ERR_MODEL;
    }
    for (int b = 1; b <= 4; b++) {
        EncBlock *B = &W.blk[b - 1];
        for (int u = 0; u < 3; u++) {
            char name[128];
            snprintf(name, sizeof(name), "encoder.block.%d.block.%d.block.0.alpha", b, u);
            DACTensor *a0 = tf(ts, nt, name);
            B->ru[u].a0 = a0 ? (const float *)a0->data : NULL;
            B->ru[u].a0_C = a0 ? a0->dims[0] : 0;

            snprintf(name, sizeof(name), "encoder.block.%d.block.%d.block.1", b, u);
            if (load_enc_conv(ts, nt, name, &B->ru[u].c1) != 0) {
                free_enc_weights(&W); return TSAC_ERR_MODEL;
            }
            snprintf(name, sizeof(name), "encoder.block.%d.block.%d.block.2.alpha", b, u);
            DACTensor *a2 = tf(ts, nt, name);
            B->ru[u].a2 = a2 ? (const float *)a2->data : NULL;
            B->ru[u].a2_C = a2 ? a2->dims[0] : 0;

            snprintf(name, sizeof(name), "encoder.block.%d.block.%d.block.3", b, u);
            if (load_enc_conv(ts, nt, name, &B->ru[u].c3) != 0) {
                free_enc_weights(&W); return TSAC_ERR_MODEL;
            }
        }
        char name[128];
        snprintf(name, sizeof(name), "encoder.block.%d.block.3.alpha", b);
        DACTensor *a3 = tf(ts, nt, name);
        B->a3 = a3 ? (const float *)a3->data : NULL;
        B->a3_C = a3 ? a3->dims[0] : 0;

        snprintf(name, sizeof(name), "encoder.block.%d.block.4", b);
        if (load_enc_conv(ts, nt, name, &B->down) != 0) {
            free_enc_weights(&W); return TSAC_ERR_MODEL;
        }
        B->stride = B->down.K / 2;
        if (B->stride < 1) B->stride = 1;
    }
    DACTensor *e5_a = tf(ts, nt, "encoder.block.5.alpha");
    W.e5_a = e5_a ? (const float *)e5_a->data : NULL;
    W.e5_C = e5_a ? e5_a->dims[0] : 0;
    if (load_enc_conv(ts, nt, "encoder.block.6", &W.e6) != 0) {
        free_enc_weights(&W); return TSAC_ERR_MODEL;
    }

    float *features = (float *)calloc((size_t)rvq_dim * nf, sizeof(float));
    if (!features) { free_enc_weights(&W); return TSAC_ERR_MEMORY; }

    /* Process in batches of frames with temporal context padding so strided/dilated convs
     * match full-sequence receptive fields without boundary artifacts or huge RAM use. */
    const int ENC_BATCH = 32;
    const int ENC_PAD = 6;
    const int dilations[3] = { 1, 3, 9 };

    for (int batch_start = 0; batch_start < nf; batch_start += ENC_BATCH) {
        int batch_end = batch_start + ENC_BATCH;
        if (batch_end > nf) batch_end = nf;
        int batch_frames = batch_end - batch_start;

        int ctx_start = batch_start - ENC_PAD;
        if (ctx_start < 0) ctx_start = 0;
        int ctx_end = batch_end + ENC_PAD;
        if (ctx_end > nf) ctx_end = nf;
        int ctx_frames = ctx_end - ctx_start;
        int ctx_samples = ctx_frames * block_len;

        /* De-interleave PCM into [Ci, ctx_samples] */
        float *x0 = (float *)calloc((size_t)W.e0.Ci * ctx_samples, sizeof(float));
        if (!x0) { free(features); free_enc_weights(&W); return TSAC_ERR_MEMORY; }
        int sample_off = ctx_start * block_len;
        for (int t = 0; t < ctx_samples; t++) {
            int si = sample_off + t;
            if (si >= n_samples) break;
            for (int c = 0; c < W.e0.Ci; c++) {
                int sc = (c < channels) ? c : 0;
                x0[(size_t)c * ctx_samples + t] = pcm[(size_t)si * channels + sc];
            }
        }

        /* encoder.block.0: Conv1d(ch -> 64, K=7, pad=3) */
        float *cur = (float *)malloc((size_t)W.e0.Co * ctx_samples * sizeof(float));
        if (!cur) { free(x0); free(features); free_enc_weights(&W); return TSAC_ERR_MEMORY; }
        enc_conv1d_mt(cur, x0, W.e0.w, W.e0.b, ctx_samples, ctx_samples,
                      W.e0.K, W.e0.Ci, W.e0.Co, 1, 1, W.e0.K / 2, n_threads);
        free(x0);
        int cur_C = W.e0.Co;
        int cur_T = ctx_samples;

        /* 4 EncoderBlocks: 3 dilated ResidualUnits (d=1,3,9) + Snake + strided downsample */
        for (int b = 0; b < 4; b++) {
            EncBlock *B = &W.blk[b];
            for (int u = 0; u < 3; u++) {
                EncResUnit *RU = &B->ru[u];
                int dil = dilations[u];
                size_t sz = (size_t)cur_C * cur_T;
                float *res = (float *)malloc(sz * sizeof(float));
                float *tmp = (float *)malloc((size_t)RU->c1.Co * cur_T * sizeof(float));
                if (!res || !tmp) {
                    free(res); free(tmp); free(cur); free(features); free_enc_weights(&W);
                    return TSAC_ERR_MEMORY;
                }
                memcpy(res, cur, sz * sizeof(float));
                if (RU->a0) snake_parallel(cur, cur, RU->a0, (int)sz, RU->a0_C, n_threads);
                enc_conv1d_mt(tmp, cur, RU->c1.w, RU->c1.b, cur_T, cur_T,
                              RU->c1.K, RU->c1.Ci, RU->c1.Co, 1, dil, (RU->c1.K / 2) * dil, n_threads);
                if (RU->a2) snake_parallel(tmp, tmp, RU->a2, RU->c1.Co * cur_T, RU->a2_C, n_threads);
                enc_conv1d_mt(cur, tmp, RU->c3.w, RU->c3.b, cur_T, cur_T,
                              RU->c3.K, RU->c3.Ci, RU->c3.Co, 1, 1, RU->c3.K / 2, n_threads);
                add_parallel(cur, cur, res, (int)sz, n_threads);
                free(tmp);
                free(res);
            }

            if (B->a3) snake_parallel(cur, cur, B->a3, cur_C * cur_T, B->a3_C, n_threads);
            int stride = B->stride;
            int pad = (B->down.K - stride) / 2; /* ceil(stride/2) for even strides 2,4,8,8 */
            int nxt_T = cur_T / stride;
            float *nxt = (float *)malloc((size_t)B->down.Co * nxt_T * sizeof(float));
            if (!nxt) { free(cur); free(features); free_enc_weights(&W); return TSAC_ERR_MEMORY; }
            enc_conv1d_mt(nxt, cur, B->down.w, B->down.b, cur_T, nxt_T,
                          B->down.K, B->down.Ci, B->down.Co, stride, 1, pad, n_threads);
            free(cur);
            cur = nxt;
            cur_C = B->down.Co;
            cur_T = nxt_T;
        }

        /* encoder.block.5 (Snake) + encoder.block.6 (Conv1d 1024->1024, K=3) */
        if (W.e5_a) snake_parallel(cur, cur, W.e5_a, cur_C * cur_T, W.e5_C, n_threads);
        float *enc_out = (float *)malloc((size_t)W.e6.Co * cur_T * sizeof(float));
        if (!enc_out) { free(cur); free(features); free_enc_weights(&W); return TSAC_ERR_MEMORY; }
        enc_conv1d_mt(enc_out, cur, W.e6.w, W.e6.b, cur_T, cur_T,
                      W.e6.K, W.e6.Ci, W.e6.Co, 1, 1, W.e6.K / 2, n_threads);
        free(cur);

        /* Copy non-padded batch frames into features[rvq_dim, nf] */
        int discard = batch_start - ctx_start;
        for (int d = 0; d < rvq_dim && d < W.e6.Co; d++) {
            for (int f = 0; f < batch_frames && (discard + f) < cur_T; f++) {
                features[(size_t)d * nf + (batch_start + f)] =
                    enc_out[(size_t)d * cur_T + (discard + f)];
            }
        }
        free(enc_out);

        int pct = (int)((float)batch_end / (float)nf * 100.0f);
        if (pct > 100) pct = 100;
        fprintf(stderr, "%3u%%\r", pct);
        fflush(stderr);
    }
    fprintf(stderr, "\n");
    free_enc_weights(&W);

    /* Residual Vector Quantization (Descript DAC: in_proj -> L2-norm nearest codebook -> out_proj) */
    int *indices = (int *)calloc((size_t)nf * n_codebooks, sizeof(int));
    if (!indices) { free(features); return TSAC_ERR_MEMORY; }
    float *residual = (float *)malloc((size_t)rvq_dim * nf * sizeof(float));
    if (!residual) { free(indices); free(features); return TSAC_ERR_MEMORY; }
    memcpy(residual, features, (size_t)rvq_dim * nf * sizeof(float));
    free(features);

    for (int cb = 0; cb < n_codebooks && cb < 12; cb++) {
        char ip_prefix[128], op_prefix[128], cb_name[128];
        snprintf(ip_prefix, sizeof(ip_prefix), "quantizer.quantizers.%d.in_proj", cb);
        snprintf(op_prefix, sizeof(op_prefix), "quantizer.quantizers.%d.out_proj", cb);
        snprintf(cb_name,   sizeof(cb_name),   "quantizer.quantizers.%d.codebook.weight", cb);

        DACTensor *cb_t = tf(ts, nt, cb_name);
        EncConvLayer in_p = {0}, out_p = {0};
        if (!cb_t || load_enc_conv(ts, nt, ip_prefix, &in_p) != 0 ||
            load_enc_conv(ts, nt, op_prefix, &out_p) != 0) {
            free(in_p.w); free(out_p.w);
            continue;
        }

        int emb_dim = cb_t->dims[0]; /* 8 */
        int vocab   = cb_t->dims[1]; /* 1024 */
        const float *cb_data = (const float *)cb_t->data; /* [vocab][emb_dim] */

        /* Precompute L2-normalized codebook entries */
        float *cb_norm = (float *)malloc((size_t)vocab * emb_dim * sizeof(float));
        if (!cb_norm) {
            free(in_p.w); free(out_p.w); free(residual); free(indices);
            return TSAC_ERR_MEMORY;
        }
        for (int e = 0; e < vocab; e++) {
            const float *src = cb_data + (size_t)e * emb_dim;
            float *dst = cb_norm + (size_t)e * emb_dim;
            float n2 = 0.0f;
            for (int k = 0; k < emb_dim; k++) n2 += src[k] * src[k];
            float inv = 1.0f / sqrtf(n2 + 1e-12f);
            for (int k = 0; k < emb_dim; k++) dst[k] = src[k] * inv;
        }

        float z_e[64], z_en[64];
        for (int f = 0; f < nf; f++) {
            /* Project 1024 -> emb_dim via in_proj */
            float n2 = 0.0f;
            for (int k = 0; k < emb_dim && k < in_p.Co; k++) {
                float sum = in_p.b ? in_p.b[k] : 0.0f;
                const float *wrow = in_p.w + (size_t)k * in_p.Ci;
                for (int d = 0; d < in_p.Ci && d < rvq_dim; d++) {
                    sum += residual[(size_t)d * nf + f] * wrow[d];
                }
                z_e[k] = sum;
                n2 += sum * sum;
            }
            float inv = 1.0f / sqrtf(n2 + 1e-12f);
            for (int k = 0; k < emb_dim; k++) z_en[k] = z_e[k] * inv;

            /* L2-normalized nearest neighbor = argmax dot(z_en, cb_norm[e]) */
            float best_dot = -1e30f;
            int best_e = 0;
            for (int e = 0; e < vocab; e++) {
                const float *ce = cb_norm + (size_t)e * emb_dim;
                float dot = 0.0f;
                for (int k = 0; k < emb_dim; k++) dot += z_en[k] * ce[k];
                if (dot > best_dot) {
                    best_dot = dot;
                    best_e = e;
                }
            }
            indices[f * n_codebooks + cb] = best_e;

            /* Subtract out_proj(codebook[best_e]) from residual */
            const float *emb = cb_data + (size_t)best_e * emb_dim;
            for (int d = 0; d < out_p.Co && d < rvq_dim; d++) {
                float sum = out_p.b ? out_p.b[d] : 0.0f;
                const float *wrow = out_p.w + (size_t)d * out_p.Ci;
                for (int k = 0; k < emb_dim && k < out_p.Ci; k++) {
                    sum += emb[k] * wrow[k];
                }
                residual[(size_t)d * nf + f] -= sum;
            }
        }

        free(cb_norm);
        free(in_p.w);
        free(out_p.w);
    }

    (void)padded_samples;
    free(residual);
    *codebook_indices = indices;
    return TSAC_OK;
}
