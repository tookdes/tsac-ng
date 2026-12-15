    if (!ctx) return;

    if (ctx->backend == TSAC_BACKEND_CUDA)
        tsac_cuda_shutdown(ctx->backend_priv);
    else if (ctx->backend == TSAC_BACKEND_HIP)
        tsac_hip_shutdown(ctx->backend_priv);
    else if (ctx->backend == TSAC_BACKEND_VULKAN)
        tsac_vk_shutdown(ctx->backend_priv);
    else if (ctx->backend == TSAC_BACKEND_LLVM)
        tsac_llvm_shutdown(ctx->backend_priv);

    if (ctx->trf) {
        tsac_transformer_free(ctx->trf);
        free(ctx->trf);
    }
    dac_model_destroy(ctx->model);
    free(ctx->model_path);
    free(ctx->trf_model_path);
    memset(ctx, 0, sizeof(*ctx));
    free(ctx);
}

/* Compress float32 PCM audio to TXC codebook indices. */
int tsac_compress(TSACContext *ctx,
                  const float *pcm, int n_samples, int channels,
                  uint8_t **out_data, size_t *out_size,
                  int n_codebooks)
{
    if (!ctx || !ctx->initialized || !pcm || !out_data || !out_size)
        return TSAC_ERR_PARAM;

    if (n_codebooks < 1 || n_codebooks > 12)
        return TSAC_ERR_PARAM;

    if (channels != 1 && channels != 2)
        return TSAC_ERR_PARAM;

    if (n_samples < 1)
        return TSAC_ERR_PARAM;

    TSCHeader hdr;
    txc_header_init(&hdr, channels == 2 ? 1 : 0, n_codebooks, 44100);

    hdr.block_len  = 512;
    hdr.n_blocks   = (n_samples + hdr.block_len - 1) / hdr.block_len;

    int n_frames = hdr.n_blocks;

    int *codebook_indices = NULL;

    if (ctx->backend == TSAC_BACKEND_CUDA) {
        int ret = tsac_cuda_encode(ctx->backend_priv, ctx->model,
                                   pcm, n_samples, channels,
                                   n_codebooks, hdr.block_len,
                                   &codebook_indices, &n_frames);
        if (ret != TSAC_OK) return ret;
    } else if (ctx->backend == TSAC_BACKEND_HIP) {
        int ret = tsac_hip_encode(ctx->backend_priv, ctx->model,
                                  pcm, n_samples, channels,
                                  n_codebooks, hdr.block_len,
                                  &codebook_indices, &n_frames);
        if (ret != TSAC_OK) return ret;
     } else if (ctx->backend == TSAC_BACKEND_VULKAN) {
        int ret = tsac_vk_encode(ctx->backend_priv, ctx->model,
                                 pcm, n_samples, channels,
                                 n_codebooks, hdr.block_len,
                                 &codebook_indices, &n_frames);
        if (ret != TSAC_OK) return ret;
    } else {
        int ret = cpu_encoder_run(ctx->model->tensors, ctx->model->n_tensors,
                                  pcm, n_samples, channels,
                                  n_codebooks, hdr.block_len,
                                  &codebook_indices, &n_frames);
        if (ret != TSAC_OK) return ret;
    }

    int ret;
    if (ctx->fast_mode) {
        ret = txc_write(&hdr, codebook_indices, n_frames, out_data, out_size);
    } else {
        ret = ensure_transformer_loaded(ctx, channels == 2 ? 1 : 0);
        if (ret == TSAC_OK) {
            uint8_t *payload = NULL;
            size_t payload_len = 0;
            uint32_t crc = 0;
            int n_streams = 1;
            if (ctx->backend == TSAC_BACKEND_VULKAN && ctx->backend_priv) {
                n_streams = n_frames / 256;
                if (n_streams < 1) n_streams = 1;
                if (n_streams > 128) n_streams = 128;
                ret = tsac_vk_normal_encode(ctx->backend_priv, codebook_indices, n_frames, n_codebooks,
                                            ctx->trf, n_streams, &payload, &payload_len, &crc);
                if (ret != TSAC_OK) {
                    fprintf(stderr, "tsac-ng: Vulkan Transformer encode fallback to CPU (err=%d)\n", ret);
                    n_streams = 1;
                    ret = tsac_normal_encode(codebook_indices, n_frames, n_codebooks,
                                             ctx->trf, &payload, &payload_len, &crc);
                }
            } else {
                ret = tsac_normal_encode(codebook_indices, n_frames, n_codebooks,
                                         ctx->trf, &payload, &payload_len, &crc);
            }
            if (ret == TSAC_OK) {
                ret = txc_write_normal(&hdr, n_frames, n_streams, payload, payload_len, crc,
                                       out_data, out_size);
                free(payload);
            }
        }
    }
    free(codebook_indices);

    return ret;
}

/* Decode a TXC byte buffer into float32 PCM.
 * Returns TSAC_OK on success, error code otherwise.
 * Caller must free *out_pcm. */
int tsac_decompress(TSACContext *ctx,
                    const uint8_t *txc_data, size_t txc_size,
                    float **out_pcm, int *out_samples, int *out_channels)
{
    if (!ctx || !ctx->initialized || !txc_data || !out_pcm || !out_samples || !out_channels)
        return TSAC_ERR_PARAM;

    TSCHeader hdr;
    int *codebook_indices = NULL;
    int n_frames = 0;
    int n_streams = 1;
    uint32_t expected_crc = 0;
    const uint8_t *payload = NULL;
    size_t payload_len = 0;

    int ret = txc_parse_header(txc_data, txc_size, &hdr, &n_streams,
                               &expected_crc, &payload, &payload_len);
    if (ret != TSAC_OK) return ret;

    int is_stereo_model = (hdr.flags & 0x80U) ? 1 : 0;
    int n_ch_streams    = (hdr.flags & 0x7FU) ? (int)(hdr.flags & 0x7FU) : 1;

    if (hdr.version >= 1) {
        ret = ensure_transformer_loaded(ctx, is_stereo_model);
        if (ret != TSAC_OK) return ret;
        if (ctx->backend == TSAC_BACKEND_VULKAN && ctx->backend_priv) {
            ret = tsac_vk_normal_decode(ctx->backend_priv, payload, payload_len, ctx->trf,
                                        (int)hdr.n_blocks, (int)hdr.n_codebooks,
                                        n_streams, n_ch_streams,
                                        expected_crc, 1,
                                        &codebook_indices, &n_frames);
            if (ret != TSAC_OK) {
                fprintf(stderr, "tsac-ng: Vulkan Transformer fallback to CPU (err=%d)\n", ret);
                ret = tsac_normal_decode(payload, payload_len, ctx->trf,
                                         (int)hdr.n_blocks, (int)hdr.n_codebooks,
                                         n_streams, n_ch_streams, ctx->n_threads,
                                         expected_crc, 1,
                                         &codebook_indices, &n_frames);
            }
        } else {
            ret = tsac_normal_decode(payload, payload_len, ctx->trf,
                                     (int)hdr.n_blocks, (int)hdr.n_codebooks,
                                     n_streams, n_ch_streams, ctx->n_threads,
                                     expected_crc, 1,
                                     &codebook_indices, &n_frames);
        }
        if (ret != TSAC_OK) return ret;
    } else {
        ret = txc_read(txc_data, txc_size, &hdr, &codebook_indices, &n_frames);
        if (ret != TSAC_OK) return ret;
    }

    int model_ch = is_stereo_model ? 2 : 1;
    if (hdr.block_len == 0 || hdr.n_blocks == 0 ||
        (size_t)hdr.n_blocks > (size_t)INT32_MAX / (size_t)hdr.block_len) {
        free(codebook_indices);
        return TSAC_ERR_FORMAT;
    }

    *out_channels = model_ch * n_ch_streams;
    *out_samples  = (int)(hdr.n_blocks * hdr.block_len);

    size_t total_samples = (size_t)(*out_samples) * (size_t)(*out_channels);
    float *pcm = (float *)calloc(total_samples, sizeof(float));
    if (!pcm) {
        free(codebook_indices);
        return TSAC_ERR_MEMORY;
    }

    if (n_ch_streams == 1) {
        if (ctx->backend == TSAC_BACKEND_CUDA) {
            ret = tsac_cuda_decode(ctx->backend_priv, ctx->model,
                                   codebook_indices, n_frames,
                                   hdr.n_codebooks, hdr.block_len,
                                   *out_channels,
                                   pcm, *out_samples);
        } else if (ctx->backend == TSAC_BACKEND_HIP) {
            ret = tsac_hip_decode(ctx->backend_priv, ctx->model,
                                   codebook_indices, n_frames,
                                   hdr.n_codebooks, hdr.block_len,
                                   *out_channels,
                                   pcm, *out_samples);
        } else if (ctx->backend == TSAC_BACKEND_VULKAN) {
            ret = tsac_vk_decode(ctx->backend_priv, ctx->model,
                                  codebook_indices, n_frames,
                                  hdr.n_codebooks, hdr.block_len,
                                  *out_channels,
                                  pcm, *out_samples);
        } else if (ctx->backend == TSAC_BACKEND_LLVM) {
            ret = tsac_llvm_decode(ctx->backend_priv, ctx->model,
                                    codebook_indices, n_frames,
                                    hdr.n_codebooks, hdr.block_len,
                                    *out_channels,
                                    pcm, *out_samples);
        } else {
            ret = dac_model_decode(ctx->model, codebook_indices, n_frames,
                                   hdr.n_codebooks, hdr.block_len,
                                   *out_channels,
                                   pcm, *out_samples,
                                   ctx->n_threads);
        }
    } else {
        /* Separate channel streams (e.g. -s dual mono): decode each stream independently and interleave */
        int *stream_idx = (int *)malloc((size_t)n_frames * hdr.n_codebooks * sizeof(int));
        float *stream_pcm = (float *)calloc((size_t)(*out_samples) * (size_t)model_ch, sizeof(float));
        if (!stream_idx || !stream_pcm) {
            free(stream_idx);
            free(stream_pcm);
            free(pcm);
            free(codebook_indices);
            return TSAC_ERR_MEMORY;
        }
        ret = TSAC_OK;
        for (int cs = 0; cs < n_ch_streams && ret == TSAC_OK; cs++) {
            for (int f = 0; f < n_frames; f++) {
                memcpy(stream_idx + (size_t)f * hdr.n_codebooks,
                       codebook_indices + ((size_t)f * n_ch_streams + cs) * hdr.n_codebooks,
                       (size_t)hdr.n_codebooks * sizeof(int));
            }
            memset(stream_pcm, 0, (size_t)(*out_samples) * (size_t)model_ch * sizeof(float));
            if (ctx->backend == TSAC_BACKEND_CUDA) {
                ret = tsac_cuda_decode(ctx->backend_priv, ctx->model,
                                       stream_idx, n_frames, hdr.n_codebooks,
                                       hdr.block_len, model_ch, stream_pcm, *out_samples);
            } else if (ctx->backend == TSAC_BACKEND_HIP) {
                ret = tsac_hip_decode(ctx->backend_priv, ctx->model,
                                      stream_idx, n_frames, hdr.n_codebooks,
                                      hdr.block_len, model_ch, stream_pcm, *out_samples);
            } else if (ctx->backend == TSAC_BACKEND_VULKAN) {
                ret = tsac_vk_decode(ctx->backend_priv, ctx->model,
                                     stream_idx, n_frames, hdr.n_codebooks,
                                     hdr.block_len, model_ch, stream_pcm, *out_samples);
            } else if (ctx->backend == TSAC_BACKEND_LLVM) {
                ret = tsac_llvm_decode(ctx->backend_priv, ctx->model,
                                       stream_idx, n_frames, hdr.n_codebooks,
                                       hdr.block_len, model_ch, stream_pcm, *out_samples);
            } else {
                ret = dac_model_decode(ctx->model, stream_idx, n_frames,
                                       hdr.n_codebooks, hdr.block_len, model_ch,
                                       stream_pcm, *out_samples, ctx->n_threads);
            }
            if (ret == TSAC_OK) {
                for (int s = 0; s < *out_samples; s++) {
                    for (int c = 0; c < model_ch; c++) {
                        pcm[(size_t)s * (*out_channels) + cs * model_ch + c] =
                            stream_pcm[(size_t)s * model_ch + c];
                    }
                }
            }
        }
        free(stream_idx);
        free(stream_pcm);
    }

    if (ret != TSAC_OK) {
        free(pcm);
        free(codebook_indices);
        return ret;
    }

    free(codebook_indices);
    *out_pcm = pcm;
    return TSAC_OK;
}

/* Compress a WAV file to TXC format.
 * Reads PCM from in_wav, encodes with n_codebooks, writes to out_txc. */
int tsac_compress_file(TSACContext *ctx, const char *in_wav, const char *out_txc, int n_codebooks)
{
    if (!ctx || !in_wav || !out_txc)
        return TSAC_ERR_PARAM;

    FILE *f = fopen(in_wav, "rb");
