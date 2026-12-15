/* Device loss and other unrecoverable failures must not lead to more GPU work. */
static int can_retry_transformer_on_cpu(int ret)
{
    return ret == TSAC_ERR_VK_UNAVAILABLE || ret == TSAC_ERR_MEMORY;
}

static int encode_normal(TSACContext *ctx, const TSCHeader *hdr,
                         const int *indices, int n_frames, int n_cb,
                         uint8_t **out_data, size_t *out_size)
{
    uint8_t *payload = NULL;
    size_t payload_len = 0;
    uint32_t crc = 0;
    int n_streams = 1;
    int encode_on_cpu = !ctx->vulkan_transformer;
    int ret;
    if (!encode_on_cpu) {
        /* Keep streams within the context when possible. The runtime lowers
         * this request as needed for device limits; the header records the
         * actual stream count. */
        int requested = 1 + (n_frames - 1) / ctx->trf->n_ctx;
        if (requested > 128) requested = 128;
        ret = tsac_vk_normal_plan(ctx->backend_priv, ctx->trf, requested, 1, 1, &n_streams);
        if (ret == TSAC_OK) {
            if (n_streams != requested)
                fprintf(stderr, "tsac-ng: limiting Vulkan Transformer to %d entropy streams (requested %d)\n",
                        n_streams, requested);
            ret = tsac_vk_normal_encode(ctx->backend_priv, indices, n_frames, n_cb,
                                       ctx->trf, n_streams, &payload, &payload_len, &crc);
        }
        if (can_retry_transformer_on_cpu(ret)) {
            fprintf(stderr, "tsac-ng: Vulkan Transformer encode unavailable (code %d), falling back to CPU Transformer\n",
                    ret);
            encode_on_cpu = 1;
        }
    }
    if (encode_on_cpu) {
        n_streams = 1;
        ret = tsac_normal_encode(indices, n_frames, n_cb, ctx->trf,
                                 &payload, &payload_len, &crc);
    }
    if (ret == TSAC_OK)
        ret = txc_write_normal(hdr, n_frames, n_streams, payload, payload_len, crc,
                               out_data, out_size);
    free(payload);
    return ret;
}

static int decode_normal(TSACContext *ctx, const TSCHeader *hdr,
                         const uint8_t *payload, size_t payload_len,
                         int n_streams, int n_ch_streams, uint32_t expected_crc,
                         int **out_indices, int *out_frames)
{
    int gpu_first = ctx->vulkan_transformer && has_vulkan_backend(ctx);
    if (gpu_first) {
        int ret = tsac_vk_normal_decode(ctx->backend_priv, payload, payload_len, ctx->trf,
                                        (int)hdr->n_blocks, (int)hdr->n_codebooks,
                                        n_streams, n_ch_streams, expected_crc, 1,
                                        out_indices, out_frames);
        if (ret == TSAC_ERR_CRC)
            fprintf(stderr, "tsac-ng: Vulkan Transformer CRC mismatch, falling back to CPU Transformer\n");
        else if (can_retry_transformer_on_cpu(ret))
            fprintf(stderr, "tsac-ng: Vulkan Transformer decode unavailable (code %d), falling back to CPU Transformer\n",
                    ret);
        else
            return ret;
    }

    int ret = tsac_normal_decode(payload, payload_len, ctx->trf,
                                 (int)hdr->n_blocks, (int)hdr->n_codebooks,
                                 n_streams, n_ch_streams, ctx->n_threads, expected_crc, 1,
                                 out_indices, out_frames);
    if (ret == TSAC_ERR_CRC && !gpu_first && has_vulkan_backend(ctx)) {
        /* Preserve support for existing GPU-produced files. Do not accept
         * the legacy result unless it passes the same index CRC check. */
        fprintf(stderr, "tsac-ng: retrying legacy Vulkan Transformer after CPU CRC mismatch\n");
        int legacy = tsac_vk_normal_decode(ctx->backend_priv, payload, payload_len, ctx->trf,
                                           (int)hdr->n_blocks, (int)hdr->n_codebooks,
                                           n_streams, n_ch_streams, expected_crc, 1,
                                           out_indices, out_frames);
        if (legacy == TSAC_OK) {
            fprintf(stderr, "tsac-ng: legacy Vulkan Transformer CRC verified\n");
            return TSAC_OK;
        }
        if (legacy == TSAC_ERR_VK_DEVICE_LOST)
            return legacy;
        if (legacy != TSAC_ERR_CRC)
            fprintf(stderr, "tsac-ng: legacy Vulkan Transformer retry failed (code %d)\n", legacy);
    }
    return ret;
}

/* Compress float32 PCM audio to TXC codebook indices. */
int tsac_compress(TSACContext *ctx,
                  const float *pcm, int n_samples, int channels,
                  uint8_t **out_data, size_t *out_size,
                  int n_codebooks)
{
    if (!ctx || !ctx->initialized || !pcm || !out_data || !out_size)
        return TSAC_ERR_PARAM;

    if ((channels != 1 && channels != 2) || n_samples < 1 ||
        n_samples > INT_MAX - 511 || n_samples > INT_MAX / channels)
        return TSAC_ERR_PARAM;

    int max_cb = channels == 1 ? 9 : 12;
    if (!n_codebooks) n_codebooks = max_cb;
    if (n_codebooks < 1 || n_codebooks > max_cb) {
        fprintf(stderr, "tsac-ng: %d-channel input requires 1 to %d codebooks\n", channels, max_cb);
        return TSAC_ERR_PARAM;
    }
    int ready = ensure_dac_loaded(ctx, channels);
    if (ready != TSAC_OK) return ready;
    if (!ctx->fast_mode) {
        ready = ensure_transformer_loaded(ctx, channels == 2);
        if (ready != TSAC_OK) return ready;
    }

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
                                  &codebook_indices, &n_frames, ctx->n_threads);
        if (ret != TSAC_OK) return ret;
    }

    int ret = ctx->fast_mode
        ? txc_write(&hdr, codebook_indices, n_frames, out_data, out_size)
        : encode_normal(ctx, &hdr, codebook_indices, n_frames, n_codebooks, out_data, out_size);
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

    if (hdr.n_codebooks > (is_stereo_model ? 12 : 9)) return TSAC_ERR_FORMAT;
    ret = ensure_dac_loaded(ctx, is_stereo_model ? 2 : 1);
    if (ret != TSAC_OK) return ret;

    if (hdr.version >= 1) {
        ret = ensure_transformer_loaded(ctx, is_stereo_model);
        if (ret != TSAC_OK) return ret;
        ret = decode_normal(ctx, &hdr, payload, payload_len,
                            n_streams, n_ch_streams, expected_crc,
                            &codebook_indices, &n_frames);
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

    if ((size_t)*out_samples > SIZE_MAX / sizeof(float) / (size_t)*out_channels ||
        *out_samples > INT_MAX / model_ch) {
        free(codebook_indices);
        return TSAC_ERR_FORMAT;
    }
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
