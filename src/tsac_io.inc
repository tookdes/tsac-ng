/* File adapters. Report success only after buffered output reaches the OS. */
static int close_output(FILE *f, int ret)
{
    if (ferror(f)) ret = TSAC_ERR_FILE;
    if (fclose(f) != 0) ret = TSAC_ERR_FILE;
    return ret;
}

static void report_bitrate(size_t bytes, int frames)
{
    if (frames > 0)
        fprintf(stderr, "bitrate=%.2f kb/s\n", (double)bytes * 8.0 * TSAC_WAV_RATE / frames / 1000.0);
}

int tsac_compress_file(TSACContext *ctx, const char *in_wav, const char *out_txc, int n_codebooks)
{
    if (!ctx || !in_wav || !out_txc) return TSAC_ERR_PARAM;
    FILE *f = fopen(in_wav, "rb");
    if (!f) return TSAC_ERR_FILE;
    float *pcm = NULL;
    int frames = 0, channels = 0;
    int ret = wav_read(f, &pcm, &frames, &channels);
    fclose(f);
    if (ret != TSAC_OK) return ret;

    uint8_t *data = NULL;
    size_t size = 0;
    ret = tsac_compress(ctx, pcm, frames, channels, &data, &size, n_codebooks);
    free(pcm);
    if (ret != TSAC_OK) return ret;
    FILE *fo = fopen(out_txc, "wb");
    if (fo) {
        if (fwrite(data, 1, size, fo) != size) ret = TSAC_ERR_FILE;
        ret = close_output(fo, ret);
    } else {
        ret = TSAC_ERR_FILE;
    }
    free(data);
    if (ret == TSAC_OK) report_bitrate(size, frames);
    return ret;
}

int tsac_decompress_file(TSACContext *ctx, const char *in_txc, const char *out_wav)
{
    if (!ctx || !in_txc || !out_wav) return TSAC_ERR_PARAM;
    FILE *f = fopen(in_txc, "rb");
    if (!f) return TSAC_ERR_FILE;
    long length = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (length < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return TSAC_ERR_FILE; }
    if (!length) { fclose(f); return TSAC_ERR_FORMAT; }
    size_t size = (size_t)length;
    uint8_t *data = (uint8_t *)malloc(size);
    if (!data) { fclose(f); return TSAC_ERR_MEMORY; }
    if (fread(data, 1, size, f) != size) {
        free(data);
        fclose(f);
        return TSAC_ERR_FILE;
    }
    fclose(f);

    /* Reject a recording too large for classic RIFF before starting inference
     * or opening/truncating the user's destination. */
    TSCHeader hdr;
    int ret = txc_parse_header(data, size, &hdr, NULL, NULL, NULL, NULL);
    if (ret == TSAC_OK) {
        unsigned streams = hdr.flags & 0x7fU;
        unsigned channels = (hdr.flags & 0x80U ? 2u : 1u) * (streams ? streams : 1u);
        if (!wav_fits_riff((uint64_t)hdr.n_blocks * hdr.block_len, channels)) {
            fprintf(stderr, "tsac-ng: invalid length or WAV exceeds RIFF size limit\n");
            ret = TSAC_ERR_FORMAT;
        }
    }
    float *pcm = NULL;
    int frames = 0, channels = 0;
    if (ret == TSAC_OK)
        ret = tsac_decompress(ctx, data, size, &pcm, &frames, &channels);
    free(data);
    if (ret != TSAC_OK) return ret;

    FILE *fo = fopen(out_wav, "wb");
    if (fo) {
        ret = wav_write(fo, pcm, frames, channels);
        ret = close_output(fo, ret);
    } else {
        ret = TSAC_ERR_FILE;
    }
    free(pcm);
    if (ret == TSAC_OK) report_bitrate(size, frames);
    return ret;
}
