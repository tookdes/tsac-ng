/* WAV I/O shared by file API and standalone format tests. */
#include "tsac.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TSAC_WAV_RATE 44100u

static uint16_t wav_u16(const uint8_t *p)
{
    return (uint16_t)(p[0] | (uint16_t)p[1] << 8);
}

static uint32_t wav_u32(const uint8_t *p)
{
    return wav_u16(p) | ((uint32_t)wav_u16(p + 2) << 16);
}

static void wav_put32(uint8_t *p, uint32_t n)
{
    p[0] = (uint8_t)n;
    p[1] = (uint8_t)(n >> 8);
    p[2] = (uint8_t)(n >> 16);
    p[3] = (uint8_t)(n >> 24);
}

typedef struct {
    unsigned format, channels, sample_bytes, frame_bytes;
} WavFormat;

static int wav_format(const uint8_t *fmt, uint32_t len, WavFormat *out)
{
    if (len < 16) return TSAC_ERR_FORMAT;
    unsigned format = wav_u16(fmt);
    unsigned channels = wav_u16(fmt + 2);
    unsigned bits = wav_u16(fmt + 14);
    if (format == 0xfffe) {
        /* WAVE_FORMAT_EXTENSIBLE: PCM and IEEE float subtypes only. */
        static const uint8_t suffix[14] =
            {0,0,0,0,0x10,0,0x80,0,0,0xaa,0,0x38,0x9b,0x71};
        if (len < 40 || wav_u16(fmt + 16) < 22 || wav_u16(fmt + 16) > len - 18 ||
            memcmp(fmt + 26, suffix, sizeof(suffix)) != 0)
            return TSAC_ERR_FORMAT;
        format = wav_u16(fmt + 24);
        /* Valid PCM bits are left aligned in their storage container. */
        unsigned valid = wav_u16(fmt + 18);
        if (valid > bits || (format == 3 && valid && valid != bits))
            return TSAC_ERR_FORMAT;
    }
    if ((format != 1 && format != 3) || (format == 3 && bits != 32) ||
        (bits != 8 && bits != 16 && bits != 24 && bits != 32) ||
        (channels != 1 && channels != 2) || wav_u16(fmt + 12) != channels * (bits / 8))
        return TSAC_ERR_FORMAT;
    if (wav_u32(fmt + 4) != TSAC_WAV_RATE) {
        fprintf(stderr, "tsac-ng: WAV input must be 44100 Hz; resample before encoding\n");
        return TSAC_ERR_FORMAT;
    }
    out->format = format;
    out->channels = channels;
    out->sample_bytes = bits / 8;
    out->frame_bytes = channels * out->sample_bytes;
    return TSAC_OK;
}

static int wav_read_samples(FILE *f, WavFormat fmt, uint32_t len, float **out, int *n)
{
    if (!len || len % fmt.frame_bytes) return TSAC_ERR_FORMAT;
    size_t frames = len / fmt.frame_bytes;
    size_t count = len / fmt.sample_bytes;
    /* Backends pad to 512 and use signed sample indices. */
    if (frames > INT_MAX - 511 || count > INT_MAX || count > SIZE_MAX / sizeof(float))
        return TSAC_ERR_FORMAT;
    float *pcm = (float *)malloc(count * sizeof(float));
    if (!pcm) return TSAC_ERR_MEMORY;
    uint8_t buf[16384];
    size_t batch = sizeof(buf) / fmt.sample_bytes;
    for (size_t base = 0; base < count; ) {
        size_t take = count - base < batch ? count - base : batch;
        if (fread(buf, fmt.sample_bytes, take, f) != take) {
            free(pcm);
            return TSAC_ERR_FILE;
        }
        const uint8_t *p = buf;
        for (size_t i = 0; i < take; i++, p += fmt.sample_bytes) {
            float *dst = &pcm[base + i];
            if (fmt.format == 3) {
                uint32_t raw = wav_u32(p);
                if ((raw & 0x7f800000u) == 0x7f800000u) {
                    free(pcm);
                    return TSAC_ERR_FORMAT;
                }
                memcpy(dst, &raw, sizeof(raw));
            } else if (fmt.sample_bytes == 1) {
                *dst = ((int)p[0] - 128) / 128.0f;
            } else {
                /* Little-endian signed PCM without implementation-defined sign extension. */
                uint32_t raw = wav_u16(p);
                if (fmt.sample_bytes >= 3) raw |= (uint32_t)p[2] << 16;
                if (fmt.sample_bytes == 4) raw |= (uint32_t)p[3] << 24;
                uint32_t sign = (uint32_t)1 << (8 * fmt.sample_bytes - 1);
                *dst = (float)((int64_t)(raw ^ sign) - sign) / (float)sign;
            }
        }
        base += take;
    }
    *out = pcm;
    *n = (int)frames;
    return TSAC_OK;
}

static int wav_read(FILE *f, float **pcm, int *frames, int *channels)
{
    uint8_t hdr[12];
    if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr) ||
        memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4) || wav_u32(hdr + 4) < 4)
        return TSAC_ERR_FORMAT;
    uint32_t left = wav_u32(hdr + 4) - 4;
    WavFormat fmt = {0};
    while (left >= 8) {
        if (fread(hdr, 1, 8, f) != 8) return TSAC_ERR_FILE;
        left -= 8;
        uint32_t len = wav_u32(hdr + 4);
        if (len > left) return TSAC_ERR_FORMAT;
        if (!memcmp(hdr, "data", 4)) {
            if (!fmt.channels) return TSAC_ERR_FORMAT;
            *channels = (int)fmt.channels;
            return wav_read_samples(f, fmt, len, pcm, frames);
        }
        /* Unknown chunks and extended fmt payloads end on even boundaries. */
        uint32_t skip = len + (len & 1u);
        if (skip > left) return TSAC_ERR_FORMAT;
        left -= skip;
        if (!memcmp(hdr, "fmt ", 4)) {
            uint8_t bytes[40];
            size_t take = len < sizeof(bytes) ? len : sizeof(bytes);
            if (fmt.channels || fread(bytes, 1, take, f) != take) return TSAC_ERR_FORMAT;
            int ret = wav_format(bytes, len, &fmt);
            if (ret != TSAC_OK) return ret;
            skip -= (uint32_t)take;
        }
        while (skip) {
            long step = skip > (uint32_t)INT_MAX ? INT_MAX : (long)skip;
            if (fseek(f, step, SEEK_CUR) != 0) return TSAC_ERR_FILE;
            skip -= (uint32_t)step;
        }
    }
    return TSAC_ERR_FORMAT;
}

static int wav_fits_riff(uint64_t samples, unsigned channels)
{
    return channels > 0 && samples > 0 &&
           samples <= (UINT32_MAX - 36u) / sizeof(float) / channels;
}

static int wav_write(FILE *f, const float *pcm, int frames, int channels)
{
    if (!wav_fits_riff(frames, channels)) return TSAC_ERR_FORMAT;
    size_t count = (size_t)frames * channels;
    uint32_t bytes = (uint32_t)(count * sizeof(float));
    uint8_t hdr[44] = {0};
    memcpy(hdr, "RIFF", 4);
    wav_put32(hdr + 4, 36 + bytes);
    memcpy(hdr + 8, "WAVEfmt ", 8);
    wav_put32(hdr + 16, 16);
    hdr[20] = 3; /* IEEE float */
    hdr[22] = (uint8_t)channels;
    wav_put32(hdr + 24, TSAC_WAV_RATE);
    unsigned align = (unsigned)channels * sizeof(float);
    wav_put32(hdr + 28, TSAC_WAV_RATE * align);
    hdr[32] = (uint8_t)align;
    hdr[33] = (uint8_t)(align >> 8);
    hdr[34] = 32;
    memcpy(hdr + 36, "data", 4);
    wav_put32(hdr + 40, bytes);
    if (fwrite(hdr, 1, sizeof(hdr), f) != sizeof(hdr)) return TSAC_ERR_FILE;
    uint8_t buf[16384];
    while (count) {
        size_t take = count < sizeof(buf) / 4 ? count : sizeof(buf) / 4;
        for (size_t i = 0; i < take; i++) {
            uint32_t bits;
            memcpy(&bits, pcm + i, sizeof(bits));
            wav_put32(buf + i * 4, bits);
        }
        if (fwrite(buf, 4, take, f) != take) return TSAC_ERR_FILE;
        pcm += take;
        count -= take;
    }
    return TSAC_OK;
}
