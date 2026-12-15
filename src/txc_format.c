/*
 * txc_format.c — Official TSAC ("FBAZ") container reader & writer.
 *
 * Fast mode (version = 0):
 *   0..3   "FBAZ"
 *   4..5   0x0000 (BE u16)
 *   6      flags (u8): bit7=joint stereo, low 7 bits=channel streams
 *   7      n_codebooks (u8): 1..12
 *   8..    10-bit big-endian packed codebook indices (MSB first)
 *
 * Normal mode (version = 1):
 *   0..3   "FBAZ"
 *   4..5   0x0001 (BE u16)
 *   6      flags (u8): bit7=joint stereo, low 7 bits=channel streams
 *   7      n_codebooks (u8): 1..12
 *   8..11  n_frames (BE u32)
 *   12..13 n_streams (BE u16)
 *   14..len-5  range-coded bitstream
 *   len-4..len-1  BE u32 MPEG-2 CRC32 over decoded LE int32_t[n_frames * n_ch_streams * n_cb]
 */
#include "txc_format.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static uint16_t read_be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint32_t read_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static void write_be16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)(v & 0xFF);
}

static void write_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)(v & 0xFF);
}

void txc_header_init(TSCHeader *hdr, int stereo, int n_codebooks, int sample_rate) {
    if (!hdr) return;
    memset(hdr, 0, sizeof(*hdr));
    hdr->magic[0]    = 'F';
    hdr->magic[1]    = 'B';
    hdr->magic[2]    = 'A';
    hdr->magic[3]    = 'Z';
    hdr->version     = 0;
    hdr->n_codebooks = (uint16_t)(n_codebooks & 0xFFFF);
    hdr->block_len   = 512;
    hdr->n_blocks    = 0;
    hdr->sample_rate = (uint32_t)(sample_rate > 0 ? sample_rate : 44100);
    /* Official byte 6: bit7 = (model_channels - 1), bits0..6 = n_ch_streams */
    hdr->flags       = stereo ? 0x81U : 0x01U;
    hdr->data_offset = 8;
}

/* A temporal frame contains one set of codebooks per independent channel
 * stream. The high bit selects the DAC, not an extra stream. Accept the
 * legacy zero channel count as one, like the public decoder. */
static unsigned symbols_per_frame(const TSCHeader *hdr) {
    unsigned channels = hdr->flags & 0x7fU;
    unsigned limit = (hdr->flags & 0x80U) ? 12U : 9U;
    if (hdr->flags > UINT8_MAX || !hdr->n_codebooks || hdr->n_codebooks > limit)
        return 0;
    return (channels ? channels : 1U) * hdr->n_codebooks;
}

static int valid_frame_count(uint64_t frames, unsigned width) {
    return width && frames && frames <= INT32_MAX / 512 &&
           frames <= SIZE_MAX / sizeof(int) / width;
}

/* Write official fast-mode FBAZ v0 (8-byte header + 10-bit BE bitpacked indices) */
int txc_write(const TSCHeader *hdr,
              const int *codebook_indices, int n_frames,
              uint8_t **out_data, size_t *out_size) {
    if (!hdr || !codebook_indices || !out_data || !out_size || n_frames <= 0)
        return TSAC_ERR_PARAM;

    unsigned width = symbols_per_frame(hdr);
    if (!valid_frame_count(n_frames, width)) return TSAC_ERR_PARAM;
    size_t n_idx = (size_t)n_frames * width;
    size_t payload_bytes = (size_t)(((uint64_t)n_idx * 10 + 7) / 8);
    size_t total_size = 8 + payload_bytes;

    uint8_t *buf = (uint8_t *)calloc(total_size, 1);
    if (!buf) return TSAC_ERR_MEMORY;

    buf[0] = 'F'; buf[1] = 'B'; buf[2] = 'A'; buf[3] = 'Z';
    write_be16(buf + 4, 0); /* version = 0 (fast) */
    buf[6] = (uint8_t)(hdr->flags ? (hdr->flags & 0xFFU) : 0x01U);
    buf[7] = (uint8_t)(hdr->n_codebooks & 0xFF);

    uint8_t *dst = buf + 8;
    uint64_t bit_pos = 0;
    for (size_t i = 0; i < n_idx; i++) {
        uint32_t val = (uint32_t)codebook_indices[i];
        if (val > 0x3FFU) { free(buf); return TSAC_ERR_PARAM; }
        for (int b = 9; b >= 0; b--) {
            if ((val >> b) & 1U)
                dst[bit_pos >> 3] |= (uint8_t)(1U << (7 - (bit_pos & 7)));
            bit_pos++;
        }
    }

    *out_data = buf;
    *out_size = total_size;
    return TSAC_OK;
}

/* Write official normal-mode FBAZ v1 (14-byte header + range payload + 4-byte BE CRC32) */
int txc_write_normal(const TSCHeader *hdr, int n_frames, int n_streams,
                     const uint8_t *payload, size_t payload_len, uint32_t crc,
                     uint8_t **out_data, size_t *out_size) {
    if (!hdr || !payload || !out_data || !out_size || n_frames <= 0)
        return TSAC_ERR_PARAM;
    if (!valid_frame_count(n_frames, symbols_per_frame(hdr)) ||
        n_streams < 1 || n_streams > UINT16_MAX ||
        payload_len == 0 || payload_len > SIZE_MAX - 18)
        return TSAC_ERR_PARAM;

    size_t total_size = 14 + payload_len + 4;
    uint8_t *buf = (uint8_t *)malloc(total_size);
    if (!buf) return TSAC_ERR_MEMORY;

    buf[0] = 'F'; buf[1] = 'B'; buf[2] = 'A'; buf[3] = 'Z';
    write_be16(buf + 4, 1); /* version = 1 (normal) */
    buf[6] = (uint8_t)(hdr->flags ? (hdr->flags & 0xFFU) : 0x01U);
    buf[7] = (uint8_t)(hdr->n_codebooks & 0xFF);
    write_be32(buf + 8, (uint32_t)n_frames);
    write_be16(buf + 12, (uint16_t)n_streams);
    memcpy(buf + 14, payload, payload_len);
    write_be32(buf + 14 + payload_len, crc);

    *out_data = buf;
    *out_size = total_size;
    return TSAC_OK;
}

int txc_parse_header(const uint8_t *data, size_t data_size,
                     TSCHeader *hdr, int *n_streams_out,
                     uint32_t *crc_out,
                     const uint8_t **payload_out, size_t *payload_len_out) {
    if (!data || !hdr || data_size < 8)
        return TSAC_ERR_FORMAT;
    if (data[0] != 'F' || data[1] != 'B' || data[2] != 'A' || data[3] != 'Z')
        return TSAC_ERR_FORMAT;

    memset(hdr, 0, sizeof(*hdr));
    memcpy(hdr->magic, "FBAZ", 4);
    hdr->version     = read_be16(data + 4);
    hdr->flags       = data[6]; /* bit7=(model_ch-1), bits0..6=n_ch_streams */
    hdr->n_codebooks = data[7];
    hdr->block_len   = 512;
    hdr->sample_rate = 44100;

    unsigned width = symbols_per_frame(hdr);
    if (!width || hdr->version > 1) return TSAC_ERR_FORMAT;

    if (hdr->version == 1) {
        if (data_size <= 18) return TSAC_ERR_FORMAT; /* header + payload + CRC */
        uint32_t n_blocks = read_be32(data + 8);
        uint16_t n_streams = read_be16(data + 12);
        if (!valid_frame_count(n_blocks, width) || n_streams == 0)
            return TSAC_ERR_FORMAT;
        hdr->n_blocks    = n_blocks;
        hdr->data_offset = 14;
        if (n_streams_out)   *n_streams_out   = (int)n_streams;
        if (crc_out)         *crc_out         = read_be32(data + data_size - 4);
        if (payload_out)     *payload_out     = data + 14;
        if (payload_len_out) *payload_len_out = data_size - 18;
    } else {
        hdr->data_offset = 8;
        size_t payload_bytes = data_size - 8;
        /* Only the last byte may contain padding. Do not silently discard
         * partial frames or count an independent channel as another frame. */
        if (payload_bytes > UINT64_MAX / 8) return TSAC_ERR_FORMAT;
        uint64_t bits = (uint64_t)payload_bytes * 8;
        uint64_t frame_bits = (uint64_t)width * 10;
        uint64_t frames = bits / frame_bits;
        if (!valid_frame_count(frames, width) || bits % frame_bits >= 8)
            return TSAC_ERR_FORMAT;
        hdr->n_blocks = (uint32_t)frames;
        if (n_streams_out)   *n_streams_out   = 1;
        if (crc_out)         *crc_out         = 0;
        if (payload_out)     *payload_out     = data + 8;
        if (payload_len_out) *payload_len_out = payload_bytes;
    }
    return TSAC_OK;
}

int txc_read(const uint8_t *data, size_t data_size,
             TSCHeader *hdr,
             int **codebook_indices, int *n_frames) {
    if (!data || !hdr || !codebook_indices || !n_frames)
        return TSAC_ERR_PARAM;

    int ret = txc_parse_header(data, data_size, hdr, NULL, NULL, NULL, NULL);
    if (ret != TSAC_OK) return ret;

    if (hdr->version >= 1) {
        /* Normal mode must be decoded with Transformer in tsac_decompress */
        return TSAC_ERR_CODEC;
    }

    /* Fast mode (version = 0): unpack 10-bit big-endian indices from offset 8 */
    const uint8_t *buf = data + 8;
    size_t exact_indices = (size_t)hdr->n_blocks * symbols_per_frame(hdr);
    int *indices = (int *)calloc(exact_indices, sizeof(int));
    if (!indices) return TSAC_ERR_MEMORY;

    uint64_t bit_pos = 0;
    for (size_t i = 0; i < exact_indices; i++) {
        int val = 0;
        for (int b = 0; b < 10; b++) {
            int bit = (buf[bit_pos >> 3] >> (7 - (bit_pos & 7))) & 1;
            val = (val << 1) | bit;
            bit_pos++;
        }
        indices[i] = val;
    }

    *codebook_indices = indices;
    *n_frames         = (int)hdr->n_blocks;
    return TSAC_OK;
}
