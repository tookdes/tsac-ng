/* Small, model-free conformance checks. Do not use assert: release tests matter. */
#include "txc_format.h"
#include "range_coder.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "test_codec:%d: %s\n", __LINE__, #expr); return 1; \
} } while (0)

static int fast_roundtrip(int stereo, int streams, int frames, int cb) {
    TSCHeader h, parsed;
    txc_header_init(&h, stereo, cb, 44100);
    h.flags = (stereo ? 0x80U : 0U) | (unsigned)streams;

    size_t count = (size_t)frames * streams * cb;
    int *src = (int *)malloc(count * sizeof(int));
    CHECK(src);
    for (size_t i = 0; i < count; i++) src[i] = (int)((i * 981U + 641U) & 1023U);

    uint8_t *data = NULL;
    size_t len = 0;
    CHECK(txc_write(&h, src, frames, &data, &len) == TSAC_OK);
    CHECK(len == 8 + (count * 10 + 7) / 8);
    CHECK(data[6] == h.flags && data[7] == cb);
    CHECK(txc_parse_header(data, len, &parsed, NULL, NULL, NULL, NULL) == TSAC_OK);
    CHECK(parsed.n_blocks == (unsigned)frames && parsed.flags == h.flags);

    int *dst = NULL, actual_frames = 0;
    CHECK(txc_read(data, len, &parsed, &dst, &actual_frames) == TSAC_OK);
    CHECK(actual_frames == frames && parsed.n_blocks == (unsigned)frames);
    CHECK(!memcmp(src, dst, count * sizeof(int)));
    free(src);
    tsac_free_buffer(data);
    tsac_free_buffer(dst);
    return 0;
}

static int entropy(void) {
    /* This exact reduction differs by one ULP with reassociation on GCC 14. */
    static const int powers[8] = {-15,-29,-24,-28,-11,-4,-18,-9};
    float x[8];
    for (int i = 0; i < 8; i++) x[i] = ldexpf(1.0f, powers[i]);
    float sum = rc_vec_sum_f32(x, 8);
    uint32_t bits;
    memcpy(&bits, &sum, sizeof(bits));
    CHECK(bits == 0x3d851209U);
    CHECK(tsac_crc32((const uint8_t *)"123456789", 9, 0xFFFFFFFFU) == 0x0376E6E7U);
    static const int ids[] = {0, 1, 1023, 512, 77};
    CHECK(tsac_indices_crc32(ids, 5) == 0xDFE4E813U);

    /* Pin bytes as well as the round trip: self-decode alone does not prove
     * that two independently built encoders would agree. */
    static const int syms[] = {0,1,15,9,11,15,2,2,5,11};
    static const uint8_t reference[] = {0,0x0a,0x10,0xe3,0x8e,0x24,0x04,0x37,0};
    float p[16];
    for (int i = 0; i < 16; ++i) p[i] = (float)(i + 1) / 136.0f;
    RangeEncoder enc;
    CHECK(rc_encoder_init(&enc, 4) == TSAC_OK);
    for (size_t i = 0; i < sizeof(syms)/sizeof(*syms); ++i)
        CHECK(rc_encode_sym_probs(&enc, p, 16, syms[i]) == TSAC_OK);
    CHECK(rc_encoder_flush(&enc) == TSAC_OK);
    CHECK(enc.buf_len == sizeof(reference) && !memcmp(enc.buf, reference, sizeof(reference)));
    rc_encoder_free(&enc);

    RangeCoder dec;
    CHECK(rc_decoder_init(&dec, reference, sizeof(reference)) == TSAC_OK);
    for (size_t i = 0; i < sizeof(syms)/sizeof(*syms); ++i)
        CHECK(rc_decode_sym_probs(&dec, p, 16) == syms[i]);
    return 0;
}

int main(void) {
    CHECK(entropy() == 0);
    const int lengths[] = {1,2,3,4,5,7,13,17,420};
    for (int stereo = 0; stereo <= 1; ++stereo)
        for (int cb = 1; cb <= (stereo ? 12 : 9); ++cb)
            for (size_t i = 0; i < sizeof(lengths)/sizeof(*lengths); ++i)
                CHECK(fast_roundtrip(stereo, 1, lengths[i], cb) == 0);

    /* Two independent mono channel streams, not joint stereo. */
    CHECK(fast_roundtrip(0, 2, 8, 9) == 0);
    CHECK(fast_roundtrip(0, 3, 5, 3) == 0);
    puts("TSAC range/CRC vectors and 191 v0 frame-layout checks passed");
    return 0;
}
