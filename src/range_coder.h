#ifndef RANGE_CODER_H
#define RANGE_CODER_H

/*
 * Range coder & binary-tree symbol coder matching official TSAC (arith.c).
 *
 * Exact constants verified against TSAC/tsac.exe:
 *   RC_MIN_VALUE       = 0x0000FF00U
 *   RC_INIT_RANGE      = 0x00FF0000U
 *   RC_INIT_CODE_BYTES = 3
 *   RC_MAX_FREQ        = 32767 (15-bit precision: prob0 in 1..32767)
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RC_MIN_VALUE       0x0000FF00U
#define RC_INIT_RANGE      0x00FF0000U
#define RC_INIT_CODE_BYTES 3
#define RC_MAX_FREQ        32767

typedef struct {
    uint32_t       low;
    uint32_t       range;
    const uint8_t *buf;
    size_t         buf_pos;
    size_t         buf_len;
} RangeCoder;

typedef struct {
    uint32_t  range;
    uint32_t  low;
    uint8_t   cache;
    uint32_t  cache_size;
    uint8_t  *buf;
    size_t    buf_len;
    size_t    buf_cap;
} RangeEncoder;

/* Exact 8-wide AVX2 horizontal float32 sum matching libnc.dll vec_sum_f32 */
float rc_vec_sum_f32(const float *p, size_t n);

/* MPEG-2 CRC32 (poly 0x04C11DB7, non-reflected, init 0xFFFFFFFF, no final XOR) */
uint32_t tsac_crc32(const uint8_t *data, size_t len, uint32_t crc);

/* v1 CRC covers the decoded indices serialized as LE int32, independent of host. */
uint32_t tsac_indices_crc32(const int *indices, size_t count);
int tsac_check_indices_crc32(const int *indices, size_t count, uint32_t expected);

/* ---- Range Decoder ---- */
int  rc_decoder_init(RangeCoder *rc, const uint8_t *buf, size_t len);
int  rc_decoder_direct_bit(RangeCoder *rc);
int  rc_decoder_get_freq(RangeCoder *rc, uint32_t prob0);
int  rc_decode_sym_probs(RangeCoder *rc, const float *probs, int n_syms);
int  rc_decode_cumul(RangeCoder *rc, const uint32_t *cum_freq, int n_syms, uint32_t total);
int  rc_decode_bits(RangeCoder *rc, int n_bits);

static inline size_t rc_remaining(RangeCoder *rc) {
    return (rc->buf_pos < rc->buf_len) ? (rc->buf_len - rc->buf_pos) : 0;
}

/* ---- Range Encoder ---- */
int  rc_encoder_init(RangeEncoder *re, size_t initial_cap);
int  rc_encoder_put_freq(RangeEncoder *re, uint32_t prob0, int bit);
int  rc_encode_sym_probs(RangeEncoder *re, const float *probs, int n_syms, int sym);
int  rc_encoder_flush(RangeEncoder *re);
void rc_encoder_free(RangeEncoder *re);

#ifdef __cplusplus
}
#endif

#endif /* RANGE_CODER_H */
