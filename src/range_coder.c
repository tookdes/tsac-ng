/*
 * range_coder.c — Exact TSAC range coder (decoder + encoder) and binary-tree symbol coder.
 * Conformance vectors in tests/test_codec.c pin the sum order, CRC and encoded bytes.
 */
#include "range_coder.h"
#include "tsac.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* Allow only the association below. Reordered sums can change one range
 * split and therefore all subsequent decoded symbols. */
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "TSAC entropy coding requires precise floating-point semantics"
#endif

/* Exact balanced binary-tree float32 sum matching libnc.dll vec_sum_f32 @ 0x3a3c0 / 0x25c10 */
static inline float sum8_tree(const float *p) {
    float a01 = p[0] + p[1], a23 = p[2] + p[3];
    float a45 = p[4] + p[5], a67 = p[6] + p[7];
    return (a01 + a23) + (a45 + a67);
}

static inline float sum64_tree(const float *p, size_t n) {
    float g[8];
    for (int j = 0; j < 8; j++) {
        size_t off = (size_t)j * 8;
        if (off + 8 <= n) {
            g[j] = sum8_tree(p + off);
        } else if (off < n) {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (size_t k = 0; off + k < n; k++) tmp[k] = p[off + k];
            g[j] = sum8_tree(tmp);
        } else {
            g[j] = 0.0f;
        }
    }
    return sum8_tree(g);
}

float rc_vec_sum_f32(const float *p, size_t n) {
    if (n == 0) return 0.0f;
    if (n <= 8) {
        float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (size_t i = 0; i < n; i++) tmp[i] = p[i];
        return sum8_tree(tmp);
    }
    float stack[64];
    int max_lvl = 0;
    size_t blk_idx = 0;
    for (size_t pos = 0; pos < n; pos += 64, blk_idx++) {
        size_t rem = n - pos;
        float s = sum64_tree(p + pos, rem > 64 ? 64 : rem);
        int lvl = 0;
        size_t t = blk_idx;
        while (t & 1U) {
            s += stack[lvl];
            stack[lvl] = 0.0f;
            lvl++;
            t >>= 1;
        }
        stack[lvl] = s;
        if (lvl + 1 > max_lvl) max_lvl = lvl + 1;
    }
    float total = stack[0];
    for (int i = 1; i < max_lvl; i++) total += stack[i];
    return total;
}

/* MPEG-2 CRC32 (poly 0x04C11DB7, non-reflected, init 0xFFFFFFFF, no final XOR) */
/* Immutable nibble table: independent codec contexts can start concurrently. */
static const uint32_t crc4[16] = {
    0x00000000U, 0x04C11DB7U, 0x09823B6EU, 0x0D4326D9U,
    0x130476DCU, 0x17C56B6BU, 0x1A864DB2U, 0x1E475005U,
    0x2608EDB8U, 0x22C9F00FU, 0x2F8AD6D6U, 0x2B4BCB61U,
    0x350C9B64U, 0x31CD86D3U, 0x3C8EA00AU, 0x384FBDBDU
};

uint32_t tsac_crc32(const uint8_t *data, size_t len, uint32_t crc) {
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i] << 24;
        crc = (crc << 4) ^ crc4[crc >> 28];
        crc = (crc << 4) ^ crc4[crc >> 28];
    }
    return crc;
}

uint32_t tsac_indices_crc32(const int *indices, size_t count) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < count; ++i) {
        uint32_t v = (uint32_t)indices[i];
        uint8_t bytes[4] = {(uint8_t)v, (uint8_t)(v >> 8),
                            (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
        crc = tsac_crc32(bytes, sizeof(bytes), crc);
    }
    return crc;
}

int tsac_check_indices_crc32(const int *indices, size_t count, uint32_t expected) {
    uint32_t actual = tsac_indices_crc32(indices, count);
    if (actual == expected) return TSAC_OK;
    fprintf(stderr, "tsac-ng: normal-mode CRC32 mismatch "
                    "(computed=0x%08x expected=0x%08x)\n", actual, expected);
    return TSAC_ERR_CRC;
}

/* ======================== Range Decoder ======================== */

int rc_decoder_init(RangeCoder *rc, const uint8_t *buf, size_t len) {
    if (!rc || !buf) return TSAC_ERR_PARAM;
    /* An arithmetic decoder may need implicit zero lookahead at the end;
     * callers verify the decoded symbols with the mandatory v1 CRC. */
    rc->buf     = buf;
    rc->buf_len = len;
    rc->buf_pos = 0;
    rc->low     = 0;
    rc->range   = RC_INIT_RANGE;

    for (int i = 0; i < RC_INIT_CODE_BYTES; i++) {
        uint8_t b = (rc->buf_pos < rc->buf_len) ? rc->buf[rc->buf_pos++] : 0;
        rc->low = (rc->low << 8) | b;
    }
    return TSAC_OK;
}

static inline void rc_dec_renorm(RangeCoder *rc) {
    while (rc->range <= RC_MIN_VALUE) {
        rc->range <<= 8;
        uint8_t b = (rc->buf_pos < rc->buf_len) ? rc->buf[rc->buf_pos++] : 0;
        rc->low = (rc->low << 8) | b;
    }
}

int rc_decoder_get_freq(RangeCoder *rc, uint32_t prob0) {
    uint32_t r0 = (uint32_t)(((uint64_t)rc->range * prob0) >> 15);
    int bit;
    if (rc->low >= r0) {
        bit = 1;
        rc->low   -= r0;
        rc->range -= r0;
    } else {
        bit = 0;
        rc->range = r0;
    }
    rc_dec_renorm(rc);
    return bit;
}

int rc_decoder_direct_bit(RangeCoder *rc) {
    uint32_t r0 = rc->range >> 1;
    int bit;
    if (rc->low >= r0) {
        bit = 1;
        rc->low   -= r0;
        rc->range -= r0;
    } else {
        bit = 0;
        rc->range = r0;
    }
    rc_dec_renorm(rc);
    return bit;
}

/* Keep encoder and decoder decisions identical, even when a rounded BF16
 * subtree has no residual mass. Never pass NaN/infinity to lrintf. */
static int split_freq(float p0, float total) {
    if (!(total > 0.0f) || !(p0 > 0.0f)) return 1;
    if (p0 >= total) return RC_MAX_FREQ;
    int freq = (int)lrintf((p0 * 32768.0f) / total);
    if (freq > RC_MAX_FREQ) return RC_MAX_FREQ;
    return freq < 1 ? 1 : freq;
}

/* Binary-tree symbol decoder matching tsac.exe @ 0x2c9c0 */
int rc_decode_sym_probs(RangeCoder *rc, const float *probs, int n_syms) {
    if (!rc || !probs || n_syms <= 0) return -1;
    int pos = 0;
    int len = n_syms;
    float total = 1.0f;
    while (len > 1) {
        int half = len >> 1;
        float p0 = rc_vec_sum_f32(probs + pos, (size_t)half);
        int freq = split_freq(p0, total);
        int bit = rc_decoder_get_freq(rc, (uint32_t)freq);
        if (bit) {
            total -= p0;
            pos   += half;
            len   -= half;
        } else {
            total = p0;
            len   = half;
        }
    }
    return pos;
}

int rc_decode_cumul(RangeCoder *rc, const uint32_t *cum_freq, int n_syms, uint32_t total) {
    if (!rc || !cum_freq || n_syms <= 0 || total == 0) return -1;
    int lo = 0, hi = n_syms;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        uint32_t span = cum_freq[hi] - cum_freq[lo];
        uint32_t left = cum_freq[mid] - cum_freq[lo];
        uint32_t freq = span ? (uint32_t)(((uint64_t)left * 32768U + (span >> 1)) / span) : 16384U;
        if (freq > RC_MAX_FREQ) freq = RC_MAX_FREQ;
        if (freq < 1) freq = 1;
        if (rc_decoder_get_freq(rc, freq)) lo = mid;
        else hi = mid;
    }
    return lo;
}

int rc_decode_bits(RangeCoder *rc, int n_bits) {
    int v = 0;
    for (int i = 0; i < n_bits; i++)
        v = (v << 1) | rc_decoder_direct_bit(rc);
    return v;
}

/* ======================== Range Encoder ======================== */

static int re_push_byte(RangeEncoder *re, uint8_t b) {
    if (re->buf_len >= re->buf_cap) {
        size_t new_cap = re->buf_cap ? (re->buf_cap * 2) : 4096;
        uint8_t *nb = (uint8_t *)realloc(re->buf, new_cap);
        if (!nb) return TSAC_ERR_MEMORY;
        re->buf     = nb;
        re->buf_cap = new_cap;
    }
    re->buf[re->buf_len++] = b;
    return TSAC_OK;
}

static int re_put_byte_with_carry(RangeEncoder *re, int c) {
    if (c == 0xFF) {
        re->cache_size++;
        return TSAC_OK;
    }
    if (re->cache_size > 0) {
        int carry = c >> 8;
        int ret = re_push_byte(re, (uint8_t)(re->cache + carry));
        if (ret != TSAC_OK) return ret;
        uint8_t fill = (uint8_t)((carry - 1) & 0xFF);
        for (uint32_t i = 1; i < re->cache_size; i++) {
            ret = re_push_byte(re, fill);
            if (ret != TSAC_OK) return ret;
        }
    }
    re->cache      = (uint8_t)(c & 0xFF);
    re->cache_size = 1;
    return TSAC_OK;
}

int rc_encoder_init(RangeEncoder *re, size_t initial_cap) {
    if (!re) return TSAC_ERR_PARAM;
    memset(re, 0, sizeof(*re));
    re->range      = RC_INIT_RANGE;
    re->low        = 0;
    re->cache      = 0xFF;
    re->cache_size = 0;
    if (initial_cap > 0) {
        re->buf = (uint8_t *)malloc(initial_cap);
        if (!re->buf) return TSAC_ERR_MEMORY;
        re->buf_cap = initial_cap;
    }
    return TSAC_OK;
}

int rc_encoder_put_freq(RangeEncoder *re, uint32_t prob0, int bit) {
    uint32_t r0 = (uint32_t)(((uint64_t)re->range * prob0) >> 15);
    if (bit) {
        re->low   += r0;
        re->range -= r0;
    } else {
        re->range = r0;
    }
    while (re->range <= RC_MIN_VALUE) {
        int c = (int)(re->low >> 16);
        int ret = re_put_byte_with_carry(re, c);
        if (ret != TSAC_OK) return ret;
        re->low   = (re->low << 8) & 0xFFFF00U;
        re->range <<= 8;
    }
    return TSAC_OK;
}

/* Binary-tree symbol encoder matching tsac.exe @ 0x2c8d0 */
int rc_encode_sym_probs(RangeEncoder *re, const float *probs, int n_syms, int sym) {
    if (!re || !probs || n_syms <= 0 || sym < 0 || sym >= n_syms)
        return TSAC_ERR_PARAM;
    int pos = 0;
    int len = n_syms;
    float total = 1.0f;
    while (len > 1) {
        int half = len >> 1;
        float p0 = rc_vec_sum_f32(probs + pos, (size_t)half);
        int freq = split_freq(p0, total);
        int bit = (sym >= pos + half) ? 1 : 0;
        int ret = rc_encoder_put_freq(re, (uint32_t)freq, bit);
        if (ret != TSAC_OK) return ret;
        if (bit) {
            total -= p0;
            pos   += half;
            len   -= half;
        } else {
            total = p0;
            len   = half;
        }
    }
    return TSAC_OK;
}

int rc_encoder_flush(RangeEncoder *re) {
    if (!re) return TSAC_ERR_PARAM;
    /* Emit remaining 3 bytes of low + 1 flush byte so decoder's 3-byte lookahead is valid */
    for (int i = 0; i < 4; i++) {
        int c = (int)(re->low >> 16);
        int ret = re_put_byte_with_carry(re, c);
        if (ret != TSAC_OK) return ret;
        re->low = (re->low << 8) & 0xFFFF00U;
    }
    /* Push final cached byte */
    if (re->cache_size > 0) {
        int ret = re_push_byte(re, re->cache);
        if (ret != TSAC_OK) return ret;
        for (uint32_t i = 1; i < re->cache_size; i++) {
            ret = re_push_byte(re, 0xFF);
            if (ret != TSAC_OK) return ret;
        }
        re->cache_size = 0;
    }
    return TSAC_OK;
}

void rc_encoder_free(RangeEncoder *re) {
    if (!re) return;
    free(re->buf);
    memset(re, 0, sizeof(*re));
}
