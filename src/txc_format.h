#ifndef TXC_FORMAT_H
#define TXC_FORMAT_H

#include "tsac.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize a TSCHeader with defaults */
void txc_header_init(TSCHeader *hdr, int stereo, int n_codebooks, int sample_rate);

/* Write fast-mode .tsac container (FBAZ v0, 8-byte header + 10-bit BE packed indices).
 * n_frames counts temporal frames; indices are [frame][channel stream][codebook].
 * No CRC is stored in v0. */
int txc_write(const TSCHeader *hdr,
              const int *codebook_indices, int n_frames,
              uint8_t **out_data, size_t *out_size);

/* Write normal-mode .tsac container (FBAZ v1, 14-byte header + range payload + BE CRC32) */
int txc_write_normal(const TSCHeader *hdr, int n_frames, int n_streams,
                     const uint8_t *payload, size_t payload_len, uint32_t crc,
                     uint8_t **out_data, size_t *out_size);

/* Parse header only (works for both v0 fast and v1 normal).
 * For v1 normal: sets hdr->version=1, hdr->n_blocks=n_frames, hdr->data_offset=14,
 * and optionally returns n_streams, expected_crc, payload_ptr, payload_len. */
int txc_parse_header(const uint8_t *data, size_t data_size,
                     TSCHeader *hdr, int *n_streams_out,
                     uint32_t *crc_out,
                     const uint8_t **payload_out, size_t *payload_len_out);

/* Parse v0 to the same [frame][channel stream][codebook] layout as txc_write. */
int txc_read(const uint8_t *data, size_t data_size,
             TSCHeader *hdr,
             int **codebook_indices, int *n_frames);

#ifdef __cplusplus
}
#endif

#endif /* TXC_FORMAT_H */
