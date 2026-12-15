/* tsac_codec.h — Public API for TSAC neural audio codec. */
#ifndef TSAC_CODEC_H
#define TSAC_CODEC_H

#include "tsac.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Backend-specific init/shutdown */
int tsac_cuda_init(void **priv);
int tsac_cuda_encode(void *priv, void *model,
                     const float *pcm, int n_samples, int channels,
                     int n_codebooks, int block_len,
                     int **codebook_indices, int *n_frames);
int tsac_cuda_decode(void *priv, void *model,
                     const int *codebook_indices, int n_frames,
                     int n_codebooks, int block_len, int channels,
                     float *pcm, int n_samples);
void tsac_cuda_shutdown(void *priv);

int tsac_hip_init(void **priv);
int tsac_hip_encode(void *priv, void *model,
                    const float *pcm, int n_samples, int channels,
                    int n_codebooks, int block_len,
                    int **codebook_indices, int *n_frames);
int tsac_hip_decode(void *priv, void *model,
                    const int *codebook_indices, int n_frames,
                    int n_codebooks, int block_len, int channels,
                    float *pcm, int n_samples);
void tsac_hip_shutdown(void *priv);

/* Vulkan backend */
int  tsac_vk_init(void **priv);
int  tsac_vk_encode(void *priv, void *model,
                     const float *pcm, int n_samples, int channels,
                     int n_codebooks, int block_len,
                     int **codebook_indices, int *n_frames);
int  tsac_vk_decode(void *priv, void *model,
                     const int *codebook_indices, int n_frames,
                     int n_codebooks, int block_len, int channels,
                     float *pcm, int n_samples);
/* Release cached GPU weights and borrowed tensor pointers before replacing a DAC. */
void tsac_vk_reset_models(void *priv);
void tsac_vk_shutdown(void *priv);
/* Check capacity before recording commands. Only an encoder may choose fewer streams. */
int  tsac_vk_normal_plan(void *vk_priv, const void *tf_ptr,
                         int requested_streams, int n_ch_streams,
                         int allow_reduce, int *out_streams);
int  tsac_vk_normal_decode(void *vk_priv,
                           const uint8_t *compressed, size_t comp_len,
                           const void *tf_ptr,
                           int n_frames, int n_cb,
                           int n_streams, int n_ch_streams,
                           uint32_t expected_crc, int check_crc,
                           int **indices_out, int *out_frames);
int  tsac_vk_normal_encode(void *vk_priv,
                           const int *indices, int n_frames, int n_cb,
                           const void *tf_ptr, int n_streams,
                           uint8_t **payload_out, size_t *payload_len,
                           uint32_t *crc_out);

/* LLVM JIT backend (experimental) */
int  tsac_llvm_init(void **priv);
int  tsac_llvm_encode(void *priv, void *model,
                       const float *pcm, int n_samples, int channels,
                       int n_codebooks, int block_len,
                       int **codebook_indices, int *n_frames);
int  tsac_llvm_decode(void *priv, void *model,
                       const int *codebook_indices, int n_frames,
                       int n_codebooks, int block_len, int channels,
                       float *pcm, int n_samples);
void tsac_llvm_shutdown(void *priv);

#ifdef __cplusplus
}
#endif

#endif /* TSAC_CODEC_H */
