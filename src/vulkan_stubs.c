/* Stub implementations for Vulkan backend when USE_VULKAN is OFF */
#include "tsac_codec.h"
int  tsac_vk_init(void **priv) { (void)priv; return TSAC_ERR_BACKEND; }
int  tsac_vk_encode(void *priv, void *model, const float *pcm, int n_samples, int channels, int n_codebooks, int block_len, int **codebook_indices, int *n_frames)
{ (void)priv;(void)model;(void)pcm;(void)n_samples;(void)channels;(void)n_codebooks;(void)block_len;(void)codebook_indices;(void)n_frames;return TSAC_ERR_BACKEND; }
int  tsac_vk_decode(void *priv, void *model, const int *codebook_indices, int n_frames, int n_codebooks, int block_len, int channels, float *pcm, int n_samples)
{ (void)priv;(void)model;(void)codebook_indices;(void)n_frames;(void)n_codebooks;(void)block_len;(void)channels;(void)pcm;(void)n_samples;return TSAC_ERR_BACKEND; }
void tsac_vk_reset_models(void *priv) { (void)priv; }
void tsac_vk_shutdown(void *priv) { (void)priv; }
int  tsac_vk_normal_plan(void *vk_priv, const void *tf_ptr, int requested_streams, int n_ch_streams, int allow_reduce, int *out_streams)
{ (void)vk_priv;(void)tf_ptr;(void)requested_streams;(void)n_ch_streams;(void)allow_reduce;(void)out_streams;return TSAC_ERR_VK_UNAVAILABLE; }
int  tsac_vk_normal_decode(void *vk_priv, const uint8_t *compressed, size_t comp_len, const void *tf_ptr, int n_frames, int n_cb, int n_streams, int n_ch_streams, uint32_t expected_crc, int check_crc, int **indices_out, int *out_frames)
{ (void)vk_priv;(void)compressed;(void)comp_len;(void)tf_ptr;(void)n_frames;(void)n_cb;(void)n_streams;(void)n_ch_streams;(void)expected_crc;(void)check_crc;(void)indices_out;(void)out_frames;return TSAC_ERR_VK_UNAVAILABLE; }
int  tsac_vk_normal_encode(void *vk_priv, const int *indices, int n_frames, int n_cb, const void *tf_ptr, int n_streams, uint8_t **payload_out, size_t *payload_len, uint32_t *crc_out)
{ (void)vk_priv;(void)indices;(void)n_frames;(void)n_cb;(void)tf_ptr;(void)n_streams;(void)payload_out;(void)payload_len;(void)crc_out;return TSAC_ERR_VK_UNAVAILABLE; }
