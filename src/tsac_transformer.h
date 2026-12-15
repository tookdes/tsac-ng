#ifndef TSAC_TRANSFORMER_H
#define TSAC_TRANSFORMER_H

/*
 * Two-stage hierarchical audiozip Transformer for TSAC normal mode.
 *   Stage 1 (Temporal): 12 layers, d_model=512, n_head=4, d_head=128, d_inner=2048, RoPE, n_ctx=1024
 *   Stage 2 (Codebook): 3 layers,  d_model=512, n_head=4, d_head=128, d_inner=2048, learned wpe[12]
 *   Weights: BF8L (gs=256) linear layers + BF16 norms/biases/rotary + F32 wpe
 *   Dynamic activation quantization: BF16 -> BF8L (gs=256) before every BF8L matmul
 */

#include "dac_model.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TF_MAX_LAYERS     16
#define TF_MAX_CB_LAYERS   8
#define TF_MAX_CB         12
#define TF_VOCAB        1024
#define TF_CB_DIM       1024
#define TF_BF8L_GS       256

typedef struct {
    int8_t *vals;    /* [out_dim * in_dim] row-major */
    float  *scales;  /* [out_dim * n_groups] exact BF16 values stored as float */
    float  *bias;    /* [out_dim] optional (NULL if none), exact BF16 values as float */
    int     out_dim;
    int     in_dim;
    int     n_groups;
} TfLinear;

typedef struct {
    float *g;  /* [d_model] */
    float *b;  /* [d_model] */
} TfLayerNorm;

typedef struct {
    TfLayerNorm ln1;
    TfLinear    c_attn;  /* in=d_model, out=3*d_model */
    TfLinear    c_proj;  /* in=d_model, out=d_model */
    TfLayerNorm ln2;
    TfLinear    c_fc;    /* in=d_model, out=d_inner */
    TfLinear    mlp_proj;/* in=d_inner, out=d_model */
} TfBlock;

typedef struct {
    /* Model hyperparameters parsed from tsac_*.bin JSON header */
    int n_ctx;
    int n_layer;
    int d_model;
    int d_key;
    int n_head;
    int d_inner;
    int vocab_size;
    int n_codebooks;
    int codebook_dim;
    int n_cb_layer;
    int loaded;

    /* Temporal stage weights */
    TfLinear    cb_proj;        /* [1024 -> 512] */
    float      *rotary_embed;   /* [n_ctx * d_key] */
    TfBlock     layers[TF_MAX_LAYERS];
    TfLayerNorm ln_f;

    /* Codebook decoder stage weights */
    TfLinear    cb_dec_proj;    /* [1024 -> 512] */
    float      *cb_dec_wpe;     /* [n_codebooks * d_model] (BF16-rounded) */
    TfBlock     cb_layers[TF_MAX_CB_LAYERS];
    TfLayerNorm cb_ln_f;
    TfLinear    proj_f;         /* [512 -> 1024] */

    /* Precomputed DAC codebook embeddings: [n_cb_embeds][1024 * 1024] stored as BF16 u16 */
    uint16_t   *cb_embeds[TF_MAX_CB];
    int         n_cb_embeds;

    /* KV caches */
    float      *kv_tk;          /* [n_layer * n_ctx * d_model] */
    float      *kv_tv;          /* [n_layer * n_ctx * d_model] */
    float      *kv_ck;          /* [n_cb_layer * n_codebooks * d_model] */
    float      *kv_cv;          /* [n_cb_layer * n_codebooks * d_model] */
    int         t_pos;          /* current frame position in temporal KV cache */

    /* Scratch buffers (reused across steps, zero per-step mallocs) */
    float      *scratch;        /* general float scratch */
    int8_t     *q_buf;          /* [max(d_inner, codebook_dim)] */
    float      *q_scales;       /* [max_groups] */
} TSACTransformer;

/* Per-stream BF16 KV cache state (enables multi-stream parallel decoding/encoding). */
typedef struct {
    uint16_t *kv_tk;  /* [n_layer * n_ctx * d_model] BF16 */
    uint16_t *kv_tv;  /* [n_layer * n_ctx * d_model] BF16 */
    uint16_t *kv_ck;  /* [n_cb_layer * n_codebooks * d_model] BF16 */
    uint16_t *kv_cv;  /* [n_cb_layer * n_codebooks * d_model] BF16 */
    int       t_pos;  /* current frame position in temporal KV cache (0..n_ctx) */
} TfStreamState;

/* Per-thread scratch buffers (read-only shared weights, zero contention). */
typedef struct {
    float  *scratch;
    int8_t *q_buf;
    float  *q_scales;
} TfWorkerScratch;

/* Allocate / reset / free per-stream KV cache and per-worker scratch. */
int  tsac_stream_state_alloc(const TSACTransformer *tf, TfStreamState *st);
void tsac_stream_state_reset(TfStreamState *st);
void tsac_stream_state_free(TfStreamState *st);

int  tsac_worker_scratch_alloc(const TSACTransformer *tf, TfWorkerScratch *ws);
void tsac_worker_scratch_free(TfWorkerScratch *ws);

/* Load audiozip Transformer from tsac_*.bin and build cb_embeds from DAC tensors. */
int  tsac_transformer_load_file(TSACTransformer *tf, const char *trf_path,
                                DACTensor *dac_tensors, int n_dac_tensors);

/* Reset default single-stream temporal KV-cache. */
void tsac_transformer_reset(TSACTransformer *tf);

/* Thread-safe Stage 1 (Temporal Transformer) for one frame into explicit stream state & scratch.
 * pos: KV-cache slot (0..n_ctx-1). prev_syms: [n_cb] or NULL for zero-embedding step. */
void tsac_transformer_step_temporal_ex(const TSACTransformer *tf,
                                       TfStreamState *st, TfWorkerScratch *ws,
                                       int pos, const int *prev_syms, int n_cb,
                                       int force_bf16_tile,
                                       float *h_t_out);

/* Thread-safe Stage 2 (Codebook Decoder) for codebook index cb (0..n_cb-1). */
void tsac_transformer_step_codebook_ex(const TSACTransformer *tf,
                                       TfStreamState *st, TfWorkerScratch *ws,
                                       int cb, const float *h_t,
                                       const float *cb_sum_bf16,
                                       float *probs_out);

/* Convenience single-stream wrappers using tf's internal state. */
void tsac_transformer_step_temporal(TSACTransformer *tf, int frame_idx,
                                    const int *prev_syms, int n_cb,
                                    float *h_t_out);

void tsac_transformer_step_codebook(TSACTransformer *tf, int cb,
                                    const float *h_t, const float *cb_sum_bf16,
                                    float *probs_out);

/* Accumulate cb_embeds[cb][sym] into cb_sum_bf16 (with BF16 RNE rounding). */
void tsac_transformer_accum_cb(const TSACTransformer *tf, int cb, int sym,
                               float *cb_sum_bf16);

/* Free all transformer memory. */
void tsac_transformer_free(TSACTransformer *tf);

/* Normal mode decode & encode entry points (implemented in tsac_normal_decode.c) */
int tsac_normal_decode(const uint8_t *compressed, size_t comp_len,
                       TSACTransformer *tf,
                       int n_frames, int n_cb,
                       int n_streams, int n_ch_streams, int n_threads,
                       uint32_t expected_crc, int check_crc,
                       int **indices_out, int *out_frames);

int tsac_normal_encode(const int *indices, int n_frames, int n_cb,
                       TSACTransformer *tf,
                       uint8_t **payload_out, size_t *payload_len,
                       uint32_t *crc_out);

#ifdef __cplusplus
}
#endif

#endif /* TSAC_TRANSFORMER_H */
