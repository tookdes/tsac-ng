/*
 * vulkan_trf.inc — Experimental Vulkan Compute Normal-Mode Transformer.
 *
 * Driver floating-point behavior may differ. Only accept verified CRCs.
 * Standard encoding uses CPU entropy; the Vulkan encoder is opt-in.
 * Included at the bottom of vulkan_arch.c to reuse VkBackend, pfn_vk*, and buffer helpers.
 * Runs all B = n_streams * n_ch_streams streams in parallel on the GPU with:
 *   - 100% VRAM-resident BF8L weights, BF16 codebook embeddings, and packed BF16 KV caches
 *   - 1 vkQueueSubmit per temporal step (all 12 layers + barriers)
 *   - 1 vkQueueSubmit per codebook step (all codebook layers + proj_f + softmax + probs copy)
 *   - Exact n_ctx (1024) KV-cache reset + n_ctx/4 (256) frame re-prefill with force_bf16_tile
 */
#include "../tsac_transformer.h"
#include "../range_coder.h"
#include "vulkan_trf_shaders.h"
#include "vk_transformer_plan.h"
#include <inttypes.h>

enum {
    TRF_SH_ACCUM_CB  = 0,
    TRF_SH_LAYERNORM = 1,
    TRF_SH_QUANT     = 2,
    TRF_SH_MM_BF8L   = 3,
    TRF_SH_ROPE_KV   = 4,
    TRF_SH_ATTN      = 5,
    TRF_SH_ELEM      = 6,
    TRF_SH_SOFTMAX   = 7,
    TRF_SH_COUNT     = 8
};

#define TRF_MAX_DISPATCHES 512

typedef struct {
    VkBuf vals;
    VkBuf scales;
    VkBuf bias;
    int   in_dim;
    int   out_dim;
    int   n_groups;
    int   has_bias;
} VkTrfLinear;

typedef struct {
    VkBuf g;
    VkBuf b;
} VkTrfLN;

typedef struct {
    VkTrfLN     ln1;
    VkTrfLinear c_attn;
    VkTrfLinear c_proj;
    VkTrfLN     ln2;
    VkTrfLinear c_fc;
    VkTrfLinear mlp_proj;
} VkTrfBlock;

typedef struct {
    VkDescriptorPool      desc_pool;
    VkDescriptorSetLayout desc_layout;
    VkDescriptorSet       desc_sets[TRF_MAX_DISPATCHES];
    VkPipelineLayout      pipe_layout;
    VkShaderModule        mods[TRF_SH_COUNT];
    VkPipeline            pipes[TRF_SH_COUNT];

    /* Weights in DEVICE_LOCAL VRAM */
    VkBuf       cb_embeds;
    VkBuf       rotary_embed;
    VkBuf       cb_dec_wpe;
    VkTrfLinear cb_proj;
    VkTrfBlock  layers[TF_MAX_LAYERS];
    VkTrfLN     ln_f;
    VkTrfLinear cb_dec_proj;
    VkTrfBlock  cb_layers[TF_MAX_CB_LAYERS];
    VkTrfLN     cb_ln_f;
    VkTrfLinear proj_f;

    /* Per-decode KV caches & activations */
    VkBuf kv_tk, kv_tv;
    VkBuf kv_ck, kv_cv;
    VkBuf buf_x_sum, buf_cb_sum;
    VkBuf buf_x, buf_h, buf_h_t;
    VkBuf buf_qkv, buf_ao, buf_ff;
    VkBuf buf_logits, buf_probs;
    VkBuf buf_q, buf_qs;

    /* Persistent HOST_VISIBLE mapped I/O */
    VkBuf buf_syms_host;
    VkBuf buf_probs_host;

    int   n_layer;
    int   n_cb_layer;
    int   desc_used;
    int   desc_skip_update;
    int   dispatch_err;
    int   desc_baked[3]; /* 0: temporal [0..255], 1: cb0 [256..383], 2: cbN [384..511] */
} VkTrfCtx;

static void vk_trf_destroy_linear(struct VkBackend *b, VkTrfLinear *l) {
    vk_buf_destroy(b, &l->vals);
    vk_buf_destroy(b, &l->scales);
    if (l->has_bias) vk_buf_destroy(b, &l->bias);
    memset(l, 0, sizeof(*l));
}

static void vk_trf_destroy_ln(struct VkBackend *b, VkTrfLN *ln) {
    vk_buf_destroy(b, &ln->g);
    vk_buf_destroy(b, &ln->b);
    memset(ln, 0, sizeof(*ln));
}

static void vk_trf_destroy_block(struct VkBackend *b, VkTrfBlock *blk) {
    vk_trf_destroy_ln(b, &blk->ln1);
    vk_trf_destroy_linear(b, &blk->c_attn);
    vk_trf_destroy_linear(b, &blk->c_proj);
    vk_trf_destroy_ln(b, &blk->ln2);
    vk_trf_destroy_linear(b, &blk->c_fc);
    vk_trf_destroy_linear(b, &blk->mlp_proj);
}

static void vk_trf_destroy(struct VkBackend *b, VkTrfCtx *tc) {
    if (!tc) return;
    vk_buf_destroy(b, &tc->buf_syms_host);
    vk_buf_destroy(b, &tc->buf_probs_host);
    vk_buf_destroy(b, &tc->buf_q);
    vk_buf_destroy(b, &tc->buf_qs);
    vk_buf_destroy(b, &tc->buf_logits);
    vk_buf_destroy(b, &tc->buf_probs);
    vk_buf_destroy(b, &tc->buf_ff);
    vk_buf_destroy(b, &tc->buf_ao);
    vk_buf_destroy(b, &tc->buf_qkv);
    vk_buf_destroy(b, &tc->buf_h_t);
    vk_buf_destroy(b, &tc->buf_h);
    vk_buf_destroy(b, &tc->buf_x);
    vk_buf_destroy(b, &tc->buf_cb_sum);
    vk_buf_destroy(b, &tc->buf_x_sum);
    vk_buf_destroy(b, &tc->kv_cv);
    vk_buf_destroy(b, &tc->kv_ck);
    vk_buf_destroy(b, &tc->kv_tv);
    vk_buf_destroy(b, &tc->kv_tk);

    vk_trf_destroy_linear(b, &tc->proj_f);
    vk_trf_destroy_ln(b, &tc->cb_ln_f);
    for (int l = 0; l < tc->n_cb_layer; l++) vk_trf_destroy_block(b, &tc->cb_layers[l]);
    vk_trf_destroy_linear(b, &tc->cb_dec_proj);
    vk_trf_destroy_ln(b, &tc->ln_f);
    for (int l = 0; l < tc->n_layer; l++) vk_trf_destroy_block(b, &tc->layers[l]);
    vk_trf_destroy_linear(b, &tc->cb_proj);
    vk_buf_destroy(b, &tc->cb_dec_wpe);
    vk_buf_destroy(b, &tc->rotary_embed);
    vk_buf_destroy(b, &tc->cb_embeds);

    for (int i = 0; i < TRF_SH_COUNT; i++) {
        if (tc->pipes[i]) pfn_vkDestroyPipeline(b->device, tc->pipes[i], NULL);
        if (tc->mods[i])  pfn_vkDestroyShaderModule(b->device, tc->mods[i], NULL);
    }
    if (tc->pipe_layout) pfn_vkDestroyPipelineLayout(b->device, tc->pipe_layout, NULL);
    if (tc->desc_pool)   pfn_vkDestroyDescriptorPool(b->device, tc->desc_pool, NULL);
    if (tc->desc_layout) pfn_vkDestroyDescriptorSetLayout(b->device, tc->desc_layout, NULL);
    memset(tc, 0, sizeof(*tc));
}

static int vk_trf_upload_linear(struct VkBackend *b, const TfLinear *src, VkTrfLinear *dst) {
    memset(dst, 0, sizeof(*dst));
    if (!src || src->in_dim <= 0 || (src->in_dim % 4) != 0 || src->out_dim <= 0 || src->n_groups <= 0)
        return -1;
    dst->in_dim   = src->in_dim;
    dst->out_dim  = src->out_dim;
    dst->n_groups = src->n_groups;
    dst->has_bias = src->bias ? 1 : 0;

    /* Transpose w_vals [out_dim, in_dim/4] -> [in_dim/4, out_dim] (uint32 words)
     * and w_scales [out_dim, n_groups] -> [n_groups, out_dim] for 100% coalesced GPU reads. */
    int out_d = src->out_dim;
    int kw    = src->in_dim / 4;
    int ng    = src->n_groups;
    size_t vals_sz   = (size_t)out_d * (size_t)src->in_dim;
    size_t scales_sz = (size_t)out_d * (size_t)ng * sizeof(float);

    uint32_t *vals_t = (uint32_t *)malloc(vals_sz);
    float *scales_t  = (float *)malloc(scales_sz);
    if (!vals_t || !scales_t) {
        free(vals_t);
        free(scales_t);
        return -1;
    }
    const uint32_t *src_w = (const uint32_t *)src->vals;
    for (int o = 0; o < out_d; o++) {
        const uint32_t *row = src_w + (size_t)o * kw;
        for (int k = 0; k < kw; k++) {
            vals_t[(size_t)k * out_d + o] = row[k];
        }
        const float *srow = src->scales + (size_t)o * ng;
        for (int g = 0; g < ng; g++) {
            scales_t[(size_t)g * out_d + o] = srow[g];
        }
    }

    int rc = 0;
    if (vk_upload_device_buf(b, vals_t, vals_sz, &dst->vals) != 0) rc = -1;
    if (rc == 0 && vk_upload_device_buf(b, scales_t, scales_sz, &dst->scales) != 0) rc = -1;
    free(vals_t);
    free(scales_t);
    if (rc != 0) return -1;

    if (src->bias) {
        if (vk_upload_device_buf(b, src->bias, (size_t)out_d * sizeof(float), &dst->bias) != 0)
            return -1;
    }
    return 0;
}

static int vk_trf_upload_ln(struct VkBackend *b, const TfLayerNorm *src, int d, VkTrfLN *dst) {
    memset(dst, 0, sizeof(*dst));
    if (vk_upload_device_buf(b, src->g, (size_t)d * sizeof(float), &dst->g) != 0) return -1;
    if (vk_upload_device_buf(b, src->b, (size_t)d * sizeof(float), &dst->b) != 0) return -1;
    return 0;
}

static int vk_trf_upload_block(struct VkBackend *b, const TfBlock *src, int d, VkTrfBlock *dst) {
    if (vk_trf_upload_ln(b, &src->ln1, d, &dst->ln1) != 0) return -1;
    if (vk_trf_upload_linear(b, &src->c_attn, &dst->c_attn) != 0) return -1;
    if (vk_trf_upload_linear(b, &src->c_proj, &dst->c_proj) != 0) return -1;
    if (vk_trf_upload_ln(b, &src->ln2, d, &dst->ln2) != 0) return -1;
    if (vk_trf_upload_linear(b, &src->c_fc, &dst->c_fc) != 0) return -1;
    if (vk_trf_upload_linear(b, &src->mlp_proj, &dst->mlp_proj) != 0) return -1;
    return 0;
}

static int vk_trf_create_pipelines(struct VkBackend *b, VkTrfCtx *tc) {
    VkDescriptorSetLayoutBinding bindings[VK_TRF_STORAGE_BINDINGS];
    for (int i = 0; i < VK_TRF_STORAGE_BINDINGS; i++) {
        memset(&bindings[i], 0, sizeof(bindings[i]));
        bindings[i].binding         = (uint32_t)i;
        bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = VK_TRF_STORAGE_BINDINGS;
    dslci.pBindings    = bindings;
    if (pfn_vkCreateDescriptorSetLayout(b->device, &dslci, NULL, &tc->desc_layout) != VK_SUCCESS)
        return -1;

    VkDescriptorPoolSize pool_sz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_TRF_STORAGE_BINDINGS * TRF_MAX_DISPATCHES};
    VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets       = TRF_MAX_DISPATCHES;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes    = &pool_sz;
    if (pfn_vkCreateDescriptorPool(b->device, &dpci, NULL, &tc->desc_pool) != VK_SUCCESS)
        return -1;

    VkDescriptorSetLayout layouts[TRF_MAX_DISPATCHES];
    for (int i = 0; i < TRF_MAX_DISPATCHES; i++) layouts[i] = tc->desc_layout;
    VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool     = tc->desc_pool;
    dsai.descriptorSetCount = TRF_MAX_DISPATCHES;
    dsai.pSetLayouts        = layouts;
    if (pfn_vkAllocateDescriptorSets(b->device, &dsai, tc->desc_sets) != VK_SUCCESS)
        return -1;

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
    VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount         = 1;
    plci.pSetLayouts            = &tc->desc_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pcr;
    if (pfn_vkCreatePipelineLayout(b->device, &plci, NULL, &tc->pipe_layout) != VK_SUCCESS)
        return -1;

    const uint8_t *spv_ptrs[TRF_SH_COUNT] = {
        spv_trf_accum_cb, spv_trf_layernorm, spv_trf_quant_bf8l, spv_trf_mm_bf8l,
        spv_trf_rope_kv,  spv_trf_attn,      spv_trf_elem,       spv_trf_softmax
    };
    const size_t spv_lens[TRF_SH_COUNT] = {
        spv_trf_accum_cb_len, spv_trf_layernorm_len, spv_trf_quant_bf8l_len, spv_trf_mm_bf8l_len,
        spv_trf_rope_kv_len,  spv_trf_attn_len,      spv_trf_elem_len,       spv_trf_softmax_len
    };

    for (int i = 0; i < TRF_SH_COUNT; i++) {
        VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv_lens[i];
        smci.pCode    = (const uint32_t *)spv_ptrs[i];
        if (pfn_vkCreateShaderModule(b->device, &smci, NULL, &tc->mods[i]) != VK_SUCCESS)
            return -1;

        VkComputePipelineCreateInfo cpci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = tc->mods[i];
        cpci.stage.pName  = "main";
        cpci.layout       = tc->pipe_layout;
        if (pfn_vkCreateComputePipelines(b->device, VK_NULL_HANDLE, 1, &cpci, NULL, &tc->pipes[i]) != VK_SUCCESS)
            return -1;
    }
    return 0;
}

static void vk_trf_barrier(struct VkBackend *b) {
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    pfn_vkCmdPipelineBarrier(b->cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
}

static void vk_trf_dispatch(struct VkBackend *b, VkTrfCtx *tc, int sh_idx,
                            const VkBuf *b0, const VkBuf *b1, const VkBuf *b2,
                            const VkBuf *b3, const VkBuf *b4, const VkBuf *b5,
                            const void *pc_data, uint32_t pc_size,
                            uint32_t gx, uint32_t gy, uint32_t gz) {
    if (tc->desc_used >= TRF_MAX_DISPATCHES) {
        tc->dispatch_err = 1;
        return;
    }
    VkDescriptorSet ds = tc->desc_sets[tc->desc_used++];
    if (!tc->desc_skip_update) {
        const VkBuf *bufs[VK_TRF_STORAGE_BINDINGS] = {
            b0 ? b0 : &b->dummy, b1 ? b1 : &b->dummy, b2 ? b2 : &b->dummy,
            b3 ? b3 : &b->dummy, b4 ? b4 : &b->dummy, b5 ? b5 : &b->dummy
        };
        VkDescriptorBufferInfo dbis[VK_TRF_STORAGE_BINDINGS];
        VkWriteDescriptorSet writes[VK_TRF_STORAGE_BINDINGS];
        for (int i = 0; i < VK_TRF_STORAGE_BINDINGS; i++) {
            dbis[i].buffer = bufs[i]->buf;
            dbis[i].offset = 0;
            dbis[i].range  = VK_WHOLE_SIZE;
            memset(&writes[i], 0, sizeof(writes[i]));
            writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet          = ds;
            writes[i].dstBinding      = (uint32_t)i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo     = &dbis[i];
        }
        pfn_vkUpdateDescriptorSets(b->device, VK_TRF_STORAGE_BINDINGS, writes, 0, NULL);
    }
    pfn_vkCmdBindPipeline(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tc->pipes[sh_idx]);
    pfn_vkCmdBindDescriptorSets(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tc->pipe_layout,
                                0, 1, &ds, 0, NULL);
    pfn_vkCmdPushConstants(b->cmd, tc->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc_data);
    pfn_vkCmdDispatch(b->cmd, gx, gy, gz);
    vk_trf_barrier(b);
}

static void vk_trf_cmd_mm(struct VkBackend *b, VkTrfCtx *tc,
                          const VkTrfLinear *lin, const VkBuf *x_in, const VkBuf *y_out, int B) {
    int32_t pc_q[2] = {B, lin->n_groups};
    vk_trf_dispatch(b, tc, TRF_SH_QUANT,
                    x_in, &tc->buf_q, &tc->buf_qs, NULL, NULL, NULL,
                    pc_q, sizeof(pc_q), (uint32_t)(B * lin->n_groups), 1, 1);

    int32_t pc_m[4] = {B, lin->out_dim, lin->n_groups, lin->has_bias};
    const VkBuf *bias_buf = lin->has_bias ? &lin->bias : &b->dummy;
    vk_trf_dispatch(b, tc, TRF_SH_MM_BF8L,
                    &lin->vals, &lin->scales, bias_buf, &tc->buf_q, &tc->buf_qs, y_out,
                    pc_m, sizeof(pc_m), (uint32_t)((lin->out_dim + 63) / 64), (uint32_t)((B + 7) / 8), 1);
}

static void vk_trf_cmd_block(struct VkBackend *b, VkTrfCtx *tc,
                             const VkTrfBlock *blk, const VkBuf *x_io,
                             const VkBuf *k_cache, const VkBuf *v_cache,
                             int B, int dm, int n_head, int d_head, int d_inner,
                             int pos, int max_seq, int layer_idx,
                             int use_rope, int force_bf16_tile) {
    /* ln1 -> h */
    int32_t pc_ln[2] = {B, dm};
    vk_trf_dispatch(b, tc, TRF_SH_LAYERNORM,
                    x_io, &blk->ln1.g, &blk->ln1.b, &tc->buf_h, NULL, NULL,
                    pc_ln, sizeof(pc_ln), (uint32_t)B, 1, 1);

    /* c_attn: h -> qkv */
    vk_trf_cmd_mm(b, tc, &blk->c_attn, &tc->buf_h, &tc->buf_qkv, B);

    /* rope + KV store */
    int32_t pc_rk[7] = {B, dm, d_head, pos, max_seq, layer_idx, use_rope};
    uint32_t n_pairs = (uint32_t)(B * (dm / 2));
    vk_trf_dispatch(b, tc, TRF_SH_ROPE_KV,
                    &tc->buf_qkv, &tc->rotary_embed, k_cache, v_cache, NULL, NULL,
                    pc_rk, sizeof(pc_rk), (n_pairs + 255u) / 256u, 1, 1);

    /* attention: qkv + K/V -> ao */
    int32_t pc_at[8] = {B, dm, n_head, d_head, pos + 1, max_seq, layer_idx, force_bf16_tile};
    vk_trf_dispatch(b, tc, TRF_SH_ATTN,
                    &tc->buf_qkv, k_cache, v_cache, &tc->buf_ao, NULL, NULL,
                    pc_at, sizeof(pc_at), (uint32_t)n_head, (uint32_t)B, 1);

    /* c_proj: ao -> h */
    vk_trf_cmd_mm(b, tc, &blk->c_proj, &tc->buf_ao, &tc->buf_h, B);

    /* x = bf16_rne(x + h) */
    int32_t pc_add[4] = {1, B * dm, dm, 0};
    vk_trf_dispatch(b, tc, TRF_SH_ELEM,
                    x_io, &tc->buf_h, NULL, NULL, NULL, NULL,
                    pc_add, sizeof(pc_add), (uint32_t)((B * dm + 255) / 256), 1, 1);

    /* ln2 -> h */
    vk_trf_dispatch(b, tc, TRF_SH_LAYERNORM,
                    x_io, &blk->ln2.g, &blk->ln2.b, &tc->buf_h, NULL, NULL,
                    pc_ln, sizeof(pc_ln), (uint32_t)B, 1, 1);

    /* c_fc: h -> ff */
    vk_trf_cmd_mm(b, tc, &blk->c_fc, &tc->buf_h, &tc->buf_ff, B);

    /* gelu(ff) */
    int32_t pc_gelu[4] = {0, B * d_inner, d_inner, 0};
    vk_trf_dispatch(b, tc, TRF_SH_ELEM,
                    &tc->buf_ff, NULL, NULL, NULL, NULL, NULL,
                    pc_gelu, sizeof(pc_gelu), (uint32_t)((B * d_inner + 255) / 256), 1, 1);

    /* mlp_proj: ff -> h */
    vk_trf_cmd_mm(b, tc, &blk->mlp_proj, &tc->buf_ff, &tc->buf_h, B);

    /* x = bf16_rne(x + h) */
    vk_trf_dispatch(b, tc, TRF_SH_ELEM,
                    x_io, &tc->buf_h, NULL, NULL, NULL, NULL,
                    pc_add, sizeof(pc_add), (uint32_t)((B * dm + 255) / 256), 1, 1);
}

static int vk_trf_run_temporal_step(struct VkBackend *b, VkTrfCtx *tc,
                                    const TSACTransformer *tf, int B, int n_cb,
                                    int pos, int force_bf16_tile) {
    int dm = tf->d_model;
    int dim = tf->codebook_dim;

    if (pfn_vkResetCommandBuffer(b->cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (pfn_vkBeginCommandBuffer(b->cmd, &bi) != VK_SUCCESS) return -1;
    tc->desc_used = 0;
    tc->dispatch_err = 0;
    tc->desc_skip_update = tc->desc_baked[0];

    /* 1. Accumulate prev_syms embeddings -> buf_x_sum */
    int32_t pc_acc[6] = {B, dim, n_cb, 0, n_cb, 1};
    vk_trf_dispatch(b, tc, TRF_SH_ACCUM_CB,
                    &tc->cb_embeds, &tc->buf_syms_host, &tc->buf_x_sum, NULL, NULL, NULL,
                    pc_acc, sizeof(pc_acc), (uint32_t)((B * dim + 255) / 256), 1, 1);

    /* 2. cb_proj: buf_x_sum -> buf_x */
    vk_trf_cmd_mm(b, tc, &tc->cb_proj, &tc->buf_x_sum, &tc->buf_x, B);

    /* 3. 12 Temporal Transformer blocks */
    for (int l = 0; l < tf->n_layer; l++) {
        vk_trf_cmd_block(b, tc, &tc->layers[l], &tc->buf_x, &tc->kv_tk, &tc->kv_tv,
                         B, dm, tf->n_head, tf->d_key, tf->d_inner,
                         pos, tf->n_ctx, l, 1, force_bf16_tile);
    }

    /* 4. Final ln_f -> buf_h_t */
    int32_t pc_ln[2] = {B, dm};
    vk_trf_dispatch(b, tc, TRF_SH_LAYERNORM,
                    &tc->buf_x, &tc->ln_f.g, &tc->ln_f.b, &tc->buf_h_t, NULL, NULL,
                    pc_ln, sizeof(pc_ln), (uint32_t)B, 1, 1);

    if (tc->dispatch_err) return -1;
    tc->desc_baked[0] = 1;
    if (pfn_vkEndCommandBuffer(b->cmd) != VK_SUCCESS) return -1;
    return vk_submit_and_wait(b);
}

static int vk_trf_run_codebook_step(struct VkBackend *b, VkTrfCtx *tc,
                                    const TSACTransformer *tf, int B, int cb) {
    int dm  = tf->d_model;
    int dim = tf->codebook_dim;
    int voc = tf->vocab_size;

    if (pfn_vkResetCommandBuffer(b->cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (pfn_vkBeginCommandBuffer(b->cmd, &bi) != VK_SUCCESS) return -1;
    int slot = (cb == 0) ? 1 : 2;
    tc->desc_used = (cb == 0) ? 256 : 384;
    tc->dispatch_err = 0;
    tc->desc_skip_update = tc->desc_baked[slot];

    if (cb == 0) {
        VkBufferCopy cp = {0, 0, (VkDeviceSize)((size_t)B * dm * sizeof(float))};
        pfn_vkCmdCopyBuffer(b->cmd, tc->buf_h_t.buf, tc->buf_x.buf, 1, &cp);
        vk_trf_barrier(b);
    } else {
        /* Accumulate decoded sym from cb-1 into buf_cb_sum */
        int32_t pc_acc[6] = {B, dim, 1, cb - 1, 1, (cb == 1) ? 1 : 0};
        vk_trf_dispatch(b, tc, TRF_SH_ACCUM_CB,
                        &tc->cb_embeds, &tc->buf_syms_host, &tc->buf_cb_sum, NULL, NULL, NULL,
                        pc_acc, sizeof(pc_acc), (uint32_t)((B * dim + 255) / 256), 1, 1);

        /* cb_dec_proj: buf_cb_sum -> buf_x */
        vk_trf_cmd_mm(b, tc, &tc->cb_dec_proj, &tc->buf_cb_sum, &tc->buf_x, B);
    }

    /* Add codebook positional embedding wpe[cb] */
    int32_t pc_wpe[4] = {2, B * dm, dm, cb};
    vk_trf_dispatch(b, tc, TRF_SH_ELEM,
                    &tc->buf_x, &tc->cb_dec_wpe, NULL, NULL, NULL, NULL,
                    pc_wpe, sizeof(pc_wpe), (uint32_t)((B * dm + 255) / 256), 1, 1);

    /* Codebook Transformer blocks */
    for (int l = 0; l < tf->n_cb_layer; l++) {
        vk_trf_cmd_block(b, tc, &tc->cb_layers[l], &tc->buf_x, &tc->kv_ck, &tc->kv_cv,
                         B, dm, tf->n_head, tf->d_key, tf->d_inner,
                         cb, tf->n_codebooks, l, 0, 0);
    }

    /* cb_ln_f -> buf_h */
    int32_t pc_ln[2] = {B, dm};
    vk_trf_dispatch(b, tc, TRF_SH_LAYERNORM,
                    &tc->buf_x, &tc->cb_ln_f.g, &tc->cb_ln_f.b, &tc->buf_h, NULL, NULL,
                    pc_ln, sizeof(pc_ln), (uint32_t)B, 1, 1);

    /* proj_f: buf_h -> buf_logits */
    vk_trf_cmd_mm(b, tc, &tc->proj_f, &tc->buf_h, &tc->buf_logits, B);

    /* softmax: buf_logits -> buf_probs */
    int32_t pc_sm[2] = {B, voc};
    vk_trf_dispatch(b, tc, TRF_SH_SOFTMAX,
                    &tc->buf_logits, &tc->buf_probs, NULL, NULL, NULL, NULL,
                    pc_sm, sizeof(pc_sm), (uint32_t)B, 1, 1);

    /* Copy probs to persistent HOST_VISIBLE mapped buffer */
    VkBufferCopy cp = {0, 0, (VkDeviceSize)((size_t)B * voc * sizeof(float))};
    pfn_vkCmdCopyBuffer(b->cmd, tc->buf_probs.buf, tc->buf_probs_host.buf, 1, &cp);
    VkMemoryBarrier hmb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    hmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    hmb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    pfn_vkCmdPipelineBarrier(b->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &hmb, 0, NULL, 0, NULL);

    if (tc->dispatch_err) return -1;
    tc->desc_baked[slot] = 1;
    if (pfn_vkEndCommandBuffer(b->cmd) != VK_SUCCESS) return -1;
    return vk_submit_and_wait(b);
}

int tsac_vk_normal_plan(void *vk_priv, const void *tf_ptr,
                         int requested_streams, int n_ch_streams,
                         int allow_reduce, int *out_streams) {
    const struct VkBackend *b = (const struct VkBackend *)vk_priv;
    const TSACTransformer *tf = (const TSACTransformer *)tf_ptr;
    if (!out_streams) return TSAC_ERR_PARAM;
    *out_streams = 0;
    if (!b || !b->initialized || !tf || !tf->loaded ||
        requested_streams < 1 || requested_streams > UINT16_MAX ||
        n_ch_streams < 1 || n_ch_streams > 127)
        return TSAC_ERR_PARAM;
    if (tf->n_ctx != 1024 || tf->d_model != 512 || tf->d_inner != 2048 ||
        tf->codebook_dim != TF_CB_DIM || tf->vocab_size != TF_VOCAB ||
        (tf->d_key != 64 && tf->d_key != 128) ||
        tf->n_layer < 1 || tf->n_layer > TF_MAX_LAYERS ||
        tf->n_cb_layer < 1 || tf->n_cb_layer > TF_MAX_CB_LAYERS ||
        tf->n_cb_embeds < 1 || tf->n_cb_embeds > TF_MAX_CB ||
        tf->n_codebooks < 1 || tf->n_codebooks > TF_MAX_CB)
        return TSAC_ERR_VK_UNAVAILABLE;

    VkTrfPlanLimits limits = {
        b->limits.maxStorageBufferRange,
        b->limits.maxPerStageDescriptorStorageBuffers,
        b->limits.maxDescriptorSetStorageBuffers,
        b->limits.maxPerStageResources,
    };
    /* For this supported geometry, the embeddings are the largest shared
     * binding and a temporal BF16 K or V buffer is the largest per-lane one. */
    uint64_t shared = (uint64_t)tf->n_cb_embeds * TF_VOCAB *
                      tf->codebook_dim * sizeof(uint16_t);
    uint64_t per_lane = (uint64_t)tf->n_layer * tf->n_ctx *
                        tf->d_model * sizeof(uint16_t);
    int streams = vk_trf_plan_streams(&limits, shared, per_lane,
                                     requested_streams, n_ch_streams, allow_reduce);
    if (!streams) {
        fprintf(stderr, "[vk] Transformer device cannot fit %d stream(s) x %d channel(s) "
                        "(storage range %" PRIu32 " bytes; storage bindings per stage/set "
                        "%" PRIu32 "/%" PRIu32 ", stage resources %" PRIu32 ")\n",
                requested_streams, n_ch_streams, limits.max_storage_buffer_range,
                limits.max_per_stage_storage_buffers, limits.max_set_storage_buffers,
                limits.max_per_stage_resources);
        return TSAC_ERR_VK_UNAVAILABLE;
    }
    *out_streams = streams;
    return TSAC_OK;
}

static int vk_trf_init_ctx(struct VkBackend *b, VkTrfCtx *tc,
                           const TSACTransformer *tf, int B, int n_cb) {
    memset(tc, 0, sizeof(*tc));
    if (tf->n_layer <= 0 || tf->n_layer > TF_MAX_LAYERS ||
        tf->n_cb_layer <= 0 || tf->n_cb_layer > TF_MAX_CB_LAYERS)
        return -1;
    if (4 + tf->n_layer * 15 > 256 || 8 + tf->n_cb_layer * 15 > 128)
        return -1;
    if ((uint64_t)tf->n_layer * (uint64_t)B * (uint64_t)tf->n_ctx * (uint64_t)(tf->d_model / 2) > UINT32_MAX)
        return -1;
    tc->n_layer    = tf->n_layer;
    tc->n_cb_layer = tf->n_cb_layer;

    if (vk_trf_create_pipelines(b, tc) != 0) return -1;

    /* Upload packed BF16 cb_embeds into single contiguous DEVICE_LOCAL buffer */
    {
        size_t one_cb_bytes = (size_t)1024 * (size_t)tf->codebook_dim * sizeof(uint16_t);
        size_t total_emb_bytes = (size_t)tf->n_cb_embeds * one_cb_bytes;
        uint8_t *tmp = (uint8_t *)malloc(total_emb_bytes);
        if (!tmp) return -1;
        for (int cb = 0; cb < tf->n_cb_embeds; cb++) {
            memcpy(tmp + (size_t)cb * one_cb_bytes, tf->cb_embeds[cb], one_cb_bytes);
        }
        int up_ok = vk_upload_device_buf(b, tmp, total_emb_bytes, &tc->cb_embeds);
        free(tmp);
        if (up_ok != 0) return -1;
    }

    if (vk_upload_device_buf(b, tf->rotary_embed,
                             (size_t)tf->n_ctx * tf->d_key * sizeof(float), &tc->rotary_embed) != 0)
        return -1;
    if (vk_upload_device_buf(b, tf->cb_dec_wpe,
                             (size_t)tf->n_codebooks * tf->d_model * sizeof(float), &tc->cb_dec_wpe) != 0)
        return -1;

    if (vk_trf_upload_linear(b, &tf->cb_proj, &tc->cb_proj) != 0) return -1;
    for (int l = 0; l < tf->n_layer; l++) {
        if (vk_trf_upload_block(b, &tf->layers[l], tf->d_model, &tc->layers[l]) != 0) return -1;
    }
    if (vk_trf_upload_ln(b, &tf->ln_f, tf->d_model, &tc->ln_f) != 0) return -1;
    if (vk_trf_upload_linear(b, &tf->cb_dec_proj, &tc->cb_dec_proj) != 0) return -1;
    for (int l = 0; l < tf->n_cb_layer; l++) {
        if (vk_trf_upload_block(b, &tf->cb_layers[l], tf->d_model, &tc->cb_layers[l]) != 0) return -1;
    }
    if (vk_trf_upload_ln(b, &tf->cb_ln_f, tf->d_model, &tc->cb_ln_f) != 0) return -1;
    if (vk_trf_upload_linear(b, &tf->proj_f, &tc->proj_f) != 0) return -1;

    /* Allocate DEVICE_LOCAL KV caches & activations */
    VkBufferUsageFlags dev_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    size_t tk_bytes = (size_t)tf->n_layer * B * tf->n_ctx * tf->d_model * sizeof(uint16_t);
    size_t ck_bytes = (size_t)tf->n_cb_layer * B * tf->n_codebooks * tf->d_model * sizeof(uint16_t);
    if (vk_buf_create(b, tk_bytes, dev_usage, dev_mem, 0, &tc->kv_tk) != 0) return -1;
    if (vk_buf_create(b, tk_bytes, dev_usage, dev_mem, 0, &tc->kv_tv) != 0) return -1;
    if (vk_buf_create(b, ck_bytes, dev_usage, dev_mem, 0, &tc->kv_ck) != 0) return -1;
    if (vk_buf_create(b, ck_bytes, dev_usage, dev_mem, 0, &tc->kv_cv) != 0) return -1;

    int max_in = tf->d_inner > tf->codebook_dim ? tf->d_inner : tf->codebook_dim;
    if (tf->d_model > max_in) max_in = tf->d_model;

    if (vk_buf_create(b, (size_t)B * tf->codebook_dim * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_x_sum) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * tf->codebook_dim * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_cb_sum) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * tf->d_model * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_x) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * tf->d_model * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_h) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * tf->d_model * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_h_t) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * tf->d_model * 3 * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_qkv) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * tf->d_model * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_ao) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * tf->d_inner * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_ff) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * tf->vocab_size * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_logits) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * tf->vocab_size * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_probs) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * max_in, dev_usage, dev_mem, 0, &tc->buf_q) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * (max_in / TF_BF8L_GS + 4) * sizeof(float), dev_usage, dev_mem, 0, &tc->buf_qs) != 0) return -1;

    VkMemoryPropertyFlags host_mem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags readback_mem = host_mem | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if (vk_buf_create(b, (size_t)B * n_cb * sizeof(int32_t),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      host_mem, 1, &tc->buf_syms_host) != 0) return -1;
    if (vk_buf_create(b, (size_t)B * tf->vocab_size * sizeof(float),
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      readback_mem, 1, &tc->buf_probs_host) != 0) return -1;
    return 0;
}

int tsac_vk_normal_decode(void *vk_priv,
                          const uint8_t *compressed, size_t comp_len,
                          const void *tf_ptr,
                          int n_frames, int n_cb,
                          int n_streams, int n_ch_streams,
                          uint32_t expected_crc, int check_crc,
                          int **indices_out, int *out_frames) {
    struct VkBackend *b = (struct VkBackend *)vk_priv;
    const TSACTransformer *tf = (const TSACTransformer *)tf_ptr;
    if (!b || !b->initialized || !compressed || !tf || !tf->loaded || !indices_out || !out_frames)
        return TSAC_ERR_PARAM;
    *indices_out = NULL;
    *out_frames = 0;
    if (n_frames <= 0 || n_cb <= 0 || n_cb > tf->n_codebooks ||
        n_cb > tf->n_cb_embeds || n_cb > TF_MAX_CB)
        return TSAC_ERR_PARAM;
    if (n_streams < 1) n_streams = 1;
    if (n_ch_streams < 1) n_ch_streams = 1;
    if (n_streams > n_frames) n_streams = n_frames; /* trailing streams would be empty */
    if (n_ch_streams > 127 || n_streams > UINT16_MAX ||
        (size_t)n_frames > SIZE_MAX / sizeof(int) / n_cb / n_ch_streams)
        return TSAC_ERR_FORMAT;
    int planned_streams;
    int ret = tsac_vk_normal_plan(vk_priv, tf, n_streams, n_ch_streams, 0, &planned_streams);
    if (ret != TSAC_OK) return ret;
    int B = planned_streams * n_ch_streams;

    fprintf(stderr, "[vk_trf_dec] frames=%d cb=%d streams=%d ch_streams=%d B=%d\n",
            n_frames, n_cb, n_streams, n_ch_streams, B);

    VkTrfCtx tc;
    if (vk_trf_init_ctx(b, &tc, tf, B, n_cb) != 0) goto vk_fail;

    size_t total_idx = (size_t)n_frames * n_ch_streams * n_cb;
    int *all_idx = (int *)calloc(total_idx, sizeof(int));
    if (!all_idx) goto vk_fail;

    RangeCoder rc;
    ret = rc_decoder_init(&rc, compressed, comp_len);
    if (ret != TSAC_OK) {
        free(all_idx);
        vk_trf_destroy(b, &tc);
        return ret;
    }

    int q_len   = n_frames / n_streams;
    int rem_len = n_frames % n_streams;
    int max_len = q_len + (rem_len != 0 ? 1 : 0);
    int prefill_len = tf->n_ctx / 4;
    int t_pos = 0;
    int last_pct = -1;
    int decode_err = TSAC_OK;

    int32_t *syms_io  = (int32_t *)tc.buf_syms_host.mapped;
    const float *probs_io = (const float *)tc.buf_probs_host.mapped;

    for (int t = 0; t < max_len; t++) {
        if (t_pos >= tf->n_ctx) {
            /* Exact official 0x22c0: reset KV pos and re-prefill last n_ctx/4 frames */
            t_pos = 0;
            for (int k = 0; k < prefill_len; k++) {
                int prev_t = t - prefill_len + k;
                for (int s = 0; s < n_streams; s++) {
                    int start_s = s * q_len + (s < rem_len ? s : rem_len);
                    int len_s   = q_len + (s < rem_len ? 1 : 0);
                    for (int ch = 0; ch < n_ch_streams; ch++) {
                        int bi = s * n_ch_streams + ch;
                        if (prev_t >= 0 && prev_t < len_s) {
                            const int *src = all_idx + ((size_t)(start_s + prev_t) * n_ch_streams + ch) * n_cb;
                            memcpy(syms_io + (size_t)bi * n_cb, src, (size_t)n_cb * sizeof(int32_t));
                        } else {
                            memset(syms_io + (size_t)bi * n_cb, 0, (size_t)n_cb * sizeof(int32_t));
                        }
                    }
                }
                if (vk_trf_run_temporal_step(b, &tc, tf, B, n_cb, k, prefill_len > 64) != 0) {
                    decode_err = TSAC_ERR_BACKEND;
                    break;
                }
                t_pos = k + 1;
            }
            if (decode_err != TSAC_OK) break;
        } else {
            int prev_t = t - 1;
            for (int s = 0; s < n_streams; s++) {
                int start_s = s * q_len + (s < rem_len ? s : rem_len);
                int len_s   = q_len + (s < rem_len ? 1 : 0);
                for (int ch = 0; ch < n_ch_streams; ch++) {
                    int bi = s * n_ch_streams + ch;
                    if (prev_t >= 0 && prev_t < len_s) {
                        const int *src = all_idx + ((size_t)(start_s + prev_t) * n_ch_streams + ch) * n_cb;
                        memcpy(syms_io + (size_t)bi * n_cb, src, (size_t)n_cb * sizeof(int32_t));
                    } else {
                        memset(syms_io + (size_t)bi * n_cb, 0, (size_t)n_cb * sizeof(int32_t));
                    }
                }
            }
            if (vk_trf_run_temporal_step(b, &tc, tf, B, n_cb, t_pos, 0) != 0) {
                decode_err = TSAC_ERR_BACKEND;
                break;
            }
            t_pos++;
        }

        for (int cb = 0; cb < n_cb; cb++) {
            if (vk_trf_run_codebook_step(b, &tc, tf, B, cb) != 0) {
                decode_err = TSAC_ERR_BACKEND;
                break;
            }

            for (int s = 0; s < n_streams; s++) {
                int len_s = q_len + (s < rem_len ? 1 : 0);
                if (t >= len_s) {
                    for (int ch = 0; ch < n_ch_streams; ch++)
                        syms_io[s * n_ch_streams + ch] = 0;
                    continue;
                }
                int start_s = s * q_len + (s < rem_len ? s : rem_len);
                int fr = start_s + t;
                for (int ch = 0; ch < n_ch_streams; ch++) {
                    int bi = s * n_ch_streams + ch;
                    int sym = rc_decode_sym_probs(&rc, probs_io + (size_t)bi * tf->vocab_size, tf->vocab_size);
                    if (sym < 0 || sym >= tf->vocab_size) {
                        decode_err = TSAC_ERR_CODEC;
                        break;
                    }
                    all_idx[((size_t)fr * n_ch_streams + ch) * n_cb + cb] = sym;
                    syms_io[bi] = sym;
                }
                if (decode_err != TSAC_OK) break;
            }
            if (decode_err != TSAC_OK) break;
        }
        if (decode_err != TSAC_OK) break;

        if (max_len >= 100) {
            int pct = (int)(((long long)(t + 1) * 100) / max_len);
            if (pct != last_pct) {
                fprintf(stderr, " %3d%%\r", pct);
                fflush(stderr);
                last_pct = pct;
            }
        }
    }
    if (max_len >= 100) fprintf(stderr, "\n");

    vk_trf_destroy(b, &tc);

    if (decode_err != TSAC_OK) {
        free(all_idx);
        return decode_err;
    }

    if (check_crc && tsac_check_indices_crc32(all_idx, total_idx, expected_crc) != TSAC_OK) {
        free(all_idx);
        return TSAC_ERR_CRC;
    }

    *indices_out = all_idx;
    *out_frames  = n_frames;
    return TSAC_OK;

vk_fail:
    vk_trf_destroy(b, &tc);
    return TSAC_ERR_BACKEND;
}

int tsac_vk_normal_encode(void *vk_priv,
                          const int *indices, int n_frames, int n_cb,
                          const void *tf_ptr, int n_streams,
                          uint8_t **payload_out, size_t *payload_len,
                          uint32_t *crc_out) {
    struct VkBackend *b = (struct VkBackend *)vk_priv;
    const TSACTransformer *tf = (const TSACTransformer *)tf_ptr;
    if (!b || !b->initialized || !indices || !tf || !tf->loaded || !payload_out || !payload_len || !crc_out)
        return TSAC_ERR_PARAM;
    if (n_frames <= 0 || n_cb <= 0 || n_cb > tf->n_codebooks ||
        n_cb > tf->n_cb_embeds || n_cb > TF_MAX_CB)
        return TSAC_ERR_PARAM;
    if (n_streams < 1) n_streams = 1;
    if (n_streams > n_frames) n_streams = n_frames;
    int B;
    /* The caller records n_streams in the header. Never change it here. */
    int ret = tsac_vk_normal_plan(vk_priv, tf, n_streams, 1, 0, &B);
    if (ret != TSAC_OK) return ret;

    fprintf(stderr, "[vk_trf_enc] frames=%d cb=%d streams=%d B=%d\n",
            n_frames, n_cb, n_streams, B);

    VkTrfCtx tc;
    if (vk_trf_init_ctx(b, &tc, tf, B, n_cb) != 0) {
        vk_trf_destroy(b, &tc);
        return TSAC_ERR_BACKEND;
    }

    RangeEncoder re;
    ret = rc_encoder_init(&re, (size_t)n_frames * n_cb + 256);
    if (ret != TSAC_OK) {
        vk_trf_destroy(b, &tc);
        return ret;
    }

    int q_len   = n_frames / n_streams;
    int rem_len = n_frames % n_streams;
    int max_len = q_len + (rem_len != 0 ? 1 : 0);
    int prefill_len = tf->n_ctx / 4;
    int t_pos = 0;
    int last_pct = -1;
    int encode_err = TSAC_OK;

    int32_t *syms_io      = (int32_t *)tc.buf_syms_host.mapped;
    const float *probs_io = (const float *)tc.buf_probs_host.mapped;

    for (int t = 0; t < max_len; t++) {
        if (t_pos >= tf->n_ctx) {
            t_pos = 0;
            for (int k = 0; k < prefill_len; k++) {
                int prev_t = t - prefill_len + k;
                for (int s = 0; s < n_streams; s++) {
                    int start_s = s * q_len + (s < rem_len ? s : rem_len);
                    int len_s   = q_len + (s < rem_len ? 1 : 0);
                    if (prev_t >= 0 && prev_t < len_s) {
                        const int *src = indices + (size_t)(start_s + prev_t) * n_cb;
                        memcpy(syms_io + (size_t)s * n_cb, src, (size_t)n_cb * sizeof(int32_t));
                    } else {
                        memset(syms_io + (size_t)s * n_cb, 0, (size_t)n_cb * sizeof(int32_t));
                    }
                }
                if (vk_trf_run_temporal_step(b, &tc, tf, B, n_cb, k, prefill_len > 64) != 0) {
                    encode_err = TSAC_ERR_BACKEND;
                    break;
                }
                t_pos = k + 1;
            }
            if (encode_err != TSAC_OK) break;
        } else {
            int prev_t = t - 1;
            for (int s = 0; s < n_streams; s++) {
                int start_s = s * q_len + (s < rem_len ? s : rem_len);
                int len_s   = q_len + (s < rem_len ? 1 : 0);
                if (prev_t >= 0 && prev_t < len_s) {
                    const int *src = indices + (size_t)(start_s + prev_t) * n_cb;
                    memcpy(syms_io + (size_t)s * n_cb, src, (size_t)n_cb * sizeof(int32_t));
                } else {
                    memset(syms_io + (size_t)s * n_cb, 0, (size_t)n_cb * sizeof(int32_t));
                }
            }
            if (vk_trf_run_temporal_step(b, &tc, tf, B, n_cb, t_pos, 0) != 0) {
                encode_err = TSAC_ERR_BACKEND;
                break;
            }
            t_pos++;
        }

        for (int cb = 0; cb < n_cb; cb++) {
            if (vk_trf_run_codebook_step(b, &tc, tf, B, cb) != 0) {
                encode_err = TSAC_ERR_BACKEND;
                break;
            }

            for (int s = 0; s < n_streams; s++) {
                int len_s = q_len + (s < rem_len ? 1 : 0);
                if (t >= len_s) {
                    syms_io[s] = 0;
                    continue;
                }
                int start_s = s * q_len + (s < rem_len ? s : rem_len);
                int fr = start_s + t;
                int sym = indices[(size_t)fr * n_cb + cb];
                ret = rc_encode_sym_probs(&re, probs_io + (size_t)s * tf->vocab_size, tf->vocab_size, sym);
                if (ret != TSAC_OK) {
                    encode_err = ret;
                    break;
                }
                syms_io[s] = sym;
            }
            if (encode_err != TSAC_OK) break;
        }
        if (encode_err != TSAC_OK) break;

        if (max_len >= 100) {
            int pct = (int)(((long long)(t + 1) * 100) / max_len);
            if (pct != last_pct) {
                fprintf(stderr, " %3d%%\r", pct);
                fflush(stderr);
                last_pct = pct;
            }
        }
    }
    if (max_len >= 100) fprintf(stderr, "\n");

    vk_trf_destroy(b, &tc);

    if (encode_err == TSAC_OK) {
        encode_err = rc_encoder_flush(&re);
    }
    if (encode_err != TSAC_OK) {
        rc_encoder_free(&re);
        return encode_err;
    }

    *crc_out = tsac_indices_crc32(indices, (size_t)n_frames * n_cb);
    *payload_out = re.buf;
    *payload_len = re.buf_len;
    return TSAC_OK;
}
