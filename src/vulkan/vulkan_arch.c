/*
 * vulkan_arch.c — Vulkan Compute backend for tsac-ng (P1.1 + P2).
 *
 * Features:
 *   - Runtime dynamic loading of the Vulkan loader (Windows, Linux, macOS)
 *     with zero link-time SDK dependency.
 *   - Complete DAC decode and encode compute graphs on GPU (conv1d, convt1d, snake, add).
 *   - P2 VRAM residency: persistent DEVICE_LOCAL weight & alpha caches (VkDecCache / VkEncCache)
 *     uploaded once per model and reused across all batches and calls.
 *   - P2 zero-copy residual ping-pong activation buffers (3 reusable DEVICE_LOCAL buffers)
 *     and persistent HOST_VISIBLE staging buffer.
 *   - P2 GPU scheduling: 32-frame batching with single-command-buffer graph recording
 *     (~71 compute dispatches + memory barriers submitted in 1 vkQueueSubmit per batch).
 */
#ifndef _WIN32
#define _GNU_SOURCE
#include <dlfcn.h>
#else
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "../../include/tsac.h"
#include "../tsac_codec.h"
#include "../dac_model.h"
#include "vulkan_shaders.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <vulkan/vulkan.h>

extern float *dequant_weights(const DACTensor *weight_v, const DACTensor *weight_g,
                              const DACTensor *bias,
                              int *out_Ci, int *out_K, int *out_Co,
                              int *is_conv_transpose);

enum {
    SH_CONV1D  = 0,
    SH_CONVT1D = 1,
    SH_SNAKE   = 2,
    SH_ADD     = 3,
    SH_COUNT   = 4
};

#define MAX_BATCH_DISPATCHES 128
#define VK_DEC_BATCH 256
#define VK_DEC_PAD   10
#define VK_ENC_BATCH 256
#define VK_ENC_PAD   6

typedef struct {
    int32_t T_in, T_out, K, Ci, Co, stride, dilation, pad, has_bias;
} PCConv1d;

typedef struct {
    int32_t Ti, To, K, Ci, Co, stride, pad, has_bias;
} PCConvT1d;

typedef struct {
    int32_t n, C, T;
} PCSnake;

typedef struct {
    int32_t n;
} PCAdd;

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    size_t         size;
    void          *mapped;
} VkBuf;

typedef struct {
    VkBuf w;
    VkBuf b;
    int   has_bias;
    int   Ci, K, Co;
} VkConvLayer;

typedef struct {
    VkBuf a0; int a0_C;
    VkConvLayer c1;
    VkBuf a2; int a2_C;
    VkConvLayer c3;
} VkResUnit;

typedef struct {
    VkBuf       a0; int a0_C;
    VkConvLayer up;
    int         stride;
    int         target_C;
    VkResUnit   ru[3];
} VkDecBlock;

typedef struct {
    VkResUnit   ru[3];
    VkBuf       a3; int a3_C;
    VkConvLayer down;
    int         stride;
} VkEncBlock;

typedef struct {
    float *out_proj_w;
    const float *out_proj_b;
    float *lut; /* precomputed [vocab][1024] = out_proj(cb[v]) */
    int op_Ci, op_Co;
    const float *cb_data;
    int emb_dim, vocab;
} VkRvqDecLayer;

typedef struct {
    float *in_proj_w;
    const float *in_proj_b;
    int ip_Ci, ip_Co;
    float *out_proj_w;
    const float *out_proj_b;
    int op_Ci, op_Co;
    const float *cb_data;
    float *cb_norm;
    int emb_dim, vocab;
} VkRvqEncLayer;

typedef struct {
    const DACModel *model;
    VkRvqDecLayer   rvq[12];
    VkConvLayer     m0;
    VkDecBlock      blk[4];
    VkBuf           m5_a; int m5_C;
    VkConvLayer     m6;
    int             total_upscale;
    int             valid;
} VkDecCache;

typedef struct {
    const DACModel *model;
    VkConvLayer     e0;
    VkEncBlock      blk[4];
    VkBuf           e5_a; int e5_C;
    VkConvLayer     e6;
    VkRvqEncLayer   rvq[12];
    int             valid;
} VkEncCache;

struct VkBackend {
#ifdef _WIN32
    HMODULE lib;
#else
    void   *lib;
#endif
    VkInstance               instance;
    VkPhysicalDevice         phys_dev;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkPhysicalDeviceLimits   limits;
    VkDevice                 device;
    VkQueue                  queue;
    VkCommandPool            pool;
    VkCommandBuffer          cmd;
    VkFence                  fence;
    VkDescriptorPool         desc_pool;
    VkDescriptorSetLayout    desc_layout;
    VkDescriptorSet          desc_sets[MAX_BATCH_DISPATCHES];
    VkPipelineLayout         pipe_layout;
    VkPipeline               pipelines[SH_COUNT];
    VkShaderModule           shader_modules[SH_COUNT];

    /* Persistent reusable buffers (P2 VRAM residency) */
    VkBuf dummy;
    VkBuf staging;
    VkBuf act[3];

    /* Cached model weights in DEVICE_LOCAL VRAM */
    VkDecCache dec_cache;
    VkEncCache enc_cache;

    int initialized;
};

/* ================================================================ */
/*  Dynamic Vulkan Function Table                                   */
/* ================================================================ */

#define VK_FUNC(name) static PFN_##name pfn_##name
#ifdef __APPLE__
VK_FUNC(vkEnumerateInstanceExtensionProperties);
VK_FUNC(vkEnumerateDeviceExtensionProperties);
#endif
VK_FUNC(vkCreateInstance); VK_FUNC(vkDestroyInstance);
VK_FUNC(vkEnumeratePhysicalDevices); VK_FUNC(vkGetPhysicalDeviceProperties);
VK_FUNC(vkGetPhysicalDeviceMemoryProperties);
VK_FUNC(vkGetPhysicalDeviceQueueFamilyProperties);
VK_FUNC(vkCreateDevice); VK_FUNC(vkDestroyDevice); VK_FUNC(vkGetDeviceQueue);
VK_FUNC(vkCreateCommandPool); VK_FUNC(vkDestroyCommandPool);
VK_FUNC(vkAllocateCommandBuffers); VK_FUNC(vkFreeCommandBuffers);
VK_FUNC(vkResetCommandBuffer);
VK_FUNC(vkCreateFence); VK_FUNC(vkDestroyFence);
VK_FUNC(vkWaitForFences); VK_FUNC(vkResetFences);
VK_FUNC(vkBeginCommandBuffer); VK_FUNC(vkEndCommandBuffer); VK_FUNC(vkQueueSubmit);
VK_FUNC(vkCreateDescriptorPool); VK_FUNC(vkDestroyDescriptorPool);
VK_FUNC(vkCreateShaderModule); VK_FUNC(vkDestroyShaderModule);
VK_FUNC(vkCreatePipelineLayout); VK_FUNC(vkDestroyPipelineLayout);
VK_FUNC(vkCreateComputePipelines); VK_FUNC(vkDestroyPipeline);
VK_FUNC(vkCreateDescriptorSetLayout); VK_FUNC(vkDestroyDescriptorSetLayout);
VK_FUNC(vkAllocateDescriptorSets); VK_FUNC(vkUpdateDescriptorSets);
VK_FUNC(vkCmdBindPipeline); VK_FUNC(vkCmdBindDescriptorSets);
VK_FUNC(vkCmdPushConstants); VK_FUNC(vkCmdDispatch);
VK_FUNC(vkCmdPipelineBarrier); VK_FUNC(vkCmdCopyBuffer);
VK_FUNC(vkCreateBuffer); VK_FUNC(vkDestroyBuffer);
VK_FUNC(vkGetBufferMemoryRequirements); VK_FUNC(vkAllocateMemory);
VK_FUNC(vkFreeMemory); VK_FUNC(vkBindBufferMemory);
VK_FUNC(vkMapMemory); VK_FUNC(vkUnmapMemory);
#undef VK_FUNC

#ifdef _WIN32
#define VK_SYM(lib, name) GetProcAddress((lib), (name))
#else
#define VK_SYM(lib, name) dlsym((lib), (name))
#endif

#define LOAD(name) do { \
    pfn_##name = (PFN_##name)VK_SYM(b->lib, #name); \
    if (!pfn_##name) { fprintf(stderr, "[vk] missing symbol: " #name "\n"); goto fail; } \
} while (0)

/* ================================================================ */
/*  Memory & Buffer Helpers                                         */
/* ================================================================ */

static uint32_t find_mem_type(const struct VkBackend *b, uint32_t type_bits,
                              VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < b->mem_props.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (b->mem_props.memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    return UINT32_MAX;
}

static void vk_buf_destroy(struct VkBackend *b, VkBuf *buf) {
    if (!buf) return;
    if (buf->mapped && buf->mem) {
        pfn_vkUnmapMemory(b->device, buf->mem);
        buf->mapped = NULL;
    }
    if (buf->buf) {
        pfn_vkDestroyBuffer(b->device, buf->buf, NULL);
        buf->buf = VK_NULL_HANDLE;
    }
    if (buf->mem) {
        pfn_vkFreeMemory(b->device, buf->mem, NULL);
        buf->mem = VK_NULL_HANDLE;
    }
    buf->size = 0;
}

static int vk_buf_create(struct VkBackend *b, size_t size,
                         VkBufferUsageFlags usage,
                         VkMemoryPropertyFlags req,
                         int keep_mapped,
                         VkBuf *out) {
    memset(out, 0, sizeof(*out));
    if (size < 16) size = 16;

    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = (VkDeviceSize)size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (pfn_vkCreateBuffer(b->device, &bci, NULL, &out->buf) != VK_SUCCESS)
        return -1;

    VkMemoryRequirements mr;
    pfn_vkGetBufferMemoryRequirements(b->device, out->buf, &mr);

    uint32_t mti = find_mem_type(b, mr.memoryTypeBits, req);
    if (mti == UINT32_MAX && (req & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
        mti = find_mem_type(b, mr.memoryTypeBits, req & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    }
    if (mti == UINT32_MAX && (req & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        /* Fallback for integrated/unified GPUs */
        mti = find_mem_type(b, mr.memoryTypeBits,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mti == UINT32_MAX) {
        vk_buf_destroy(b, out);
        return -1;
    }

    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mti;
    if (pfn_vkAllocateMemory(b->device, &mai, NULL, &out->mem) != VK_SUCCESS) {
        vk_buf_destroy(b, out);
        return -1;
    }
    if (pfn_vkBindBufferMemory(b->device, out->buf, out->mem, 0) != VK_SUCCESS) {
        vk_buf_destroy(b, out);
        return -1;
    }
    out->size = size;

    if (keep_mapped) {
        if (pfn_vkMapMemory(b->device, out->mem, 0, (VkDeviceSize)size, 0,
                            &out->mapped) != VK_SUCCESS) {
            vk_buf_destroy(b, out);
            return -1;
        }
    }
    return 0;
}

static int vk_ensure_staging(struct VkBackend *b, size_t need) {
    if (b->staging.size >= need && b->staging.mapped) return 0;
    vk_buf_destroy(b, &b->staging);
    size_t alloc_sz = need < (4u << 20) ? (4u << 20) : need;
    return vk_buf_create(b, alloc_sz,
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                         1, &b->staging);
}

static int vk_ensure_act_buffers(struct VkBackend *b, size_t need) {
    if (b->act[0].size >= need && b->act[1].size >= need && b->act[2].size >= need)
        return 0;
    for (int i = 0; i < 3; i++) vk_buf_destroy(b, &b->act[i]);
    for (int i = 0; i < 3; i++) {
        if (vk_buf_create(b, need,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                          0, &b->act[i]) != 0) {
            for (int j = 0; j < 3; j++) vk_buf_destroy(b, &b->act[j]);
            return -1;
        }
    }
    return 0;
}

static int vk_submit_and_wait(struct VkBackend *b) {
    pfn_vkResetFences(b->device, 1, &b->fence);
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &b->cmd;
    if (pfn_vkQueueSubmit(b->queue, 1, &si, b->fence) != VK_SUCCESS)
        return -1;
    if (pfn_vkWaitForFences(b->device, 1, &b->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS)
        return -1;
    return 0;
}

static int vk_upload_device_buf(struct VkBackend *b, const void *src, size_t bytes, VkBuf *out) {
    if (vk_ensure_staging(b, bytes) != 0) return -1;
    if (vk_buf_create(b, bytes,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                      0, out) != 0) {
        return -1;
    }
    memcpy(b->staging.mapped, src, bytes);

    if (pfn_vkResetCommandBuffer(b->cmd, 0) != VK_SUCCESS) {
        vk_buf_destroy(b, out);
        return -1;
    }
    VkCommandBufferBeginInfo cbbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (pfn_vkBeginCommandBuffer(b->cmd, &cbbi) != VK_SUCCESS) {
        vk_buf_destroy(b, out);
        return -1;
    }

    VkBufferCopy reg = { 0, 0, (VkDeviceSize)bytes };
    pfn_vkCmdCopyBuffer(b->cmd, b->staging.buf, out->buf, 1, &reg);

    if (pfn_vkEndCommandBuffer(b->cmd) != VK_SUCCESS || vk_submit_and_wait(b) != 0) {
        vk_buf_destroy(b, out);
        return -1;
    }
    return 0;
}

/* ================================================================ */
/*  Pipeline & Compute Graph Recording Helpers                      */
/* ================================================================ */

static int create_pipeline(struct VkBackend *b, int idx, const uint8_t *spv, size_t spv_len) {
    VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv_len;
    smci.pCode = (const uint32_t *)spv;
    if (pfn_vkCreateShaderModule(b->device, &smci, NULL, &b->shader_modules[idx]) != VK_SUCCESS)
        return -1;

    VkPipelineShaderStageCreateInfo ssci = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ssci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ssci.module = b->shader_modules[idx];
    ssci.pName = "main";

    VkComputePipelineCreateInfo cpci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = ssci;
    cpci.layout = b->pipe_layout;
    return (pfn_vkCreateComputePipelines(b->device, VK_NULL_HANDLE, 1, &cpci, NULL,
                                         &b->pipelines[idx]) == VK_SUCCESS) ? 0 : -1;
}

static void rec_barrier(struct VkBackend *b,
                        VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                        VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    pfn_vkCmdPipelineBarrier(b->cmd, src_stage, dst_stage, 0, 1, &mb, 0, NULL, 0, NULL);
}

static void rec_compute_barrier(struct VkBackend *b) {
    rec_barrier(b,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

static void bind_4bufs(struct VkBackend *b, int step,
                       VkBuffer b0, VkBuffer b1, VkBuffer b2, VkBuffer b3) {
    VkDescriptorBufferInfo bi[4] = {
        { b0, 0, VK_WHOLE_SIZE },
        { b1, 0, VK_WHOLE_SIZE },
        { b2, 0, VK_WHOLE_SIZE },
        { b3, 0, VK_WHOLE_SIZE }
    };
    VkWriteDescriptorSet w[4];
    memset(w, 0, sizeof(w));
    for (int i = 0; i < 4; i++) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = b->desc_sets[step];
        w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    pfn_vkUpdateDescriptorSets(b->device, 4, w, 0, NULL);
}

static void rec_conv1d(struct VkBackend *b, int *step,
                       VkBuffer in_buf, const VkConvLayer *L, VkBuffer out_buf,
                       int T_in, int T_out, int stride, int dilation, int pad) {
    int s = (*step)++;
    if (s >= MAX_BATCH_DISPATCHES) return;
    bind_4bufs(b, s, in_buf, L->w.buf, L->has_bias ? L->b.buf : b->dummy.buf, out_buf);
    pfn_vkCmdBindPipeline(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b->pipelines[SH_CONV1D]);
    pfn_vkCmdBindDescriptorSets(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b->pipe_layout,
                                0, 1, &b->desc_sets[s], 0, NULL);
    PCConv1d pc = { T_in, T_out, L->K, L->Ci, L->Co, stride, dilation, pad, L->has_bias };
    pfn_vkCmdPushConstants(b->cmd, b->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
    pfn_vkCmdDispatch(b->cmd, ((uint32_t)T_out + 63u) / 64u, ((uint32_t)L->Co + 63u) / 64u, 1);
    rec_compute_barrier(b);
}

static void rec_convt1d(struct VkBackend *b, int *step,
                        VkBuffer in_buf, const VkConvLayer *L, VkBuffer out_buf,
                        int Ti, int To, int stride, int pad) {
    int s = (*step)++;
    if (s >= MAX_BATCH_DISPATCHES) return;
    bind_4bufs(b, s, in_buf, L->w.buf, L->has_bias ? L->b.buf : b->dummy.buf, out_buf);
    pfn_vkCmdBindPipeline(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b->pipelines[SH_CONVT1D]);
    pfn_vkCmdBindDescriptorSets(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b->pipe_layout,
                                0, 1, &b->desc_sets[s], 0, NULL);
    PCConvT1d pc = { Ti, To, L->K, L->Ci, L->Co, stride, pad, L->has_bias };
    pfn_vkCmdPushConstants(b->cmd, b->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
    uint32_t t_per_phase = ((uint32_t)To + (uint32_t)stride - 1u) / (uint32_t)stride;
    pfn_vkCmdDispatch(b->cmd, (t_per_phase + 63u) / 64u, ((uint32_t)L->Co + 63u) / 64u, (uint32_t)stride);
    rec_compute_barrier(b);
}

static void rec_snake(struct VkBackend *b, int *step,
                      VkBuffer in_buf, VkBuffer alpha_buf, VkBuffer out_buf,
                      int C, int T) {
    int s = (*step)++;
    if (s >= MAX_BATCH_DISPATCHES) return;
    int n = C * T;
    bind_4bufs(b, s, in_buf, alpha_buf, b->dummy.buf, out_buf);
    pfn_vkCmdBindPipeline(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b->pipelines[SH_SNAKE]);
    pfn_vkCmdBindDescriptorSets(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b->pipe_layout,
                                0, 1, &b->desc_sets[s], 0, NULL);
    PCSnake pc = { n, C, T };
    pfn_vkCmdPushConstants(b->cmd, b->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
    pfn_vkCmdDispatch(b->cmd, ((uint32_t)n + 255u) / 256u, 1, 1);
    rec_compute_barrier(b);
}

static void rec_add(struct VkBackend *b, int *step,
                    VkBuffer a_buf, VkBuffer b_buf, VkBuffer out_buf, int n) {
    int s = (*step)++;
    if (s >= MAX_BATCH_DISPATCHES) return;
    bind_4bufs(b, s, a_buf, b_buf, b->dummy.buf, out_buf);
    pfn_vkCmdBindPipeline(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b->pipelines[SH_ADD]);
    pfn_vkCmdBindDescriptorSets(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b->pipe_layout,
                                0, 1, &b->desc_sets[s], 0, NULL);
    PCAdd pc = { n };
    pfn_vkCmdPushConstants(b->cmd, b->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
    pfn_vkCmdDispatch(b->cmd, ((uint32_t)n + 255u) / 256u, 1, 1);
    rec_compute_barrier(b);
}

/* ================================================================ */
/*  Persistent VRAM Weight Caches (P2)                              */
/* ================================================================ */

static DACTensor *vk_tf(const DACModel *m, const char *name) {
    for (int i = 0; i < m->n_tensors; i++) {
        if (strcmp(m->tensors[i].name, name) == 0)
            return &m->tensors[i];
    }
    return NULL;
}

static void vk_free_conv_layer(struct VkBackend *b, VkConvLayer *L) {
    vk_buf_destroy(b, &L->w);
    vk_buf_destroy(b, &L->b);
    memset(L, 0, sizeof(*L));
}

static int vk_load_conv_layer(struct VkBackend *b, const DACModel *m,
                              const char *prefix, VkConvLayer *L) {
    memset(L, 0, sizeof(*L));
    char wvn[128], wgn[128], bn[128];
    snprintf(wvn, sizeof(wvn), "%s.weight_v", prefix);
    snprintf(wgn, sizeof(wgn), "%s.weight_g", prefix);
    snprintf(bn,  sizeof(bn),  "%s.bias",     prefix);

    DACTensor *wv = vk_tf(m, wvn);
    DACTensor *wg = vk_tf(m, wgn);
    DACTensor *bt = vk_tf(m, bn);
    if (!wv) return -1;

    float *w_f32 = dequant_weights(wv, wg, bt, &L->Ci, &L->K, &L->Co, NULL);
    if (!w_f32) return -1;

    size_t w_bytes = (size_t)L->Co * (size_t)L->Ci * (size_t)L->K * sizeof(float);
    int rc = vk_upload_device_buf(b, w_f32, w_bytes, &L->w);
    free(w_f32);
    if (rc != 0) return -1;

    if (bt && bt->data) {
        size_t b_bytes = (size_t)L->Co * sizeof(float);
        if (vk_upload_device_buf(b, bt->data, b_bytes, &L->b) != 0) {
            vk_free_conv_layer(b, L);
            return -1;
        }
        L->has_bias = 1;
    }
    return 0;
}

static int vk_load_alpha(struct VkBackend *b, const DACModel *m,
                         const char *name, VkBuf *out, int *out_C) {
    *out_C = 0;
    DACTensor *t = vk_tf(m, name);
    if (!t || !t->data) return 0;
    int C = t->dims[0];
    if (vk_upload_device_buf(b, t->data, (size_t)C * sizeof(float), out) != 0)
        return -1;
    *out_C = C;
    return 0;
}

static void vk_free_dec_cache(struct VkBackend *b) {
    VkDecCache *c = &b->dec_cache;
    if (!c->valid) return;
    for (int i = 0; i < 12; i++) { free(c->rvq[i].out_proj_w); free(c->rvq[i].lut); }
    vk_free_conv_layer(b, &c->m0);
    for (int blk = 0; blk < 4; blk++) {
        vk_buf_destroy(b, &c->blk[blk].a0);
        vk_free_conv_layer(b, &c->blk[blk].up);
        for (int u = 0; u < 3; u++) {
            vk_buf_destroy(b, &c->blk[blk].ru[u].a0);
            vk_free_conv_layer(b, &c->blk[blk].ru[u].c1);
            vk_buf_destroy(b, &c->blk[blk].ru[u].a2);
            vk_free_conv_layer(b, &c->blk[blk].ru[u].c3);
        }
    }
    vk_buf_destroy(b, &c->m5_a);
    vk_free_conv_layer(b, &c->m6);
    memset(c, 0, sizeof(*c));
}

static int vk_ensure_dec_cache(struct VkBackend *b, const DACModel *m) {
    if (b->dec_cache.valid && b->dec_cache.model == m) return 0;
    vk_free_dec_cache(b);

    VkDecCache *c = &b->dec_cache;
    c->model = m;
    c->total_upscale = 1;

    /* Pre-dequantize RVQ out_proj matrices on host (tiny, <1ms lookup) */
    for (int cb = 0; cb < 12; cb++) {
        char cb_n[128], wv_n[128], wg_n[128], b_n[128];
        snprintf(cb_n, sizeof(cb_n), "quantizer.quantizers.%d.codebook.weight", cb);
        snprintf(wv_n, sizeof(wv_n), "quantizer.quantizers.%d.out_proj.weight_v", cb);
        snprintf(wg_n, sizeof(wg_n), "quantizer.quantizers.%d.out_proj.weight_g", cb);
        snprintf(b_n,  sizeof(b_n),  "quantizer.quantizers.%d.out_proj.bias", cb);
        DACTensor *cbt = vk_tf(m, cb_n);
        DACTensor *wv  = vk_tf(m, wv_n);
        DACTensor *wg  = vk_tf(m, wg_n);
        DACTensor *bt  = vk_tf(m, b_n);
        if (!cbt || !wv) continue;
        int K_dummy = 0;
        c->rvq[cb].out_proj_w = dequant_weights(wv, wg, bt,
                                                &c->rvq[cb].op_Ci, &K_dummy,
                                                &c->rvq[cb].op_Co, NULL);
        c->rvq[cb].out_proj_b = bt ? (const float *)bt->data : NULL;
        c->rvq[cb].cb_data    = (const float *)cbt->data;
        c->rvq[cb].emb_dim    = cbt->dims[0];
        c->rvq[cb].vocab      = cbt->dims[1];
        if (c->rvq[cb].out_proj_w && c->rvq[cb].cb_data && c->rvq[cb].vocab > 0) {
            int Co = c->rvq[cb].op_Co < 1024 ? c->rvq[cb].op_Co : 1024;
            int Ci = c->rvq[cb].emb_dim < c->rvq[cb].op_Ci ? c->rvq[cb].emb_dim : c->rvq[cb].op_Ci;
            float *lut = (float *)malloc((size_t)c->rvq[cb].vocab * 1024 * sizeof(float));
            if (lut) {
                for (int v = 0; v < c->rvq[cb].vocab; v++) {
                    const float *emb = c->rvq[cb].cb_data + (size_t)v * c->rvq[cb].emb_dim;
                    float *dst_v = lut + (size_t)v * 1024;
                    for (int d = 0; d < Co; d++) {
                        float sum = c->rvq[cb].out_proj_b ? c->rvq[cb].out_proj_b[d] : 0.0f;
                        const float *wrow = c->rvq[cb].out_proj_w + (size_t)d * c->rvq[cb].op_Ci;
                        for (int o = 0; o < Ci; o++) sum += emb[o] * wrow[o];
                        dst_v[d] = sum;
                    }
                    for (int d = Co; d < 1024; d++) dst_v[d] = 0.0f;
                }
                c->rvq[cb].lut = lut;
            }
        }
    }

    if (vk_load_conv_layer(b, m, "decoder.model.0", &c->m0) != 0) goto fail;

    static const int target_Cs[4] = { 768, 384, 192, 96 };
    for (int blk = 1; blk <= 4; blk++) {
        VkDecBlock *B = &c->blk[blk - 1];
        B->target_C = target_Cs[blk - 1];
        char nm[128];

        snprintf(nm, sizeof(nm), "decoder.model.%d.block.0.alpha", blk);
        if (vk_load_alpha(b, m, nm, &B->a0, &B->a0_C) != 0) goto fail;

        snprintf(nm, sizeof(nm), "decoder.model.%d.block.1", blk);
        if (vk_load_conv_layer(b, m, nm, &B->up) != 0) goto fail;
        B->stride = B->up.K / 2;
        if (B->stride < 1) B->stride = 1;
        c->total_upscale *= B->stride;

        for (int inner = 2; inner <= 4; inner++) {
            VkResUnit *RU = &B->ru[inner - 2];
            snprintf(nm, sizeof(nm), "decoder.model.%d.block.%d.block.0.alpha", blk, inner);
            if (vk_load_alpha(b, m, nm, &RU->a0, &RU->a0_C) != 0) goto fail;

            snprintf(nm, sizeof(nm), "decoder.model.%d.block.%d.block.1", blk, inner);
            if (vk_load_conv_layer(b, m, nm, &RU->c1) != 0) goto fail;

            snprintf(nm, sizeof(nm), "decoder.model.%d.block.%d.block.2.alpha", blk, inner);
            if (vk_load_alpha(b, m, nm, &RU->a2, &RU->a2_C) != 0) goto fail;

            snprintf(nm, sizeof(nm), "decoder.model.%d.block.%d.block.3", blk, inner);
            if (vk_load_conv_layer(b, m, nm, &RU->c3) != 0) goto fail;
        }
    }

    if (vk_load_alpha(b, m, "decoder.model.5.alpha", &c->m5_a, &c->m5_C) != 0) goto fail;
    if (vk_load_conv_layer(b, m, "decoder.model.6", &c->m6) != 0) goto fail;

    c->valid = 1;
    return 0;

fail:
    c->valid = 1;
    vk_free_dec_cache(b);
    return -1;
}

static void vk_free_enc_cache(struct VkBackend *b) {
    VkEncCache *c = &b->enc_cache;
    if (!c->valid) return;
    vk_free_conv_layer(b, &c->e0);
    for (int blk = 0; blk < 4; blk++) {
        for (int u = 0; u < 3; u++) {
            vk_buf_destroy(b, &c->blk[blk].ru[u].a0);
            vk_free_conv_layer(b, &c->blk[blk].ru[u].c1);
            vk_buf_destroy(b, &c->blk[blk].ru[u].a2);
            vk_free_conv_layer(b, &c->blk[blk].ru[u].c3);
        }
        vk_buf_destroy(b, &c->blk[blk].a3);
        vk_free_conv_layer(b, &c->blk[blk].down);
    }
    vk_buf_destroy(b, &c->e5_a);
    vk_free_conv_layer(b, &c->e6);
    for (int i = 0; i < 12; i++) {
        free(c->rvq[i].in_proj_w);
        free(c->rvq[i].out_proj_w);
        free(c->rvq[i].cb_norm);
    }
    memset(c, 0, sizeof(*c));
}

static int vk_ensure_enc_cache(struct VkBackend *b, const DACModel *m) {
    if (b->enc_cache.valid && b->enc_cache.model == m) return 0;
    vk_free_enc_cache(b);

    VkEncCache *c = &b->enc_cache;
    c->model = m;

    if (vk_load_conv_layer(b, m, "encoder.block.0", &c->e0) != 0) goto fail;

    for (int blk = 1; blk <= 4; blk++) {
        VkEncBlock *B = &c->blk[blk - 1];
        char nm[128];
        for (int u = 0; u < 3; u++) {
            VkResUnit *RU = &B->ru[u];
            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.0.alpha", blk, u);
            if (vk_load_alpha(b, m, nm, &RU->a0, &RU->a0_C) != 0) goto fail;

            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.1", blk, u);
            if (vk_load_conv_layer(b, m, nm, &RU->c1) != 0) goto fail;

            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.2.alpha", blk, u);
            if (vk_load_alpha(b, m, nm, &RU->a2, &RU->a2_C) != 0) goto fail;

            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.3", blk, u);
            if (vk_load_conv_layer(b, m, nm, &RU->c3) != 0) goto fail;
        }
        snprintf(nm, sizeof(nm), "encoder.block.%d.block.3.alpha", blk);
        if (vk_load_alpha(b, m, nm, &B->a3, &B->a3_C) != 0) goto fail;

        snprintf(nm, sizeof(nm), "encoder.block.%d.block.4", blk);
        if (vk_load_conv_layer(b, m, nm, &B->down) != 0) goto fail;
        B->stride = B->down.K / 2;
        if (B->stride < 1) B->stride = 1;
    }

    if (vk_load_alpha(b, m, "encoder.block.5.alpha", &c->e5_a, &c->e5_C) != 0) goto fail;
    if (vk_load_conv_layer(b, m, "encoder.block.6", &c->e6) != 0) goto fail;

    /* Pre-dequantize RVQ quantizer layers & L2-normalized codebooks */
    for (int cb = 0; cb < 12; cb++) {
        char cb_n[128], iw_n[128], ig_n[128], ib_n[128], ow_n[128], og_n[128], ob_n[128];
        snprintf(cb_n, sizeof(cb_n), "quantizer.quantizers.%d.codebook.weight", cb);
        snprintf(iw_n, sizeof(iw_n), "quantizer.quantizers.%d.in_proj.weight_v", cb);
        snprintf(ig_n, sizeof(ig_n), "quantizer.quantizers.%d.in_proj.weight_g", cb);
        snprintf(ib_n, sizeof(ib_n), "quantizer.quantizers.%d.in_proj.bias", cb);
        snprintf(ow_n, sizeof(ow_n), "quantizer.quantizers.%d.out_proj.weight_v", cb);
        snprintf(og_n, sizeof(og_n), "quantizer.quantizers.%d.out_proj.weight_g", cb);
        snprintf(ob_n, sizeof(ob_n), "quantizer.quantizers.%d.out_proj.bias", cb);

        DACTensor *cbt = vk_tf(m, cb_n);
        DACTensor *iwv = vk_tf(m, iw_n), *iwg = vk_tf(m, ig_n), *ibt = vk_tf(m, ib_n);
        DACTensor *owv = vk_tf(m, ow_n), *owg = vk_tf(m, og_n), *obt = vk_tf(m, ob_n);
        if (!cbt || !iwv || !owv) continue;

        int Kd = 0;
        VkRvqEncLayer *R = &c->rvq[cb];
        R->in_proj_w  = dequant_weights(iwv, iwg, ibt, &R->ip_Ci, &Kd, &R->ip_Co, NULL);
        R->in_proj_b  = ibt ? (const float *)ibt->data : NULL;
        R->out_proj_w = dequant_weights(owv, owg, obt, &R->op_Ci, &Kd, &R->op_Co, NULL);
        R->out_proj_b = obt ? (const float *)obt->data : NULL;
        R->cb_data    = (const float *)cbt->data;
        R->emb_dim    = cbt->dims[0];
        R->vocab      = cbt->dims[1];

        R->cb_norm = (float *)malloc((size_t)R->vocab * (size_t)R->emb_dim * sizeof(float));
        if (!R->cb_norm) goto fail;
        for (int e = 0; e < R->vocab; e++) {
            const float *src = R->cb_data + (size_t)e * R->emb_dim;
            float *dst = R->cb_norm + (size_t)e * R->emb_dim;
            float n2 = 0.0f;
            for (int k = 0; k < R->emb_dim; k++) n2 += src[k] * src[k];
            float inv = 1.0f / sqrtf(n2 + 1e-12f);
            for (int k = 0; k < R->emb_dim; k++) dst[k] = src[k] * inv;
        }
    }

    c->valid = 1;
    return 0;

fail:
    c->valid = 1;
    vk_free_enc_cache(b);
    return -1;
}

/* ================================================================ */
/*  Init & Shutdown                                                 */
/* ================================================================ */

#ifdef __APPLE__
/* MoltenVK via the Khronos loader requires portability enumeration;
 * direct MoltenVK builds may not expose that instance extension. */
static int vk_has_extension(VkPhysicalDevice device, const char *name) {
    uint32_t count = 0;
    VkResult res = device
        ? pfn_vkEnumerateDeviceExtensionProperties(device, NULL, &count, NULL)
        : pfn_vkEnumerateInstanceExtensionProperties(NULL, &count, NULL);
    if (res != VK_SUCCESS || !count) return 0;
    VkExtensionProperties *exts = calloc(count, sizeof(*exts));
    if (!exts) return 0;
    res = device
        ? pfn_vkEnumerateDeviceExtensionProperties(device, NULL, &count, exts)
        : pfn_vkEnumerateInstanceExtensionProperties(NULL, &count, exts);
    int found = 0;
    if (res == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; ++i) {
            if (!strcmp(exts[i].extensionName, name)) { found = 1; break; }
        }
    }
    free(exts);
    return found;
}
#endif

int tsac_vk_init(void **priv) {
    if (!priv) return TSAC_ERR_PARAM;
    struct VkBackend *b = (struct VkBackend *)calloc(1, sizeof(*b));
    if (!b) return TSAC_ERR_MEMORY;

#ifdef _WIN32
    b->lib = LoadLibraryA("vulkan-1.dll");
    if (!b->lib) { fprintf(stderr, "[vk] failed to load vulkan-1.dll\n"); goto fail; }
#elif defined(__APPLE__)
    const char *const loaders[] = {
        "libvulkan.1.dylib", "libvulkan.dylib", "/opt/homebrew/lib/libvulkan.1.dylib",
        "libMoltenVK.dylib", "/opt/homebrew/lib/libMoltenVK.dylib",
        "@rpath/MoltenVK.framework/MoltenVK"
    };
    for (size_t i = 0; !b->lib && i < sizeof(loaders)/sizeof(loaders[0]); ++i)
        b->lib = dlopen(loaders[i], RTLD_LAZY | RTLD_LOCAL);
    if (!b->lib) { fprintf(stderr, "[vk] failed to load Vulkan or MoltenVK\n"); goto fail; }
    LOAD(vkEnumerateInstanceExtensionProperties);
    LOAD(vkEnumerateDeviceExtensionProperties);
#else
    b->lib = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!b->lib) b->lib = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
    if (!b->lib) { fprintf(stderr, "[vk] failed to load libvulkan.so\n"); goto fail; }
#endif

    LOAD(vkCreateInstance); LOAD(vkDestroyInstance);
    LOAD(vkEnumeratePhysicalDevices); LOAD(vkGetPhysicalDeviceProperties);
    LOAD(vkGetPhysicalDeviceMemoryProperties);
    LOAD(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD(vkCreateDevice); LOAD(vkDestroyDevice); LOAD(vkGetDeviceQueue);
    LOAD(vkCreateCommandPool); LOAD(vkDestroyCommandPool);
    LOAD(vkAllocateCommandBuffers); LOAD(vkFreeCommandBuffers);
    LOAD(vkResetCommandBuffer);
    LOAD(vkCreateFence); LOAD(vkDestroyFence);
    LOAD(vkWaitForFences); LOAD(vkResetFences);
    LOAD(vkBeginCommandBuffer); LOAD(vkEndCommandBuffer); LOAD(vkQueueSubmit);
    LOAD(vkCreateDescriptorPool); LOAD(vkDestroyDescriptorPool);
    LOAD(vkCreateShaderModule); LOAD(vkDestroyShaderModule);
    LOAD(vkCreatePipelineLayout); LOAD(vkDestroyPipelineLayout);
    LOAD(vkCreateComputePipelines); LOAD(vkDestroyPipeline);
    LOAD(vkCreateDescriptorSetLayout); LOAD(vkDestroyDescriptorSetLayout);
    LOAD(vkAllocateDescriptorSets); LOAD(vkUpdateDescriptorSets);
    LOAD(vkCmdBindPipeline); LOAD(vkCmdBindDescriptorSets);
    LOAD(vkCmdPushConstants); LOAD(vkCmdDispatch);
    LOAD(vkCmdPipelineBarrier); LOAD(vkCmdCopyBuffer);
    LOAD(vkCreateBuffer); LOAD(vkDestroyBuffer);
    LOAD(vkGetBufferMemoryRequirements); LOAD(vkAllocateMemory);
    LOAD(vkFreeMemory); LOAD(vkBindBufferMemory);
    LOAD(vkMapMemory); LOAD(vkUnmapMemory);

    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "tsac-ng";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
#ifdef __APPLE__
    const char *enumeration = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
    if (vk_has_extension(VK_NULL_HANDLE, enumeration)) {
        ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        ici.enabledExtensionCount = 1;
        ici.ppEnabledExtensionNames = &enumeration;
    }
#endif
    if (pfn_vkCreateInstance(&ici, NULL, &b->instance) != VK_SUCCESS) {
        app.apiVersion = VK_API_VERSION_1_1;
        if (pfn_vkCreateInstance(&ici, NULL, &b->instance) != VK_SUCCESS) goto fail;
    }

    uint32_t nd = 0;
    pfn_vkEnumeratePhysicalDevices(b->instance, &nd, NULL);
    if (nd == 0) { fprintf(stderr, "[vk] no Vulkan physical devices\n"); goto fail; }
    if (nd > 8) nd = 8;
    VkPhysicalDevice devs[8];
    pfn_vkEnumeratePhysicalDevices(b->instance, &nd, devs);

    /* Prefer discrete GPU, then integrated GPU, then first compute device */
    int best_idx = 0, best_score = -1;
    VkPhysicalDeviceProperties best_props;
    memset(&best_props, 0, sizeof(best_props));
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties props;
        pfn_vkGetPhysicalDeviceProperties(devs[i], &props);
        int score = 1;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 3;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 2;
        if (score > best_score) {
            best_score = score;
            best_idx = (int)i;
            best_props = props;
        }
    }
    b->phys_dev = devs[best_idx];
    b->limits = best_props.limits;
    pfn_vkGetPhysicalDeviceMemoryProperties(b->phys_dev, &b->mem_props);
    fprintf(stderr, "[vk] GPU: %s\n", best_props.deviceName);

    uint32_t nqf = 0;
    pfn_vkGetPhysicalDeviceQueueFamilyProperties(b->phys_dev, &nqf, NULL);
    if (nqf > 16) nqf = 16;
    VkQueueFamilyProperties qfp[16];
    pfn_vkGetPhysicalDeviceQueueFamilyProperties(b->phys_dev, &nqf, qfp);
    int qfi = -1;
    for (uint32_t i = 0; i < nqf; i++) {
        if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = (int)i; break; }
    }
    if (qfi < 0) { fprintf(stderr, "[vk] no compute queue family\n"); goto fail; }

    float qp = 1.0f;
    VkDeviceQueueCreateInfo dqci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = (uint32_t)qfi;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &qp;
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
#ifdef __APPLE__
    /* The extension name macro is hidden by VK_ENABLE_BETA_EXTENSIONS in
     * some SDKs. No beta types or functions are required to enable it. */
    const char *subset = "VK_KHR_portability_subset";
    if (vk_has_extension(b->phys_dev, subset)) {
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = &subset;
    }
#endif
    if (pfn_vkCreateDevice(b->phys_dev, &dci, NULL, &b->device) != VK_SUCCESS) goto fail;
    pfn_vkGetDeviceQueue(b->device, (uint32_t)qfi, 0, &b->queue);

    VkCommandPoolCreateInfo cpci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = (uint32_t)qfi;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (pfn_vkCreateCommandPool(b->device, &cpci, NULL, &b->pool) != VK_SUCCESS) goto fail;

    VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = b->pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (pfn_vkAllocateCommandBuffers(b->device, &cbai, &b->cmd) != VK_SUCCESS) goto fail;

    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (pfn_vkCreateFence(b->device, &fci, NULL, &b->fence) != VK_SUCCESS) goto fail;

    /* 4 storage buffers per descriptor set (bindings 0..3) */
    VkDescriptorSetLayoutBinding bindings[4];
    memset(bindings, 0, sizeof(bindings));
    for (int i = 0; i < 4; i++) {
        bindings[i].binding = (uint32_t)i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 4;
    dslci.pBindings = bindings;
    if (pfn_vkCreateDescriptorSetLayout(b->device, &dslci, NULL, &b->desc_layout) != VK_SUCCESS)
        goto fail;

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 64 };
    VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &b->desc_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (pfn_vkCreatePipelineLayout(b->device, &plci, NULL, &b->pipe_layout) != VK_SUCCESS)
        goto fail;

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_BATCH_DISPATCHES * 4u };
    VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = MAX_BATCH_DISPATCHES;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (pfn_vkCreateDescriptorPool(b->device, &dpci, NULL, &b->desc_pool) != VK_SUCCESS)
        goto fail;

    VkDescriptorSetLayout layouts[MAX_BATCH_DISPATCHES];
    for (int i = 0; i < MAX_BATCH_DISPATCHES; i++) layouts[i] = b->desc_layout;
    VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = b->desc_pool;
    dsai.descriptorSetCount = MAX_BATCH_DISPATCHES;
    dsai.pSetLayouts = layouts;
    if (pfn_vkAllocateDescriptorSets(b->device, &dsai, b->desc_sets) != VK_SUCCESS)
        goto fail;

    if (create_pipeline(b, SH_CONV1D,  spv_conv1d,  sizeof(spv_conv1d))  != 0) goto fail;
    if (create_pipeline(b, SH_CONVT1D, spv_convt1d, sizeof(spv_convt1d)) != 0) goto fail;
    if (create_pipeline(b, SH_SNAKE,   spv_snake,   sizeof(spv_snake))   != 0) goto fail;
    if (create_pipeline(b, SH_ADD,     spv_add,     sizeof(spv_add))     != 0) goto fail;

    /* Dummy 16-byte buffer for unused bindings */
    float zeros[4] = { 0, 0, 0, 0 };
    if (vk_upload_device_buf(b, zeros, sizeof(zeros), &b->dummy) != 0) goto fail;

    b->initialized = 1;
    *priv = b;
    return TSAC_OK;

fail:
    tsac_vk_shutdown(b);
    return TSAC_ERR_BACKEND;
}

void tsac_vk_reset_models(void *priv) {
    struct VkBackend *b = (struct VkBackend *)priv;
    if (!b || !b->device) return;
    /* DAC operations are synchronous; no weights are in flight on return. */
    vk_free_dec_cache(b);
    vk_free_enc_cache(b);
}

void tsac_vk_shutdown(void *priv) {
    if (!priv) return;
    struct VkBackend *b = (struct VkBackend *)priv;

    if (b->device) {
        tsac_vk_reset_models(b);
        vk_buf_destroy(b, &b->dummy);
        vk_buf_destroy(b, &b->staging);
        for (int i = 0; i < 3; i++) vk_buf_destroy(b, &b->act[i]);

        for (int i = 0; i < SH_COUNT; i++) {
            if (b->pipelines[i]) pfn_vkDestroyPipeline(b->device, b->pipelines[i], NULL);
            if (b->shader_modules[i]) pfn_vkDestroyShaderModule(b->device, b->shader_modules[i], NULL);
        }
        if (b->desc_pool)   pfn_vkDestroyDescriptorPool(b->device, b->desc_pool, NULL);
        if (b->pipe_layout) pfn_vkDestroyPipelineLayout(b->device, b->pipe_layout, NULL);
        if (b->desc_layout) pfn_vkDestroyDescriptorSetLayout(b->device, b->desc_layout, NULL);
        if (b->fence)       pfn_vkDestroyFence(b->device, b->fence, NULL);
        if (b->pool)        pfn_vkDestroyCommandPool(b->device, b->pool, NULL);
        pfn_vkDestroyDevice(b->device, NULL);
    }
    if (b->instance) pfn_vkDestroyInstance(b->instance, NULL);
    if (b->lib) {
#ifdef _WIN32
        FreeLibrary(b->lib);
#else
        dlclose(b->lib);
#endif
    }
    free(b);
}

/* ================================================================ */
/*  Vulkan DAC Decoder (P1.1 + P2)                                  */
/* ================================================================ */

int tsac_vk_decode(void *priv, void *model_ptr,
                   const int *codebook_indices, int n_frames,
                   int n_codebooks, int block_len, int channels,
                   float *pcm, int n_samples) {
    (void)block_len;
    if (!priv || !model_ptr || !codebook_indices || !pcm) return TSAC_ERR_PARAM;
    struct VkBackend *b = (struct VkBackend *)priv;
    const DACModel *m = (const DACModel *)model_ptr;

    if (vk_ensure_dec_cache(b, m) != 0) return TSAC_ERR_MODEL;
    VkDecCache *C = &b->dec_cache;

    /* Peak activation size for max batch window */
    int max_ctx = VK_DEC_BATCH + 2 * VK_DEC_PAD;
    if (max_ctx > n_frames) max_ctx = n_frames;
    /* Peak channel*time across blocks: block 1..4 all have 1536*T*...; max is 96 * (T * 512) = 49152 * T */
    size_t peak_elems = (size_t)96 * (size_t)max_ctx * (size_t)C->total_upscale;
    /* Check intermediate blocks too (block 1: 768 * 8 = 6144, block 2: 384 * 64 = 24576, block 3: 192 * 256 = 49152, block 4: 96 * 512 = 49152) */
    size_t min_elems = (size_t)C->m0.Co * (size_t)max_ctx;
    if (min_elems > peak_elems) peak_elems = min_elems;
    size_t act_bytes = peak_elems * sizeof(float);
    if (vk_ensure_act_buffers(b, act_bytes) != 0) return TSAC_ERR_MEMORY;

    size_t io_bytes = (size_t)1024 * (size_t)max_ctx * sizeof(float);
    size_t out_bytes_max = (size_t)C->m6.Co * (size_t)max_ctx * (size_t)C->total_upscale * sizeof(float);
    if (out_bytes_max > io_bytes) io_bytes = out_bytes_max;
    if (vk_ensure_staging(b, io_bytes) != 0) return TSAC_ERR_MEMORY;

    float *host_io = (float *)malloc(io_bytes);
    if (!host_io) return TSAC_ERR_MEMORY;

    fprintf(stderr, "[vk_dac] frames=%d cb=%d ch=%d batch=%d\n",
            n_frames, n_codebooks, channels, VK_DEC_BATCH);

    int total_batches = (n_frames + VK_DEC_BATCH - 1) / VK_DEC_BATCH;
    int batch_idx = 0;
    int last_pct = -1;
    static const int dilations[3] = { 1, 3, 9 };

    for (int batch_start = 0; batch_start < n_frames; batch_start += VK_DEC_BATCH) {
        int batch_end = batch_start + VK_DEC_BATCH;
        if (batch_end > n_frames) batch_end = n_frames;
        int batch_frames = batch_end - batch_start;
        batch_idx++;

        int ctx_start = batch_start - VK_DEC_PAD;
        if (ctx_start < 0) ctx_start = 0;
        int ctx_end = batch_end + VK_DEC_PAD;
        if (ctx_end > n_frames) ctx_end = n_frames;
        int ctx_frames = ctx_end - ctx_start;

        /* 1. Fast cached-RAM RVQ lookup using precomputed LUT, then single WC memcpy */
        size_t rvq_bytes = (size_t)1024 * (size_t)ctx_frames * sizeof(float);
        memset(host_io, 0, rvq_bytes);
        for (int cb = 0; cb < n_codebooks && cb < 12; cb++) {
            const VkRvqDecLayer *R = &C->rvq[cb];
            if (!R->lut) continue;
            for (int f = 0; f < ctx_frames; f++) {
                int raw = codebook_indices[(ctx_start + f) * n_codebooks + cb];
                if (raw < 0) raw = 0;
                if (raw >= R->vocab) raw = R->vocab - 1;
                const float *src_v = R->lut + (size_t)raw * 1024;
                for (int d = 0; d < 1024; d++) {
                    host_io[(size_t)d * ctx_frames + f] += src_v[d];
                }
            }
        }
        memcpy(b->staging.mapped, host_io, rvq_bytes);

        /* 2. Record entire 71-dispatch DAC decode graph into ONE command buffer */
        if (pfn_vkResetCommandBuffer(b->cmd, 0) != VK_SUCCESS) { free(host_io); return TSAC_ERR_BACKEND; }
        VkCommandBufferBeginInfo cbbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (pfn_vkBeginCommandBuffer(b->cmd, &cbbi) != VK_SUCCESS) { free(host_io); return TSAC_ERR_BACKEND; }

        VkBuffer buf_cur = b->act[0].buf;
        VkBuffer buf_tmp = b->act[1].buf;
        VkBuffer buf_res = b->act[2].buf;

        size_t in_bytes = (size_t)1024 * (size_t)ctx_frames * sizeof(float);
        VkBufferCopy cp_in = { 0, 0, (VkDeviceSize)in_bytes };
        pfn_vkCmdCopyBuffer(b->cmd, b->staging.buf, buf_tmp, 1, &cp_in);
        rec_barrier(b,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

        int step = 0;
        int cur_C = C->m0.Co;
        int cur_T = ctx_frames;

        /* decoder.model.0: Conv1d(1024 -> 1536, K=7, pad=3) */
        rec_conv1d(b, &step, buf_tmp, &C->m0, buf_cur,
                   cur_T, cur_T, 1, 1, C->m0.K / 2);

        /* decoder.model.1..4 */
        for (int blk = 0; blk < 4; blk++) {
            const VkDecBlock *B = &C->blk[blk];

            /* Snake before ConvTranspose1d */
            if (B->a0_C > 0) {
                rec_snake(b, &step, buf_cur, B->a0.buf, buf_tmp, cur_C, cur_T);
                VkBuffer sw = buf_cur; buf_cur = buf_tmp; buf_tmp = sw;
            }

            /* ConvTranspose1d upsample */
            int next_T = cur_T * B->stride;
            int pad = (B->up.K - B->stride) / 2;
            rec_convt1d(b, &step, buf_cur, &B->up, buf_tmp,
                        cur_T, next_T, B->stride, pad);
            { VkBuffer sw = buf_cur; buf_cur = buf_tmp; buf_tmp = sw; }
            cur_C = B->up.Co;
            cur_T = next_T;

            /* 3 dilated ResidualUnits (d = 1, 3, 9) with zero-copy residual skip */
            for (int u = 0; u < 3; u++) {
                const VkResUnit *RU = &B->ru[u];
                int dil = dilations[u];
                /* buf_cur stays untouched as residual! */
                rec_snake(b, &step, buf_cur, RU->a0.buf, buf_tmp, cur_C, cur_T);
                rec_conv1d(b, &step, buf_tmp, &RU->c1, buf_res,
                           cur_T, cur_T, 1, dil, (RU->c1.K / 2) * dil);
                rec_snake(b, &step, buf_res, RU->a2.buf, buf_tmp, RU->c1.Co, cur_T);
                rec_conv1d(b, &step, buf_tmp, &RU->c3, buf_res,
                           cur_T, cur_T, 1, 1, RU->c3.K / 2);
                rec_add(b, &step, buf_res, buf_cur, buf_tmp, cur_C * cur_T);
                { VkBuffer sw = buf_cur; buf_cur = buf_tmp; buf_tmp = sw; }
            }
        }

        /* decoder.model.5: final Snake */
        if (C->m5_C > 0) {
            rec_snake(b, &step, buf_cur, C->m5_a.buf, buf_tmp, cur_C, cur_T);
            VkBuffer sw = buf_cur; buf_cur = buf_tmp; buf_tmp = sw;
        }

        /* decoder.model.6: output Conv1d(96 -> ch, K=7, pad=3) */
        rec_conv1d(b, &step, buf_cur, &C->m6, buf_tmp,
                   cur_T, cur_T, 1, 1, C->m6.K / 2);

        /* Copy output back to staging */
        size_t out_bytes = (size_t)C->m6.Co * (size_t)cur_T * sizeof(float);
        rec_barrier(b,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy cp_out = { 0, 0, (VkDeviceSize)out_bytes };
        pfn_vkCmdCopyBuffer(b->cmd, buf_tmp, b->staging.buf, 1, &cp_out);
        rec_barrier(b,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);

        if (step > MAX_BATCH_DISPATCHES || pfn_vkEndCommandBuffer(b->cmd) != VK_SUCCESS) {
            free(host_io);
            return TSAC_ERR_BACKEND;
        }

        /* 3. Submit ONCE and wait ONCE for the entire batch */
        if (vk_submit_and_wait(b) != 0) { free(host_io); return TSAC_ERR_BACKEND; }

        /* 4. Bulk copy from staging to cached RAM, then tanh + interleave into pcm */
        memcpy(host_io, b->staging.mapped, out_bytes);
        const float *out_f32 = host_io;
        int discard_frames = batch_start - ctx_start;
        if (discard_frames < 0) discard_frames = 0;
        int discard_samples = discard_frames * C->total_upscale;
        int out_start = batch_start * C->total_upscale;
        int out_count = batch_frames * C->total_upscale;
        int max_s = cur_T - discard_samples;
        if (max_s > out_count) max_s = out_count;
        if (max_s < 0) max_s = 0;

        for (int ch = 0; ch < channels && ch < C->m6.Co; ch++) {
            const float *src_ch = out_f32 + (size_t)ch * cur_T + discard_samples;
            for (int s = 0; s < max_s; s++) {
                int final_s = out_start + s;
                if (final_s >= n_samples) break;
                float val = tanhf(src_ch[s]);
                if (val >  1.0f) val =  1.0f;
                if (val < -1.0f) val = -1.0f;
                pcm[(size_t)final_s * channels + ch] = val;
            }
        }

        int pct = (int)((float)batch_idx / (float)total_batches * 100.0f);
        if (pct > 100) pct = 100;
        if (pct != last_pct) {
            fprintf(stderr, "%3u%%\r", pct);
            fflush(stderr);
            last_pct = pct;
        }
    }
    free(host_io);
    fprintf(stderr, "\n");
    return TSAC_OK;
}

/* ================================================================ */
/*  Vulkan DAC Encoder (P1.1 + P2)                                  */
/* ================================================================ */

int tsac_vk_encode(void *priv, void *model_ptr,
                   const float *pcm, int n_samples, int channels,
                   int n_codebooks, int block_len,
                   int **codebook_indices, int *n_frames) {
    if (!priv || !model_ptr || !pcm || !codebook_indices || !n_frames || block_len <= 0)
        return TSAC_ERR_PARAM;

    struct VkBackend *b = (struct VkBackend *)priv;
    const DACModel *m = (const DACModel *)model_ptr;

    if (vk_ensure_enc_cache(b, m) != 0) return TSAC_ERR_MODEL;
    VkEncCache *C = &b->enc_cache;

    int nf = (n_samples + block_len - 1) / block_len;
    if (nf < 1) nf = 1;
    *n_frames = nf;

    int rvq_dim = 1024;
    int max_ctx = VK_ENC_BATCH + 2 * VK_ENC_PAD;
    if (max_ctx > nf) max_ctx = nf;
    int max_ctx_samples = max_ctx * block_len;

    /* Peak activation in encoder: block 1 (64 * T) or block 2 (128 * T/2 = 64 * T) */
    size_t peak_elems = (size_t)C->e0.Co * (size_t)max_ctx_samples;
    size_t min_elems  = (size_t)rvq_dim * (size_t)max_ctx;
    if (min_elems > peak_elems) peak_elems = min_elems;
    if (vk_ensure_act_buffers(b, peak_elems * sizeof(float)) != 0) return TSAC_ERR_MEMORY;

    size_t io_bytes = (size_t)C->e0.Ci * (size_t)max_ctx_samples * sizeof(float);
    size_t out_bytes_max = (size_t)C->e6.Co * (size_t)max_ctx * sizeof(float);
    if (out_bytes_max > io_bytes) io_bytes = out_bytes_max;
    if (vk_ensure_staging(b, io_bytes) != 0) return TSAC_ERR_MEMORY;

    float *features = (float *)calloc((size_t)rvq_dim * (size_t)nf, sizeof(float));
    if (!features) return TSAC_ERR_MEMORY;

    fprintf(stderr, "[vk_enc] frames=%d cb=%d ch=%d blk=%d batch=%d\n",
            nf, n_codebooks, channels, block_len, VK_ENC_BATCH);

    static const int dilations[3] = { 1, 3, 9 };

    for (int batch_start = 0; batch_start < nf; batch_start += VK_ENC_BATCH) {
        int batch_end = batch_start + VK_ENC_BATCH;
        if (batch_end > nf) batch_end = nf;
        int batch_frames = batch_end - batch_start;

        int ctx_start = batch_start - VK_ENC_PAD;
        if (ctx_start < 0) ctx_start = 0;
        int ctx_end = batch_end + VK_ENC_PAD;
        if (ctx_end > nf) ctx_end = nf;
        int ctx_frames = ctx_end - ctx_start;
        int ctx_samples = ctx_frames * block_len;

        /* 1. De-interleave PCM into staging buffer */
        float *x0 = (float *)b->staging.mapped;
        memset(x0, 0, (size_t)C->e0.Ci * (size_t)ctx_samples * sizeof(float));
        int sample_off = ctx_start * block_len;
        for (int t = 0; t < ctx_samples; t++) {
            int si = sample_off + t;
            if (si >= n_samples) break;
            for (int c = 0; c < C->e0.Ci; c++) {
                int sc = (c < channels) ? c : 0;
                x0[(size_t)c * ctx_samples + t] = pcm[(size_t)si * channels + sc];
            }
        }

        /* 2. Record entire 71-dispatch DAC encode graph into ONE command buffer */
        if (pfn_vkResetCommandBuffer(b->cmd, 0) != VK_SUCCESS) { free(features); return TSAC_ERR_BACKEND; }
        VkCommandBufferBeginInfo cbbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (pfn_vkBeginCommandBuffer(b->cmd, &cbbi) != VK_SUCCESS) { free(features); return TSAC_ERR_BACKEND; }

        VkBuffer buf_cur = b->act[0].buf;
        VkBuffer buf_tmp = b->act[1].buf;
        VkBuffer buf_res = b->act[2].buf;

        size_t in_bytes = (size_t)C->e0.Ci * (size_t)ctx_samples * sizeof(float);
        VkBufferCopy cp_in = { 0, 0, (VkDeviceSize)in_bytes };
        pfn_vkCmdCopyBuffer(b->cmd, b->staging.buf, buf_tmp, 1, &cp_in);
        rec_barrier(b,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

        int step = 0;
        int cur_C = C->e0.Co;
        int cur_T = ctx_samples;

        /* encoder.block.0: Conv1d(ch -> 64, K=7, pad=3) */
        rec_conv1d(b, &step, buf_tmp, &C->e0, buf_cur,
                   cur_T, cur_T, 1, 1, C->e0.K / 2);

        /* 4 EncoderBlocks: 3 dilated ResidualUnits (d=1,3,9) + Snake + strided downsample */
        for (int blk = 0; blk < 4; blk++) {
            const VkEncBlock *B = &C->blk[blk];

            for (int u = 0; u < 3; u++) {
                const VkResUnit *RU = &B->ru[u];
                int dil = dilations[u];
                rec_snake(b, &step, buf_cur, RU->a0.buf, buf_tmp, cur_C, cur_T);
                rec_conv1d(b, &step, buf_tmp, &RU->c1, buf_res,
                           cur_T, cur_T, 1, dil, (RU->c1.K / 2) * dil);
                rec_snake(b, &step, buf_res, RU->a2.buf, buf_tmp, RU->c1.Co, cur_T);
                rec_conv1d(b, &step, buf_tmp, &RU->c3, buf_res,
                           cur_T, cur_T, 1, 1, RU->c3.K / 2);
                rec_add(b, &step, buf_res, buf_cur, buf_tmp, cur_C * cur_T);
                { VkBuffer sw = buf_cur; buf_cur = buf_tmp; buf_tmp = sw; }
            }

            if (B->a3_C > 0) {
                rec_snake(b, &step, buf_cur, B->a3.buf, buf_tmp, cur_C, cur_T);
                VkBuffer sw = buf_cur; buf_cur = buf_tmp; buf_tmp = sw;
            }

            int stride = B->stride;
            int pad = (B->down.K - stride) / 2;
            int nxt_T = cur_T / stride;
            rec_conv1d(b, &step, buf_cur, &B->down, buf_tmp,
                       cur_T, nxt_T, stride, 1, pad);
            { VkBuffer sw = buf_cur; buf_cur = buf_tmp; buf_tmp = sw; }
            cur_C = B->down.Co;
            cur_T = nxt_T;
        }

        /* encoder.block.5 (Snake) + encoder.block.6 (Conv1d 1024->1024, K=3) */
        if (C->e5_C > 0) {
            rec_snake(b, &step, buf_cur, C->e5_a.buf, buf_tmp, cur_C, cur_T);
            VkBuffer sw = buf_cur; buf_cur = buf_tmp; buf_tmp = sw;
        }
        rec_conv1d(b, &step, buf_cur, &C->e6, buf_tmp,
                   cur_T, cur_T, 1, 1, C->e6.K / 2);

        /* Copy encoded latent features back to staging */
        size_t out_bytes = (size_t)C->e6.Co * (size_t)cur_T * sizeof(float);
        rec_barrier(b,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy cp_out = { 0, 0, (VkDeviceSize)out_bytes };
        pfn_vkCmdCopyBuffer(b->cmd, buf_tmp, b->staging.buf, 1, &cp_out);
        rec_barrier(b,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);

        if (step > MAX_BATCH_DISPATCHES || pfn_vkEndCommandBuffer(b->cmd) != VK_SUCCESS) {
            free(features);
            return TSAC_ERR_BACKEND;
        }

        if (vk_submit_and_wait(b) != 0) {
            free(features);
            return TSAC_ERR_BACKEND;
        }

        const float *enc_out = (const float *)b->staging.mapped;
        int discard = batch_start - ctx_start;
        int n_d = rvq_dim < C->e6.Co ? rvq_dim : C->e6.Co;
        for (int f = 0; f < batch_frames && (discard + f) < cur_T; f++) {
            float *dst_f = features + (size_t)(batch_start + f) * rvq_dim;
            for (int d = 0; d < n_d; d++) {
                dst_f[d] = enc_out[(size_t)d * cur_T + (discard + f)];
            }
        }

        int pct = (int)((float)batch_end / (float)nf * 100.0f);
        if (pct > 100) pct = 100;
        fprintf(stderr, "%3u%%\r", pct);
        fflush(stderr);
    }
    fprintf(stderr, "\n");

    /* Residual Vector Quantization using frame-major L1-hot residuals */
    int *indices = (int *)calloc((size_t)nf * (size_t)n_codebooks, sizeof(int));
    if (!indices) { free(features); return TSAC_ERR_MEMORY; }
    float *residual = features; /* [nf][rvq_dim] in-place residual update */

    for (int cb = 0; cb < n_codebooks && cb < 12; cb++) {
        const VkRvqEncLayer *R = &C->rvq[cb];
        if (!R->in_proj_w || !R->out_proj_w || !R->cb_norm) continue;
        if (R->emb_dim <= 0 || R->emb_dim > 64) {
            free(indices);
            free(residual);
            return TSAC_ERR_MODEL;
        }

        float z_e[64], z_en[64];
        int ip_ci = R->ip_Ci < rvq_dim ? R->ip_Ci : rvq_dim;
        int op_co = R->op_Co < rvq_dim ? R->op_Co : rvq_dim;
        int emb_in = R->emb_dim < R->ip_Co ? R->emb_dim : R->ip_Co;
        int emb_out = R->emb_dim < R->op_Ci ? R->emb_dim : R->op_Ci;

        for (int f = 0; f < nf; f++) {
            float *res_f = residual + (size_t)f * rvq_dim;
            float n2 = 0.0f;
            memset(z_e, 0, (size_t)R->emb_dim * sizeof(float));
            for (int k = 0; k < emb_in; k++) {
                float sum = R->in_proj_b ? R->in_proj_b[k] : 0.0f;
                const float *wrow = R->in_proj_w + (size_t)k * R->ip_Ci;
                for (int d = 0; d < ip_ci; d++) sum += res_f[d] * wrow[d];
                z_e[k] = sum;
                n2 += sum * sum;
            }
            float inv = 1.0f / sqrtf(n2 + 1e-12f);
            for (int k = 0; k < R->emb_dim; k++) z_en[k] = z_e[k] * inv;

            int best = 0;
            float best_dot = -1e30f;
            for (int e = 0; e < R->vocab; e++) {
                const float *ce = R->cb_norm + (size_t)e * R->emb_dim;
                float dot = 0.0f;
                for (int k = 0; k < R->emb_dim; k++) dot += z_en[k] * ce[k];
                if (dot > best_dot) { best_dot = dot; best = e; }
            }
            indices[(size_t)f * n_codebooks + cb] = best;

            const float *emb = R->cb_data + (size_t)best * R->emb_dim;
            for (int d = 0; d < op_co; d++) {
                float sum = R->out_proj_b ? R->out_proj_b[d] : 0.0f;
                const float *wrow = R->out_proj_w + (size_t)d * R->op_Ci;
                for (int k = 0; k < emb_out; k++) sum += emb[k] * wrow[k];
                res_f[d] -= sum;
            }
        }
    }

    free(residual);
    *codebook_indices = indices;
    return TSAC_OK;
}

#include "vulkan_trf.inc"
