#ifndef TSAC_VK_TRANSFORMER_PLAN_H
#define TSAC_VK_TRANSFORMER_PLAN_H

#include <stdint.h>

/* Matrix multiplication needs six storage buffers at once, and all
 * Transformer pipelines share that descriptor set layout. */
enum { VK_TRF_STORAGE_BINDINGS = 6 };

typedef struct {
    uint32_t max_storage_buffer_range;
    uint32_t max_per_stage_storage_buffers;
    uint32_t max_set_storage_buffers;
    uint32_t max_per_stage_resources;
} VkTrfPlanLimits;

/* Return the usable number of temporal streams, or zero if the device cannot
 * support the arrangement. Each independent channel multiplies the lane count.
 * A decoder must preserve the stream layout of the payload; only an encoder
 * that has not written a header yet may reduce its requested count. */
static inline int vk_trf_plan_streams(const VkTrfPlanLimits *limits,
                                      uint64_t largest_shared_binding,
                                      uint64_t largest_binding_per_lane,
                                      int requested_streams, int channel_streams,
                                      int allow_reduce)
{
    if (limits->max_per_stage_storage_buffers < VK_TRF_STORAGE_BINDINGS ||
        limits->max_set_storage_buffers < VK_TRF_STORAGE_BINDINGS ||
        limits->max_per_stage_resources < VK_TRF_STORAGE_BINDINGS ||
        largest_shared_binding > limits->max_storage_buffer_range ||
        !largest_binding_per_lane || requested_streams < 1 || channel_streams < 1)
        return 0;

    /* Divide instead of multiplying by requested streams. The range is for
     * each whole storage-buffer binding, not the sum of distinct bindings. */
    uint64_t capacity = limits->max_storage_buffer_range /
                        largest_binding_per_lane / (uint64_t)channel_streams;
    if ((uint64_t)requested_streams <= capacity)
        return requested_streams;
    return allow_reduce ? (int)capacity : 0;
}

#endif
