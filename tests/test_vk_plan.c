/* Device properties are simulated here; no Vulkan calls or driver needed. */
#include "vulkan/vk_transformer_plan.h"

#include <stdio.h>

#define MIB (UINT64_C(1024) * 1024)
#define CHECK(label, want, result) do {                         \
    int actual = (result);                                     \
    if (actual != (want)) {                                    \
        fprintf(stderr, "%s: expected %d, got %d\n", label,    \
                (want), actual);                               \
        return 1;                                              \
    }                                                          \
} while (0)

int main(void)
{
    /* Official mono/stereo geometry: 12 layers, 1024 slots, 512 BF16
     * entries in each slot, and one separate storage binding for K or V. */
    const uint64_t lane = 12 * MIB;
    const uint64_t embeddings = 24 * MIB;
    const VkTrfPlanLimits typical = {128 * MIB, 6, 6, 6};
    CHECK("encoder shrinks 128 requested streams", 10,
          vk_trf_plan_streams(&typical, embeddings, lane, 128, 1, 1));
    CHECK("decoder retains ten streams", 10,
          vk_trf_plan_streams(&typical, embeddings, lane, 10, 1, 0));
    CHECK("decoder never reshapes eleven streams", 0,
          vk_trf_plan_streams(&typical, embeddings, lane, 11, 1, 0));
    CHECK("two independent channels share lane capacity", 5,
          vk_trf_plan_streams(&typical, embeddings, lane, 5, 2, 0));
    CHECK("two independent channels cannot retain six streams", 0,
          vk_trf_plan_streams(&typical, embeddings, lane, 6, 2, 0));

    VkTrfPlanLimits caps = {24 * MIB, 6, 6, 6};
    CHECK("binding equal to max range is allowed", 2,
          vk_trf_plan_streams(&caps, embeddings, lane, 2, 1, 0));
    caps.max_storage_buffer_range--;
    CHECK("shared embedding binding must fit too", 0,
          vk_trf_plan_streams(&caps, embeddings, lane, 1, 1, 1));
    CHECK("one lane must fit, including channel count", 0,
          vk_trf_plan_streams(&caps, 18 * MIB, lane, 1, 2, 1));

    caps = typical;
    caps.max_per_stage_storage_buffers = 5;
    CHECK("six storage bindings per stage are required", 0,
          vk_trf_plan_streams(&caps, embeddings, lane, 1, 1, 1));
    caps = typical;
    caps.max_set_storage_buffers = 5;
    CHECK("six storage bindings per descriptor set are required", 0,
          vk_trf_plan_streams(&caps, embeddings, lane, 1, 1, 1));
    caps = typical;
    caps.max_per_stage_resources = 5;
    CHECK("six total resources per stage are required", 0,
          vk_trf_plan_streams(&caps, embeddings, lane, 1, 1, 1));

    caps = typical;
    caps.max_storage_buffer_range = UINT32_MAX;
    CHECK("near four GiB without overflowing byte count", 341,
          vk_trf_plan_streams(&caps, embeddings, lane, 342, 1, 1));
    CHECK("not limited to the automatic policy cap", 341,
          vk_trf_plan_streams(&caps, embeddings, lane, 341, 1, 0));
    puts("PASS: Vulkan Transformer stream planning");
    return 0;
}
