/* Optional CPU integration check. Both model files must come from the caller. */
#include "model_loader.h"
#include "tsac_transformer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: test_transformer dac.bin tsac.bin\n");
        return 2;
    }
    DACModel dac = {0};
    TSACTransformer tf = {0};
    enum { FRAMES = 3, BOOKS = 2 };
    const int indices[FRAMES * BOOKS] = {0, 87, 431, 1023, 602, 5};
    uint8_t *payload = NULL;
    size_t size = 0;
    uint32_t crc = 0;
    int *decoded = NULL;
    int frames = 0;
    int status = 1;

    int ret = model_loader_load(argv[1], &dac);
    if (ret != TSAC_OK) goto done;
    ret = tsac_transformer_load_file(&tf, argv[2], dac.tensors, dac.n_tensors);
    if (ret != TSAC_OK) goto done;
    ret = tsac_normal_encode(indices, FRAMES, BOOKS, &tf, &payload, &size, &crc);
    if (ret != TSAC_OK || !payload || !size) goto done;

    ret = tsac_normal_decode(payload, size, &tf, FRAMES, BOOKS, 1, 1, 1,
                             crc, 1, &decoded, &frames);
    if (ret != TSAC_OK || frames != FRAMES || !decoded ||
        memcmp(decoded, indices, sizeof(indices)) != 0) goto done;
    free(decoded);
    decoded = NULL;
    frames = -1;

    ret = tsac_normal_decode(payload, size, &tf, FRAMES, BOOKS, 1, 1, 1,
                             crc ^ 1U, 1, &decoded, &frames);
    if (ret != TSAC_ERR_CRC || decoded || frames != 0) goto done;
    status = 0;
done:
    if (status) fprintf(stderr, "Transformer round-trip or CRC check failed (code %d)\n", ret);
    free(decoded);
    free(payload);
    tsac_transformer_free(&tf);
    model_loader_free(&dac);
    return status;
}
