/* Official DAC files: a length-prefixed JSON header, then typed tensors. */
#include "model_loader.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC_HDR 0x23f4aefbU
#define MAGIC_TNS 0x23f4aefaU

/* Calculate storage, not just element count: grouped BF8 includes alignment
 * padding and BF16 scales. Do not search for tensor magic inside weights. */
static int tensor_size(DACTensor *t)
{
    uint64_t count = 1;
    for (int i = 0; i < t->ndims; i++) {
        if (t->dims[i] < 1) return 0;
        count *= (unsigned)t->dims[i];
        if (count > INT_MAX / sizeof(float)) return 0;
    }
    if (t->nc_type == 0 || t->nc_type == 1) {
        t->elem_size = t->nc_type == 0 ? 4 : 2;
        return (int)(count * t->elem_size);
    }
    if (t->nc_type != 11 && t->nc_type != 14) return 0;
    unsigned group = t->nc_type == 11 ? 32 : 256;
    if (t->ndims != 3 || t->dims[0] % group) return 0;
    uint64_t values = (count + 255) & ~UINT64_C(255);
    uint64_t padded = (t->dims[1] + 7u) & ~7u;
    uint64_t scales = (uint64_t)t->dims[2] * (t->dims[0] / group) * padded;
    t->elem_size = 1;
    return (int)(values + scales * 2);
}

static int shape(DACModel *m, const char *name, int a, int b, int c, int fp32)
{
    const DACTensor *t = dac_model_find(m, name);
    return t && (!fp32 || t->nc_type == 0) &&
           t->ndims == (c ? 3 : b ? 2 : 1) &&
           t->dims[0] == a && t->dims[1] == b && t->dims[2] == c;
}

static int conv(DACModel *m, const char *prefix, int a, int k, int c, int transpose, int fp32)
{
    char name[128];
    snprintf(name, sizeof(name), "%s.weight_v", prefix);
    if (!shape(m, name, a, k, c, fp32)) return 0;
    snprintf(name, sizeof(name), "%s.weight_g", prefix);
    if (!shape(m, name, 1, 1, c, 1)) return 0;
    snprintf(name, sizeof(name), "%s.bias", prefix);
    return shape(m, name, transpose ? a : c, 0, 0, 1);
}

/* CPU and Vulkan kernels consume this exact graph. Verify dimensions and
 * float-only inputs before accepting a model, including every RVQ stage. */
static int valid_graph(DACModel *m, int ch)
{
    if ((ch != 1 && ch != 2) ||
        !conv(m, "encoder.block.0", ch, 7, 64, 0, 0) ||
        !shape(m, "encoder.block.5.alpha", 1024, 1, 1, 1) ||
        !conv(m, "encoder.block.6", 1024, 3, 1024, 0, 0) ||
        !conv(m, "decoder.model.0", 1024, 7, 1536, 0, 0) ||
        !shape(m, "decoder.model.5.alpha", 96, 1, 1, 1) ||
        !conv(m, "decoder.model.6", 96, 7, ch, 0, 0)) return 0;

    char name[100];
    static const int kernels[] = {4, 8, 16, 16};
    for (int dec = 0; dec <= 1; dec++) {
        const char *prefix = dec ? "decoder.model" : "encoder.block";
        for (int b = 0; b < 4; b++) {
            int width = dec ? 768 >> b : 64 << b;
            int kernel = kernels[dec ? 3 - b : b];
            snprintf(name, sizeof(name), "%s.%d.block.%d", prefix, b + 1, dec ? 1 : 4);
            if (!conv(m, name, width, kernel, width * 2, dec, 0)) return 0;
            snprintf(name, sizeof(name), "%s.%d.block.%d.alpha", prefix, b + 1, dec ? 0 : 3);
            if (!shape(m, name, dec ? width * 2 : width, 1, 1, 1)) return 0;
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 4; j++) {
                    snprintf(name, sizeof(name), "%s.%d.block.%d.block.%d%s",
                             prefix, b + 1, i + (dec ? 2 : 0), j, j % 2 ? "" : ".alpha");
                    if (j % 2) {
                        if (!conv(m, name, width, j == 1 ? 7 : 1, width, 0, 0)) return 0;
                    } else if (!shape(m, name, width, 1, 1, 1)) return 0;
                }
            }
        }
    }
    for (int i = 0; i < (ch == 1 ? 9 : 12); i++) {
        snprintf(name, sizeof(name), "quantizer.quantizers.%d.codebook.weight", i);
        if (!shape(m, name, 8, 1024, 0, 1)) return 0;
        snprintf(name, sizeof(name), "quantizer.quantizers.%d.in_proj", i);
        if (!conv(m, name, 1024, 1, 8, 0, 0)) return 0;
        snprintf(name, sizeof(name), "quantizer.quantizers.%d.out_proj", i);
        if (!conv(m, name, 8, 1, 1024, 0, 1)) return 0;
    }
    return 1;
}

/* Read a scalar from the flat official DAC metadata header. */
static int header_value(const char *json, const char *key, const char *value)
{
    const char *p = strstr(json, key);
    if (!p) return 0;
    p += strlen(key);
    p += strspn(p, " \r\n\t");
    if (*p++ != ':') return 0;
    p += strspn(p, " \r\n\t");
    if (strncmp(p, value, strlen(value))) return 0;
    p += strlen(value);
    p += strspn(p, " \r\n\t");
    return *p == ',' || *p == '}';
}

int model_loader_load(const char *path, DACModel *model)
{
    if (!path || !model) return TSAC_ERR_PARAM;
    FILE *f = fopen(path, "rb");
    if (!f) return TSAC_ERR_FILE;
    int ret = TSAC_ERR_FORMAT;
    DACModel tmp = {0};
    uint32_t hdr[2];
    if (fseek(f, 0, SEEK_END) != 0) goto done;
    long length = ftell(f);
    if (length < 8 || fseek(f, 0, SEEK_SET) != 0 ||
        fread(hdr, 4, 2, f) != 2 || hdr[0] != MAGIC_HDR ||
        hdr[1] > (unsigned long)(length - 8)) goto done;
    char json[4096];
    if (hdr[1] >= sizeof(json) || fread(json, 1, hdr[1], f) != hdr[1]) goto done;
    json[hdr[1]] = '\0';
    int channels = header_value(json, "\"channels\"", "1") ? 1 :
                   header_value(json, "\"channels\"", "2") ? 2 : 0;
    if (!channels || !header_value(json, "\"type\"", "\"dac\"") ||
        !header_value(json, "\"n_codebooks\"", channels == 1 ? "9" : "12")) goto done;
    tmp.tensors = (DACTensor *)calloc(DAC_MAX_PARAMS, sizeof(DACTensor));
    if (!tmp.tensors) { ret = TSAC_ERR_MEMORY; goto done; }
    while (ftell(f) != length) {
        uint32_t meta[4];
        if (tmp.n_tensors >= DAC_MAX_PARAMS || fread(meta, 4, 4, f) != 4 ||
            meta[0] != MAGIC_TNS || meta[2] < 1 || meta[2] > 3 ||
            meta[3] < 1 || meta[3] >= sizeof(tmp.tensors[0].name)) goto done;
        DACTensor *t = &tmp.tensors[tmp.n_tensors++];
        t->nc_type = meta[1] & 0xffffU;
        t->ndims = (int)meta[2];
        if (fread(t->dims, 4, meta[2], f) != meta[2] ||
            fread(t->name, 1, meta[3], f) != meta[3] ||
            memchr(t->name, 0, meta[3]) || dac_model_find(&tmp, t->name) != t) goto done;
        t->data_size = tensor_size(t);
        long pos = ftell(f);
        if (pos < 0 || !t->data_size || t->data_size > length - pos) goto done;
        t->data = (uint8_t *)malloc((size_t)t->data_size);
        if (!t->data) { ret = TSAC_ERR_MEMORY; goto done; }
        if (fread(t->data, 1, (size_t)t->data_size, f) != (size_t)t->data_size) goto done;
    }
    if (!valid_graph(&tmp, channels)) { ret = TSAC_ERR_MODEL; goto done; }
    *model = tmp;
    fclose(f);
    return TSAC_OK;
done:
    if (ferror(f)) ret = TSAC_ERR_FILE;
    fclose(f);
    model_loader_free(&tmp);
    return ret;
}

void model_loader_free(DACModel *model)
{
    if (!model || !model->tensors) return;
    for (int i = 0; i < model->n_tensors; i++) free(model->tensors[i].data);
    free(model->tensors);
    model->tensors = NULL;
    model->n_tensors = 0;
}
