/* model_loader.c — model loader for tsac-ng. */
#include "model_loader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define MAGIC_HDR 0x23f4aefbU
#define MAGIC_TNS 0x23f4aefaU

/* Load a .bin model file into a DACModel structure. */
int model_loader_load(const char *path, DACModel *model)
{
    if (!path || !model) return TSAC_ERR_PARAM;

    FILE *f = fopen(path, "rb");
    if (!f) return TSAC_ERR_FILE;

    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return TSAC_ERR_FILE; }
    long fsize = ftell(f);
    if (fsize < 8) { fclose(f); return TSAC_ERR_FORMAT; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return TSAC_ERR_FILE; }

    uint8_t *buf = (uint8_t *)malloc((size_t)fsize);
    if (!buf) { fclose(f); return TSAC_ERR_MEMORY; }
    if (fread(buf, 1, (size_t)fsize, f) != (size_t)fsize) {
        free(buf);
        fclose(f);
        return TSAC_ERR_FILE;
    }
    fclose(f);

    /* Verify header */
    uint32_t magic = 0, type = 0;
    memcpy(&magic, buf, 4);
    memcpy(&type, buf + 4, 4);
    (void)type;
    if (magic != MAGIC_HDR) { free(buf); return TSAC_ERR_FORMAT; }

    /* Find JSON end */
    long json_end = 8;
    while (json_end < fsize && buf[json_end] != '}') json_end++;
    if (json_end >= fsize) { free(buf); return TSAC_ERR_FORMAT; }
    json_end++;

    /* Scan for all tensor magic offsets */
    long *tensor_offsets = NULL;
    int n_tensors = 0;
    int cap_tensors = 0;
    for (long pos = json_end; pos <= fsize - 4; pos++) {
        uint32_t m = 0;
        memcpy(&m, buf + pos, 4);
        if (m == MAGIC_TNS) {
            if (n_tensors >= cap_tensors) {
                int new_cap = cap_tensors ? cap_tensors * 2 : 64;
                long *tmp = (long *)realloc(tensor_offsets, (size_t)new_cap * sizeof(long));
                if (!tmp) {
                    free(tensor_offsets);
                    free(buf);
                    return TSAC_ERR_MEMORY;
                }
                tensor_offsets = tmp;
                cap_tensors = new_cap;
            }
            tensor_offsets[n_tensors++] = pos;
            pos += 3; /* skip known magic bytes */
        }
    }

    if (n_tensors == 0) {
        free(tensor_offsets);
        free(buf);
        return TSAC_ERR_FORMAT;
    }

    /* Allocate tensors */
    model->n_tensors = n_tensors;
    model->tensors = (DACTensor *)calloc((size_t)n_tensors, sizeof(DACTensor));
    if (!model->tensors) {
        model->n_tensors = 0;
        free(tensor_offsets);
        free(buf);
        return TSAC_ERR_MEMORY;
    }

    /* Read each tensor with strict bounds validation */
    for (int i = 0; i < n_tensors; i++) {
        DACTensor *t = &model->tensors[i];
        long pos = tensor_offsets[i];
        long next_start = (i + 1 < n_tensors) ? tensor_offsets[i + 1] : fsize;

        if (next_start < pos || next_start - pos < 16) {
            model_loader_free(model);
            free(tensor_offsets);
            free(buf);
            return TSAC_ERR_FORMAT;
        }

        uint32_t m = 0, f1 = 0, nd = 0, nl = 0;
        memcpy(&m,  buf + pos, 4); pos += 4;
        memcpy(&f1, buf + pos, 4); pos += 4;
        memcpy(&nd, buf + pos, 4); pos += 4;
        memcpy(&nl, buf + pos, 4); pos += 4;

        if (nd > 8 || (size_t)(next_start - pos) < (size_t)nd * 4 + (size_t)nl) {
            model_loader_free(model);
            free(tensor_offsets);
            free(buf);
            return TSAC_ERR_FORMAT;
        }

        t->ndims = (int)nd;
        for (uint32_t d = 0; d < nd; d++) {
            uint32_t v = 0;
            memcpy(&v, buf + pos, 4);
            pos += 4;
            t->dims[d] = (int)v;
        }

        size_t name_bytes = nl < 127 ? (size_t)nl : 127;
        memcpy(t->name, buf + pos, name_bytes);
        t->name[name_bytes] = '\0';
        pos += (long)nl;

        long data_bytes = next_start - pos;
        if (data_bytes < 0 || data_bytes > INT32_MAX) {
            model_loader_free(model);
            free(tensor_offsets);
            free(buf);
            return TSAC_ERR_FORMAT;
        }
        t->data_size = (int)data_bytes;
        if (t->data_size > 0) {
            t->data = (uint8_t *)malloc((size_t)t->data_size);
            if (!t->data) {
                model_loader_free(model);
                free(tensor_offsets);
                free(buf);
                return TSAC_ERR_MEMORY;
            }
            memcpy(t->data, buf + pos, (size_t)t->data_size);
        }
        t->nc_type = f1 & 0xFFFFU;
        if (t->nc_type == 0) {
            t->elem_size = 4;
        } else if (t->nc_type == 1 || t->nc_type == 2) {
            t->elem_size = 2;
        } else {
            t->elem_size = 1;
        }
    }

    free(tensor_offsets);
    free(buf);
    return TSAC_OK;
}

/* Release all memory held by a DACModel. */
void model_loader_free(DACModel *model)
{
    if (!model || !model->tensors) return;
    for (int i = 0; i < model->n_tensors; i++)
        free(model->tensors[i].data);
    free(model->tensors);
    model->tensors = NULL;
    model->n_tensors = 0;
}
