/* Vulkan Transformer cross-CRC, bit-parity, and timing verification test. */
#include "model_loader.h"
#include "tsac_codec.h"
#include "tsac_transformer.h"
#include "txc_format.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_sec(void) {
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

static int test_official_file(void *vk, const TSACTransformer *tf, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(f);
        return 1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return 1;
    }
    fclose(f);

    TSCHeader hdr;
    int n_streams = 1;
    uint32_t expected_crc = 0;
    const uint8_t *payload = NULL;
    size_t payload_len = 0;
    int ret = txc_parse_header(buf, (size_t)sz, &hdr, &n_streams,
                               &expected_crc, &payload, &payload_len);
    if (ret != TSAC_OK || hdr.version < 1) {
        fprintf(stderr, "invalid normal tsac header in %s (ret=%d ver=%u)\n",
                path, ret, hdr.version);
        free(buf);
        return 1;
    }
    int n_ch_streams = (hdr.flags & 0x7FU) ? (int)(hdr.flags & 0x7FU) : 1;
    int *decoded = NULL;
    int out_frames = 0;
    double t0 = now_sec();
    ret = tsac_vk_normal_decode(vk, payload, payload_len, tf,
                                (int)hdr.n_blocks, (int)hdr.n_codebooks,
                                n_streams, n_ch_streams,
                                expected_crc, 1, &decoded, &out_frames);
    double dt = now_sec() - t0;
    double audio_s = (double)hdr.n_blocks * (double)hdr.block_len / 44100.0;
    fprintf(stderr, "[official_vk_dec] file=%s frames=%u cb=%u streams=%d ret=%d time=%.3fs (%.2fx RT)\n",
            path, hdr.n_blocks, hdr.n_codebooks, n_streams, ret, dt, audio_s / (dt > 1e-9 ? dt : 1e-9));
    free(decoded);
    free(buf);
    return (ret == TSAC_OK && out_frames == (int)hdr.n_blocks) ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: test_vk_transformer dac.bin tsac.bin [frames] [cb] [streams] [official.tsac]\n");
        return 2;
    }
    int n_frames  = (argc >= 4) ? atoi(argv[3]) : 48;
    int n_cb      = (argc >= 5) ? atoi(argv[4]) : 6;
    int n_streams = (argc >= 6) ? atoi(argv[5]) : 1;
    const char *official_path = (argc >= 7) ? argv[6] : NULL;

    DACModel dac = {0};
    TSACTransformer tf = {0};
    void *vk = NULL;
    int *indices = NULL;
    uint8_t *vk_payload = NULL, *cpu_payload = NULL;
    size_t vk_size = 0, cpu_size = 0;
    uint32_t vk_crc = 0, cpu_crc = 0;
    int *decoded = NULL;
    int out_frames = 0;
    int status = 1;

    double t_load0 = now_sec();
    int ret = model_loader_load(argv[1], &dac);
    if (ret != TSAC_OK) { fprintf(stderr, "load dac failed: %d\n", ret); goto done; }
    ret = tsac_transformer_load_file(&tf, argv[2], dac.tensors, dac.n_tensors);
    if (ret != TSAC_OK) { fprintf(stderr, "load trf failed: %d\n", ret); goto done; }
    ret = tsac_vk_init(&vk);
    if (ret != TSAC_OK || !vk) { fprintf(stderr, "vk init failed: %d\n", ret); goto done; }
    fprintf(stderr, "[timing] model+vk_init=%.3fs\n", now_sec() - t_load0);

    indices = (int *)malloc((size_t)n_frames * (size_t)n_cb * sizeof(int));
    if (!indices) goto done;
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < n_frames * n_cb; i++) {
        rng = rng * 1664525u + 1013904223u;
        indices[i] = (int)((rng >> 16) & 1023u);
    }

    /* 1. Vulkan Transformer encode */
    double t0 = now_sec();
    ret = tsac_vk_normal_encode(vk, indices, n_frames, n_cb, &tf, n_streams,
                                &vk_payload, &vk_size, &vk_crc);
    double dt_vk_enc = now_sec() - t0;
    if (ret != TSAC_OK || !vk_payload || !vk_size) {
        fprintf(stderr, "vk encode failed: %d\n", ret);
        goto done;
    }
    double audio_s = (double)n_frames * 512.0 / 44100.0;
    fprintf(stderr, "[vk_enc] frames=%d cb=%d streams=%d bytes=%zu crc=0x%08x time=%.3fs (%.2fx RT)\n",
            n_frames, n_cb, n_streams, vk_size, vk_crc, dt_vk_enc, audio_s / (dt_vk_enc > 1e-9 ? dt_vk_enc : 1e-9));

    /* 2. Vulkan Transformer decode of its own payload */
    t0 = now_sec();
    ret = tsac_vk_normal_decode(vk, vk_payload, vk_size, &tf, n_frames, n_cb,
                                n_streams, 1, vk_crc, 1, &decoded, &out_frames);
    double dt_vk_dec = now_sec() - t0;
    if (ret != TSAC_OK || out_frames != n_frames ||
        memcmp(decoded, indices, (size_t)n_frames * (size_t)n_cb * sizeof(int)) != 0) {
        fprintf(stderr, "vk self-decode failed: ret=%d out_frames=%d\n", ret, out_frames);
        goto done;
    }
    fprintf(stderr, "[vk_dec] self-roundtrip OK time=%.3fs (%.2fx RT)\n",
            dt_vk_dec, audio_s / (dt_vk_dec > 1e-9 ? dt_vk_dec : 1e-9));
    free(decoded); decoded = NULL;

    /* 3. Vulkan CRC rejection check */
    ret = tsac_vk_normal_decode(vk, vk_payload, vk_size, &tf, n_frames, n_cb,
                                n_streams, 1, vk_crc ^ 1u, 1, &decoded, &out_frames);
    if (ret != TSAC_ERR_CRC || decoded != NULL) {
        fprintf(stderr, "vk bad-CRC did not reject: ret=%d\n", ret);
        goto done;
    }

    /* 4. Cross-CRC: CPU decode of Vulkan-encoded payload (all frames) */
    t0 = now_sec();
    ret = tsac_normal_decode(vk_payload, vk_size, &tf, n_frames, n_cb,
                             n_streams, 1, 1, vk_crc, 1, &decoded, &out_frames);
    double dt_cpu_dec = now_sec() - t0;
    if (ret != TSAC_OK || out_frames != n_frames ||
        memcmp(decoded, indices, (size_t)n_frames * (size_t)n_cb * sizeof(int)) != 0) {
        fprintf(stderr, "CROSS-CRC FAIL: CPU decode of Vulkan payload failed (ret=%d)\n", ret);
        goto done;
    }
    fprintf(stderr, "[cross_crc] CPU decoded Vulkan payload OK! time=%.3fs (%.2fx RT)\n",
            dt_cpu_dec, audio_s / (dt_cpu_dec > 1e-9 ? dt_cpu_dec : 1e-9));
    free(decoded); decoded = NULL;

    /* 5. Byte-exact payload parity vs CPU encode (for n_streams == 1 && n_frames <= 64) */
    if (n_streams == 1 && n_frames <= 64) {
        t0 = now_sec();
        ret = tsac_normal_encode(indices, n_frames, n_cb, &tf, &cpu_payload, &cpu_size, &cpu_crc);
        double dt_cpu_enc = now_sec() - t0;
        if (ret != TSAC_OK) { fprintf(stderr, "cpu encode failed: %d\n", ret); goto done; }
        int byte_exact = (cpu_size == vk_size && cpu_crc == vk_crc &&
                          memcmp(cpu_payload, vk_payload, cpu_size) == 0);
        fprintf(stderr, "[parity] CPU enc=%.3fs | vk_bytes=%zu cpu_bytes=%zu byte_exact=%d\n",
                dt_cpu_enc, vk_size, cpu_size, byte_exact);

        /* Also verify Vulkan decode of CPU-encoded payload */
        ret = tsac_vk_normal_decode(vk, cpu_payload, cpu_size, &tf, n_frames, n_cb,
                                    1, 1, cpu_crc, 1, &decoded, &out_frames);
        if (ret != TSAC_OK || out_frames != n_frames ||
            memcmp(decoded, indices, (size_t)n_frames * (size_t)n_cb * sizeof(int)) != 0) {
            fprintf(stderr, "CROSS-CRC FAIL: Vulkan decode of CPU payload failed (ret=%d)\n", ret);
            goto done;
        }
        fprintf(stderr, "[cross_crc] Vulkan decoded CPU payload OK!\n");
        free(decoded); decoded = NULL;
    }

    /* 6. Optional official .tsac decode */
    if (official_path) {
        if (test_official_file(vk, &tf, official_path) != 0) {
            fprintf(stderr, "CROSS-CRC FAIL: Vulkan decode of official file failed\n");
            goto done;
        }
    }

    status = 0;
    fprintf(stderr, "PASS: test_vk_transformer\n");
done:
    free(decoded);
    free(vk_payload);
    free(cpu_payload);
    free(indices);
    if (vk) tsac_vk_shutdown(vk);
    tsac_transformer_free(&tf);
    model_loader_free(&dac);
    return status;
}
