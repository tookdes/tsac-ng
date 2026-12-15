/* Exercise the actual internal dispatch table without adding library API. */
#include "../src/cpu_decoder.c"

#define CHECK(c) do { if (!(c)) { \
    fprintf(stderr, "CPU dispatch check failed at line %d: %s\n", __LINE__, #c); return 1; \
} } while (0)

static int check_convolution(CPUOps ops) {
    /* Non-vector widths and K=7 test both padded edges and channel tails.
     * Exactly representable binary fractions avoid ISA-specific rounding. */
    enum { T = 19, K = 7, CI = 17, CO = 7 };
    float x[CI*T], w[CO*CI*K], bias[CO], expected[CO*T*2], actual[CO*T*2];
    for (int i = 0; i < CI*T; i++) x[i] = (float)(i%13 - 6) / 8;
    for (int i = 0; i < CO*CI*K; i++) w[i] = (float)(i%17 - 8) / 16;
    for (int i = 0; i < CO; i++) bias[i] = (float)(i+1) / 4;

    for (int k = 1; k <= K; k += K-1) {
        conv1d_s(expected, x, w, bias, T, k, CI, CO);
        conv1d_parallel(ops.conv1d, actual, x, w, bias, T, k, CI, CO, 3);
        for (int i = 0; i < CO*T; i++) CHECK(actual[i] == expected[i]);
    }
    convt1d_s(expected, x, w, T, 2*T, 4, CI, CO, 2);
    convt1d_parallel(ops.conv_transpose1d, actual, x, w, T, 2*T, 4, CI, CO, 2, 3);
    for (int i = 0; i < CO*T*2; i++) CHECK(actual[i] == expected[i]);

    /* A bias must be applied once, not once per SIMD lane. */
    memset(w, 0, sizeof(w));
    ops.conv1d(actual, x, w, bias, T, K, CI, CO);
    for (int i = 0; i < CO*T; i++) CHECK(actual[i] == bias[i/T]);
    return 0;
}

int main(void) {
    CPUOps ops = get_ops();
    const char *name = cpu_simd_name();
    printf("DAC dispatch: %s\n", name);
#ifdef TSAC_X86_KERNELS
    CHECK((ops.conv1d == conv1d_avx) == !strcmp(name, "AVX+FMA"));
    CHECK((ops.conv1d == conv1d_avx2) == !strcmp(name, "AVX2+FMA"));
#ifdef __AVX512F__
    CHECK((ops.conv1d == conv1d_avx512) == !strcmp(name, "AVX-512F"));
#else
    CHECK(strcmp(name, "AVX-512F"));
#endif
#else
    CHECK(ops.conv1d == conv1d_s);
#endif
    CHECK((ops.conv1d == conv1d_s) == !strcmp(name, "scalar"));
    CHECK(!check_convolution(ops));

    /* Independently check the [channel][time] activation layout across
     * worker boundaries. In-place activation is used by the encoder. */
    float x[4096], y[4096];
    const float alpha[4] = { 0.2f, 0.5f, 1.0f, 1.5f };
    for (int i = 0; i < 4096; i++) x[i] = y[i] = (float)(i%31 - 15) / 10;
    snake_parallel(x, x, alpha, 4096, 4, 1);
    snake_parallel(y, y, alpha, 4096, 4, 3);
    for (int i = 0; i < 4096; i++) CHECK(fabsf(x[i] - y[i]) <= 1e-6f);
    return 0;
}
