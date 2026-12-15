/* tsac-ng command-line interface */
#include "tsac.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "main_helpers.inc"

static void print_usage(const char *prog)
{
    fprintf(stderr,
        "tsac-ng version %s\n"
        "usage: %s [options] c|d|t infile outfile\n"
        "  c    compress 44100 Hz mono/stereo WAV (PCM 8/16/24/32, float32)\n"
        "  d    decompress TSAC/TXC to 44100 Hz float32 WAV\n"
        "  t    compress then decompress\n\n"
        "  --vulkan                request Vulkan GPU (DAC + Transformer; default CPU)\n"
        "  --no-vulkan-transformer disable Vulkan Transformer (keep Vulkan DAC + CPU Normal)\n"
        "  --vulkan-transformer    explicitly enable Vulkan Transformer; implies --vulkan\n"
        "  -T n                    CPU thread count (default 1)\n"
        "  -q --n_codebooks n      encoder quality: 1-9 mono, 1-12 stereo (default max)\n"
        "  -f --fast               skip Transformer when encoding; decode auto-detects\n"
        "  -m --model path         matching DAC .bin file or model directory\n"
        "  -M --trf_model path     Transformer file (default next to DAC)\n"
        "  -v                      verbose mode\n"
        "  -h --help               show help\n", tsac_version(), prog);
}

static int positive_integer(const char *s, int max, int *out)
{
    char *end = NULL;
    errno = 0;
    long n = strtol(s, &end, 10);
    if (errno || !*s || *end || n < 1 || n > max) return 0;
    *out = (int)n;
    return 1;
}

static int roundtrip(TSACContext *ctx, const char *infile, const char *outfile, int quality)
{
#ifdef _WIN32
    char dir[MAX_PATH + 1], path[MAX_PATH + 1];
    DWORD len = GetTempPathA(sizeof(dir), dir);
    /* uUnique == 0 creates and reserves a distinct file for this invocation. */
    if (!len || len >= sizeof(dir) || !GetTempFileNameA(dir, "tsc", 0, path))
        return TSAC_ERR_FILE;
#else
    char path[] = "/tmp/tsac_rt_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return TSAC_ERR_FILE;
    if (close(fd) != 0) { remove(path); return TSAC_ERR_FILE; }
#endif
    int ret = tsac_compress_file(ctx, infile, path, quality);
    if (ret == TSAC_OK) ret = tsac_decompress_file(ctx, path, outfile);
    if (remove(path) != 0) fprintf(stderr, "Warning: cannot remove temporary file '%s'\n", path);
    return ret;
}

int main(int argc, char **argv)
{
    TSACBackend backend = TSAC_BACKEND_CPU;
    int n_threads = 1, quality = 0, verbose = 0, fast = 0;
    int vulkan_transformer = -1;
    const char *model = NULL, *trf = NULL;
    enum { OPT_VULKAN_TRANSFORMER = 256, OPT_NO_VULKAN_TRANSFORMER = 257 };
    static const struct option long_opts[] = {
        {"cuda", no_argument, 0, 0}, {"hip", no_argument, 0, 0},
        {"vulkan", no_argument, 0, 0}, {"llvm", no_argument, 0, 0},
        {"vulkan-transformer", no_argument, 0, OPT_VULKAN_TRANSFORMER},
        {"no-vulkan-transformer", no_argument, 0, OPT_NO_VULKAN_TRANSFORMER},
        {"help", no_argument, 0, 'h'}, {"fast", no_argument, 0, 'f'},
        {"n_codebooks", required_argument, 0, 'q'},
        {"separate_channels", no_argument, 0, 's'},
        {"channels", required_argument, 0, 'c'},
        {"model", required_argument, 0, 'm'},
        {"trf_model", required_argument, 0, 'M'},
        {"batch_size", required_argument, 0, 1},
        {0, 0, 0, 0}
    };
    int idx = 0, opt;
    while ((opt = getopt_long(argc, argv, "+T:q:vhsc:fm:M:", long_opts, &idx)) != -1) {
        switch (opt) {
        case 0:
            if (strcmp(long_opts[idx].name, "vulkan")) {
                fprintf(stderr, "Error: --%s is unsupported; use CPU or --vulkan\n", long_opts[idx].name);
                return 1;
            }
            backend = TSAC_BACKEND_VULKAN;
            break;
        case OPT_VULKAN_TRANSFORMER:
            backend = TSAC_BACKEND_VULKAN;
            vulkan_transformer = 1;
            break;
        case OPT_NO_VULKAN_TRANSFORMER:
            vulkan_transformer = 0;
            break;
        case 's': case 'c': case 1:
            fprintf(stderr, "Error: %s is not supported by this build\n",
                    opt == 's' ? "--separate_channels" : opt == 'c' ? "--channels" : "--batch_size");
            return 1;
        case 'T':
            if (!positive_integer(optarg, INT_MAX, &n_threads)) {
                fputs("Error: -T requires a positive thread count\n", stderr);
                return 1;
            }
            break;
        case 'q':
            if (!positive_integer(optarg, 12, &quality)) {
                fputs("Error: -q requires 1-9 mono or 1-12 stereo\n", stderr);
                return 1;
            }
            break;
        case 'v': verbose = 1; break;
        case 'f': fast = 1; break;
        case 'm': model = optarg; break;
        case 'M': trf = optarg; break;
        default: print_usage(argv[0]); return opt == 'h' ? 0 : 1;
        }
    }
    if (argc - optind != 3 || strlen(argv[optind]) != 1 || !strchr("cdt", argv[optind][0]) ||
        (model && !*model) || (trf && !*trf)) {
        print_usage(argv[0]);
        return 1;
    }
    char cmd = argv[optind][0];
    const char *input = argv[optind + 1], *output = argv[optind + 2];
    if (cmd == 'd' && quality) {
        fputs("Error: -q only applies to encoding\n", stderr);
        return 1;
    }
    if (verbose) {
        fprintf(stderr, "tsac-ng v%s, requested backend: %s, CPU threads: %d\n",
                tsac_version(), backend == TSAC_BACKEND_VULKAN ? "Vulkan" : "CPU", n_threads);
        fprintf(stderr, "%c: %s -> %s\n", cmd, input, output);
        if (model) fprintf(stderr, "DAC path: %s\n", model);
        if (trf) fprintf(stderr, "Transformer path: %s\n", trf);
    }
    TSACContext *ctx = tsac_init(backend, n_threads, model);
    if (!ctx) { fputs("Error: failed to initialize codec\n", stderr); return 1; }
    tsac_set_fast_mode(ctx, fast);
    int ret = TSAC_OK;
    if (vulkan_transformer >= 0) {
        ret = tsac_set_vulkan_transformer(ctx, vulkan_transformer);
        /* tsac_init() already reports the fallback when Vulkan is unavailable. */
        if (ret == TSAC_ERR_VK_UNAVAILABLE) ret = TSAC_OK;
    }
    if (ret == TSAC_OK && trf) ret = tsac_set_trf_model(ctx, trf);
    if (ret == TSAC_OK) {
        if (cmd == 'c') ret = tsac_compress_file(ctx, input, output, quality);
        else if (cmd == 'd') ret = tsac_decompress_file(ctx, input, output);
        else ret = roundtrip(ctx, input, output, quality);
    }
    tsac_free(ctx);
    if (ret != TSAC_OK) {
        const char *why = ret == TSAC_ERR_CRC ? "CRC mismatch; verify the file and models or try its original encoder build" :
                          ret == TSAC_ERR_FILE ? "file read/write failed" :
                          ret == TSAC_ERR_MODEL ? "missing or incompatible model" :
                          ret == TSAC_ERR_FORMAT ? "unsupported or incomplete format" :
                          ret == TSAC_ERR_VK_UNAVAILABLE ? "Vulkan Transformer unavailable" :
                          ret == TSAC_ERR_VK_DEVICE_LOST ? "Vulkan device lost; retry without Vulkan if the stream is CPU-compatible" :
                          "operation failed";
        fprintf(stderr, "Error: %s (code %d)\n", why, ret);
        return 1;
    }
    if (verbose) fputs("Success.\n", stderr);
    return 0;
}
