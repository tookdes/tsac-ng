# C API

Include [tsac.h](../include/tsac.h). It is the authoritative public interface;
`src/` tensor layouts, parsers and backend helpers are internal and may change.

## File example

```c
#include "tsac.h"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: decode MODEL_DIR INPUT.tsac OUTPUT.wav\n");
        return 2;
    }
    TSACContext *ctx = tsac_init(TSAC_BACKEND_CPU, 1, argv[1]);
    if (!ctx) return 1;
    int ret = tsac_decompress_file(ctx, argv[2], argv[3]);
    tsac_free(ctx);
    if (ret != TSAC_OK) fprintf(stderr, "decode error: %d\n", ret);
    return ret == TSAC_OK ? 0 : 1;
}
```

## Lifecycle

- `tsac_init(backend, n_threads, model_path)` returns a context or NULL.
  Use `TSAC_BACKEND_CPU` or a configured `TSAC_BACKEND_VULKAN`.
  Pass a positive thread count. Use a directory containing the model pairs
  or an explicit DAC file matching the audio. With a directory, loading may
  occur on the first codec operation, so check that result too.
- `tsac_set_trf_model(ctx, path)` overrides the normal-mode Transformer path.
  Otherwise keep the matching `tsac_{mono,stereo}_q8.bin` next to the DAC.
- `tsac_set_vulkan_transformer(ctx, 1)` opts into experimental Normal GPU
  probability inference (check for `TSAC_OK`). Enabling requires an active
  Vulkan context or returns `TSAC_ERR_VK_UNAVAILABLE`. Pass 0 to restore the
  default GPU DAC with CPU entropy path. The opt-in option does not promise
  portability; see [backend notes](GPU_BACKENDS.md).
- `tsac_set_fast_mode(ctx, 1)` selects v0 encoding. Pass 0 for normal v1.
  The decoder determines the mode from the stream.
- Use separate contexts for simultaneous operations. Release the context with
  `tsac_free(ctx)` and each successful in-memory output with `tsac_free_buffer(ptr)`.

## Audio

`tsac_compress` takes interleaved 44,100 Hz float PCM, the sample count
**per channel**, one or two channels, output buffer and byte-count pointers,
and the codebook count. Use 1–9 for mono or 1–12 for joint stereo.
`tsac_decompress` accepts the full encoded byte buffer and returns interleaved
float PCM, sample count per channel and channel count.

`tsac_compress_file` and `tsac_decompress_file` operate on entire files, not
streams. The supported WAV formats are listed in the [README](../README.md).
Do not use input paths as output paths.

Check for `TSAC_OK` on each operation that returns an error code. Initialization
alone does not validate a bitstream. See [the format notes](ARCHITECTURE.md)
for padding and CRC scope and [troubleshooting](TROUBLESHOOTING.md) for diagnostics.
