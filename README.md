# tsac-ng

[中文](README.cn.md) · [API](docs/API.md) · [File format](docs/ARCHITECTURE.md) · [Hardware validation](docs/LOCAL_VALIDATION.md)

tsac-ng is a C/C++ implementation of [Fabrice Bellard's TSAC](https://bellard.org/tsac/), a **lossy** audio codec. It reads and writes FBAZ streams with the TSAC Q8 models. The reference executable is not required at runtime. This is an independent project developed using AI-assisted reverse engineering, not an official TSAC distribution.

## Build and test

Use CMake 3.20+ and a C11 toolchain. Run from the repository root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
cmake --install build --prefix ./stage --config Release
```

For GPU acceleration, install Vulkan headers and a working driver, then add `-DUSE_VULKAN=ON` to the configure step. If headers are missing, check the configure warning: a CPU-only build does **not** test Vulkan. Windows users can use the same commands from a Visual Studio developer shell; append `.exe` to the executable and look under `build/Release/` for multi-config builds. See [backend notes](docs/GPU_BACKENDS.md).

## Get the weights

No weights are bundled or fetched by CMake. Use a POSIX shell with curl or wget and sha256sum or shasum:

```sh
sh scripts/download_models.sh ./models/tsac
```

The script checks each existing or downloaded file against [four pinned digests](scripts/models.sha256) before accepting it. The [model release](https://github.com/Hope2333/tsac-ng/releases/expanded_assets/v0.1.0-models) also supports manual download. Keep the filenames unchanged. See [sources and notices](THIRD_PARTY.md).

## Use

Input: RIFF/WAVE, 44,100 Hz, mono or stereo, integer PCM (8/16/24/32 bits) or float32. Resample other inputs first. Decoded WAV is float32; the last block can contain padding up to a 512-sample boundary. Use different input and output paths.

```sh
# Normal mode (CPU). A model directory lets the codec choose the channel pair.
./build/tsac-ng -m ./models/tsac c input.wav audio.tsac
./build/tsac-ng -m ./models/tsac d audio.tsac decoded.wav

# Fast mode. Decoding detects the mode from the header, not the extension.
./build/tsac-ng -f -m ./models/tsac c input.wav fast.txc
./build/tsac-ng -m ./models/tsac d fast.txc fast.wav

# Explicit mono files and Vulkan DAC, with diagnostics
./build/tsac-ng -v --vulkan -m ./models/tsac/dac_mono_q8.bin -M ./models/tsac/tsac_mono_q8.bin c mono.wav mono.tsac
```

Place options **before** the command: `c` compresses, `d` decompresses, `t` round-trips WAV to WAV. `-q N` sets 1–9 codebooks for mono or 1–12 for joint stereo (default: maximum). `-T N` sets CPU thread count. `-s`, `-c` and `--batch_size` are not supported; this is not a full CLI replacement for Bellard's utility.

## What to verify

- **Normal (v1)** uses a Transformer, range coding and a CRC32 over decoded codebook indices. A decode succeeds only if the reconstructed indices pass the checksum. A matching CRC does not certify sample-identical WAV output.
- **Fast (v0)** uses 10-bit packed indices, no Transformer and **no CRC**. Preserve a separate file digest if integrity matters.
- **CPU** is the default. Use `--vulkan` for GPU DAC with the portable CPU Normal entropy path. On decode, it can retry legacy GPU-written streams only after a CPU CRC mismatch.
- **`--vulkan-transformer` is experimental.** It also runs the Normal Transformer on Vulkan; range coding is still on CPU. Use it only to test on specific drivers. GPU-written streams may fail CRC on CPU or other GPUs. Keep the source and use `--vulkan` without the experimental flag when sharing or archiving. Fast mode does not use a Transformer.
- **CUDA, HIP and LLVM** are research code, not selectable production backends.
- The file API buffers the full PCM. For 977,205 mono blocks that buffer alone needs 2,001,315,840 bytes (1.86 GiB). Earlier `max_memory` values estimated model storage, not process peaks. Measure wall time and peak memory on your own system; historical benchmarks are not guarantees for this build.

Use the [local checklist](docs/LOCAL_VALIDATION.md) before relying on cross-device interoperability. Keep the original audio. For diagnostics see [troubleshooting](docs/TROUBLESHOOTING.md).

## License

[MIT](LICENSE) · Copyright (c) 2026 Hope2333 (幽零小喵). [Third-party notices and provenance](THIRD_PARTY.md).
