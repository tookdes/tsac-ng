# tsac-ng — Neural Audio Codec (Multi-Backend)

**tsac-ng v0.2.0** — Standalone, clean-room C/C++ reimplementation of the TSAC neural audio codec, compatible with official `.tsac` / `.txc` bitstreams and `.bin` model weights, accelerated on GPU via **Vulkan Compute**.

> **AI-Assisted Reverse Engineering**: Built by a single developer working with AI coding assistants.
> Container format, BF8/BF8L quantization, adaptive range coder, Transformer architecture, and DAC graph were verified directly against official `tsac` outputs (0 CRC32 error bidirectional parity).
>
> Relationship to TSAC: Same bitstream and model compatibility, zero shared code — a from-scratch reimplementation.

## Compatibility Status

| Feature | Status | Notes |
|---------|:------:|-------|
| **Normal-mode TSAC decode (CPU + Vulkan)** | ✅ | **0 CRC32 error** against official `tsac` on mono & stereo, verified up to 3.15h (`977,205` frames, 9 codebooks, `B=128`) |
| **Normal-mode TSAC encode (CPU + Vulkan)** | ✅ | Multi-stream Vulkan Transformer encoder (`B` auto-scaled up to 128); bitstreams decode cleanly in official `tsac --cuda` with **0 CRC32 error** |
| **Fast-mode TXC encode/decode** | ✅ | 10-bit fixed-width bit packing + CRC32 (`0x04C11DB7`) |
| **BF8 / BF8L dequantization & GEMM** | ✅ | Exact BF8L quantization/dequantization parity (`0-ULP` Transformer shaders vs CPU reference) |
| **DAC decoder & encoder (CPU + Vulkan)** | ✅ | 64×64 shared-memory + 4×4 register-tiled GEMM Vulkan `conv1d` / `convt1d`, `batch=256`, precomputed RVQ LUT |
| **Transformer (12L GPT-2 + RoPE)** | ✅ | 8 Vulkan compute shaders (`trf_accum_cb`, `trf_layernorm`, `trf_quant_bf8l`, `trf_mm_bf8l`, `trf_rope_kv`, `trf_attn`, `trf_elem`, `trf_softmax`) + CPU fallback |
| **Adaptive range coder** | ✅ | Exact `get_freq` + multi-stream encoder/decoder parity |
| **CPU SIMD backends** | ✅ | x86-64 (AVX/AVX2/AVX-512), ARM64 (NEON/SVE), RISC-V (RVV) with scalar fallback |
| **Vulkan backend** | ✅ | Runtime-loaded (`vulkan-1.dll` / `libvulkan.so`, no link-time SDK dependency); full DAC + Normal-mode Transformer encode & decode |
| **CUDA / HIP / LLVM backends** | ⚠️ | Present in tree; primary active GPU path is Vulkan |

## Verified Benchmarks (NVIDIA GeForce RTX 4070, Vulkan)

| Workload | Mode | Command | Result |
|----------|------|---------|--------|
| **3.15h mono** (`977,205` frames, 9 cb, `B=128`) | Normal decode | `tsac-ng --vulkan -m dac_mono_q8.bin -M tsac_mono_q8.bin d in.tsac out.wav` | `~105s` Transformer + DAC (`batch=256`), `6.69 kb/s`, `0.24 GB` peak RAM, **0 CRC32 error** |
| **30s mono** (`B=128`) | Normal decode | `tsac-ng --vulkan ... d in.tsac out.wav` | `2.07s–2.10s`, max FP32 diff `1.31e-06` vs untiled DAC, **0 CRC32 error** |
| **30s mono** (`B=10`) | Normal encode | `tsac-ng --vulkan -m dac_mono_q8.bin -M tsac_mono_q8.bin c in.wav out.tsac` | `2.23s` encode; decoded by official `tsac --cuda` (`2.30s`) & `tsac-ng --vulkan` (`2.95s`) with **0 CRC32 error** |
| **2s stereo** (`B=1`) | Normal encode | `tsac-ng --vulkan -m dac_stereo_q8.bin -M tsac_stereo_q8.bin c in.wav out.tsac` | `1.13s` encode; decoded by official `tsac --cuda` (`1.31s`) & `tsac-ng --vulkan` (`1.37s`) with **0 CRC32 error** |

## Quick Start

### Build (Linux / macOS)

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_VULKAN=ON
cmake --build . -j$(nproc)
```

### Build (Windows, MSVC + Ninja)

```cmd
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_VULKAN=ON
ninja -C build
```

> **Recompiling GLSL shaders** (only needed if you edit `src/vulkan/shaders/*.comp`):
> Pre-compiled SPIR-V C headers (`src/vulkan/vulkan_shaders.h` and `src/vulkan/vulkan_trf_shaders.h`) are checked into the repo. To regenerate them using `glslc`:
> ```bash
> GLSLC=/path/to/glslc python scripts/compile_vk_shaders.py
> ```

### Usage

```bash
# Normal-mode encode (Vulkan GPU, auto multi-stream)
./tsac-ng --vulkan -m dac_mono_q8.bin -M tsac_mono_q8.bin c input.wav output.tsac

# Normal-mode decode (Vulkan GPU)
./tsac-ng --vulkan -m dac_mono_q8.bin -M tsac_mono_q8.bin d input.tsac output.wav

# Fast-mode encode / decode (no Transformer)
./tsac-ng --vulkan -f -m dac_mono_q8.bin c input.wav output.txc
./tsac-ng --vulkan -f -m dac_mono_q8.bin d input.txc output.wav

# CPU-only decode (omit --vulkan)
./tsac-ng -m dac_mono_q8.bin -M tsac_mono_q8.bin d input.tsac output.wav
```

## Backend Status

| Backend | Build | Runtime | Notes |
|---------|:-----:|:-------:|-------|
| **Vulkan** | ✅ | ✅ | Primary GPU backend; full DAC + Normal-mode Transformer encode & decode; runtime `dlopen`/`LoadLibrary` |
| **CPU (x86-64)** | ✅ | ✅ | AVX/AVX2/AVX-512 auto-dispatch + scalar fallback |
| **CPU (ARM64)** | ✅ | ✅ | NEON + SVE auto-detect |
| **CPU (RISC-V)** | ✅ | ✅ | RVV + scalar fallback |
| **CUDA** | ✅ | ⚠️ | SM 8.0+, Runtime API |
| **HIP/ROCm** | ✅ | ⚠️ | gfx1030+, ROCm |
| **LLVM JIT** | ✅ | ⚠️ | Experimental |

## Architecture

```
Normal Mode:
  PCM WAV ──▶ DAC Encoder (Conv1d + Snake + RVQ) ──▶ Codebook Indices
                                                          │
                                                          ▼
  .tsac   ◀── Adaptive Range Coder ◀── 12L BF8L Transformer (RoPE)

  .tsac   ──▶ Adaptive Range Coder ──▶ 12L BF8L Transformer (RoPE)
                                                          │
                                                          ▼
  PCM WAV ◀── DAC Decoder (RVQ + 4× ResBlock + ConvT1d) ◀─ Codebook Indices
```

## Project Structure

```
tsac-ng/
├── src/
│   ├── main.c                   # CLI (compatible with official tsac)
│   ├── tsac_codec.c             # Codec API, WAV I/O, normal/fast dispatch
│   ├── tsac_helpers.inc         # Normal-mode encode/decode pipeline & Vulkan routing
│   ├── tsac_normal_decode.c     # CPU normal-mode Transformer + range coder
│   ├── tsac_transformer.c       # 12L GPT-2 Transformer (BF8L + RoPE)
│   ├── range_coder.c            # Adaptive range coder (multi-stream)
│   ├── txc_format.c             # .tsac / .txc container parser & CRC32
│   ├── model_loader.c           # .bin model loader (BF8 / BF8L / FP32)
│   ├── cpu_decoder.c            # CPU DAC decoder/encoder + SIMD kernels
│   ├── vulkan/
│   │   ├── vulkan_arch.c        # Vulkan runtime loader + tiled GEMM DAC encode/decode
│   │   ├── vulkan_trf.inc       # Vulkan multi-stream Transformer encode/decode
│   │   ├── vulkan_shaders.h     # Embedded SPIR-V headers (DAC)
│   │   ├── vulkan_trf_shaders.h # Embedded SPIR-V headers (Transformer)
│   │   └── shaders/*.comp       # GLSL 450 compute shaders (12 shaders)
│   ├── cuda/                    # CUDA backend
│   ├── llvm/                    # LLVM JIT backend (experimental)
│   ├── arch/arm/                # ARM NEON + SVE
│   └── arch/riscv/              # RISC-V RVV
├── hip/                         # HIP/ROCm backend
├── scripts/
│   └── compile_vk_shaders.py    # GLSL -> SPIR-V -> C header generator
├── include/                     # Public headers
└── cmake/                       # Cross-compilation toolchains
```

## CLI Reference

```
tsac-ng [options] c|d|t infile outfile

Options (compatible with official tsac):
  --vulkan, --cuda, --hip, --llvm   GPU/accelerator backend
  -q, --n_codebooks n               Codebooks (1-12 stereo, 1-9 mono, default=max)
  -T n                              Thread count (default=1)
  -v                                Verbose mode (batch_size, progress, bitrate)
  -h, --help                        Show help
  -s, --separate_channels           Stereo as dual mono
  -c, --channels n                  Force channel count
  -f, --fast                        Fast mode (skip Transformer)
  -m, --model path                  DAC model file path
  -M, --trf_model path              Transformer model file path
  --batch_size n                    Batch size (default=auto)
```

## License

MIT

```
tsac-ng v0.2.0 — Copyright (c) 2026 Hope2333 (幽零小喵)
```
