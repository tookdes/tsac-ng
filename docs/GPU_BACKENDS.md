# Compute backends

| Selection | Build requirement | What it does |
|---|---|---|
| CPU (default) | CMake 3.20+, C11 | DAC and normal-mode entropy codec. |
| `--vulkan` | `-DUSE_VULKAN=ON`, Vulkan headers, runtime loader and compute driver | GPU DAC; new Normal streams use CPU entropy coding. |
| `--vulkan-transformer` (experimental) | Vulkan plus device resources for the Transformer | GPU DAC and Normal probability inference; range coding still runs on CPU. Implies `--vulkan`. |
| CUDA / HIP / LLVM | Not available in this build | Experiments retained in source. CMake rejects the corresponding `USE_*=ON` options. |

Use a portable CPU build unless every target machine supports AVX2 **and** FMA.
`-DTSAC_X86_AVX2=ON` opts into that baseline. Generic x86-64 builds using
GCC/Clang can dispatch selected DAC decoder kernels at runtime. Do not infer
automatic AVX-512, SVE or RVV acceleration from the presence of source files.
For cross builds, provide your own toolchain file; only an example
`cmake/Toolchain-riscv64.cmake` is included.

## Vulkan verification

Use a separate build directory to avoid testing old CMake settings. Check the
configure output for missing headers, then run the CLI with `-v --vulkan`.
Look for the intended hardware name after `[vk] GPU:` **and** `[vk_enc]`
or `[vk_dac]`. A loader, a software Vulkan driver or the requested CLI flag
alone does not establish hardware acceleration. Record any fallback separately.

Normal mode is sensitive to small probability differences. Stable `--vulkan`
uses CPU Transformer logs (`[trf_enc]` and `[trf_dec]`). If the CPU decode
cannot match the file CRC, a legacy Vulkan retry can recover the file only
if it verifies that CRC. Report such a retry separately.

For the opt-in path, look for `[vk_trf_enc]` or `[vk_trf_dec]` on top of
the GPU DAC diagnostics. The decoder can retry on CPU after a CRC mismatch;
recoverable resource or compatibility failures can also fall back to CPU
with a diagnostic. A lost device is an error, not a retry. A device limit
may reduce the number of parallel entropy streams on encode; a decoder must
honor the layout already stored in the file. No fallback or legacy retry
qualifies as a clean experimental interop pass.

Do not assume experimental streams will decode on a different driver or on CPU.
Keep the original audio and use the stable path for new files meant to be
portable. Fast mode bypasses the Transformer with either Vulkan option. See the
[hardware checklist](LOCAL_VALIDATION.md).

## Embedded shaders

The runtime uses precompiled SPIR-V arrays. Normal builds do not need
`glslc`. When changing the active shaders, regenerate the two headers from
the repository root and review the diff:

```sh
GLSLC=/path/to/glslc python3 scripts/compile_vk_shaders.py
git diff --stat -- src/vulkan/vulkan_shaders.h src/vulkan/vulkan_trf_shaders.h
```

The script lists four DAC and eight Transformer shaders. A standalone
`.comp` file not in its lists is not automatically compiled or dispatched.

Record `glslc --version` when regenerating. Different compiler builds can
change the generator ID or produce a different instruction stream; review
those changes and rerun interop on the new binaries before relying on them.
