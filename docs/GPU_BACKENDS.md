# Compute backends

| Selection | Build requirement | What it does |
|---|---|---|
| CPU (default) | CMake 3.20+, C11 | DAC and normal-mode entropy codec. |
| `--vulkan` | `-DUSE_VULKAN=ON`, Vulkan headers, runtime loader and compute driver | GPU DAC, with CPU entropy coding by default. |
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

The normal-mode Transformer supplies probabilities to a range coder. Small
floating-point differences can change the decoded symbols. Using CPU entropy
coding avoids depending on unverified GPU arithmetic for new files. If a
legacy file needs a Vulkan entropy retry, verify its CRC and record the retry;
do not count it as a clean CPU decode. See [local validation](LOCAL_VALIDATION.md).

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
