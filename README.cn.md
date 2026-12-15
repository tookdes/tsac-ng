# tsac-ng — 神经音频编解码器（多后端）

**tsac-ng v0.2.0** — 对 TSAC 神经音频编解码器的独立 C/C++ 重实现，兼容官方 `.tsac` / `.txc` 码流与 `.bin` 模型权重，并支持基于 **Vulkan Compute** 的跨平台 GPU 加速。

> **AI 辅助逆向与实现**：单人开发者配合 AI 编程助手从零重建。
> 容器格式、BF8/BF8L 量化、自适应算术编码器、Transformer 结构与 DAC 计算图均与官方 `tsac` 实测对齐（双向 **0 CRC32 错误**）。

## 兼容性状态

| 功能 | 状态 | 说明 |
|---------|:------:|-------|
| **普通模式 TSAC 解码（CPU + Vulkan）** | ✅ | 单声道/立体声与官方 `tsac` **0 CRC32 错误**对齐，已验证 3.15 小时完整录音（`977,205` 帧，9 码本，`B=128`） |
| **普通模式 TSAC 编码（CPU + Vulkan）** | ✅ | 多流 Vulkan Transformer 编码（自动扩展至最多 128 流）；生成码流可被官方 `tsac --cuda` 以 **0 CRC32 错误**解码 |
| **快速模式 TXC 编解码** | ✅ | 10-bit 定长打包 + CRC32（`0x04C11DB7`） |
| **BF8 / BF8L 量化与矩阵乘** | ✅ | 与 CPU 参考实现 `0-ULP` 对齐的 Vulkan Transformer 着色器 |
| **DAC 编解码器（CPU + Vulkan）** | ✅ | 64×64 共享内存 + 4×4 寄存器分块 GEMM（`conv1d` / `convt1d`），`batch=256`，预计算 RVQ LUT |
| **Transformer（12 层 GPT-2 + RoPE）** | ✅ | 8 个 Vulkan 计算着色器 + CPU 回退 |
| **自适应算术编码器** | ✅ | 精确 `get_freq` 与多流编解码对齐 |
| **CPU SIMD 后端** | ✅ | x86-64（AVX/AVX2/AVX-512）、ARM64（NEON/SVE）、RISC-V（RVV）与标量回退 |
| **Vulkan 后端** | ✅ | 运行时动态加载 `vulkan-1.dll` / `libvulkan.so`（无链接期 SDK 依赖），覆盖完整 DAC + 普通模式 Transformer 编解码 |
| **CUDA / HIP / LLVM 后端** | ⚠️ | 保留于仓库；当前主力 GPU 路径为 Vulkan |

## 实测性能（NVIDIA GeForce RTX 4070，Vulkan）

| 测试样本 | 模式 | 实测结果 |
|----------|------|----------|
| **3.15 小时单声道**（`977,205` 帧，9 码本，`B=128`） | 普通模式解码 | `[vk_trf_dec]` ~105s + `[vk_dac]`（`batch=256`）全程跑通，`6.69 kb/s`，峰值内存 `0.24 GB`，**0 CRC32 错误** |
| **30 秒单声道**（`B=128`） | 普通模式解码 | `2.07s–2.10s`，相对未分块 DAC 最大 FP32 误差 `1.31e-06`，**0 CRC32 错误** |
| **30 秒单声道**（`B=10`） | 普通模式编码 | 编码 `2.23s`；官方 `tsac --cuda` 解码 `2.30s`、自身 `--vulkan` 解码 `2.95s`，均 **0 CRC32 错误** |
| **2 秒立体声**（`B=1`） | 普通模式编码 | 编码 `1.13s`；官方 `tsac --cuda` 解码 `1.31s`、自身 `--vulkan` 解码 `1.37s`，均 **0 CRC32 错误** |

## 快速开始

### 编译（Linux / macOS）

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_VULKAN=ON
cmake --build . -j$(nproc)
```

### 编译（Windows，MSVC + Ninja）

```cmd
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_VULKAN=ON
ninja -C build
```

> **重新编译 GLSL 着色器**（仅在修改 `src/vulkan/shaders/*.comp` 时需要）：
> 仓库已内置预编译 SPIR-V 头文件（`src/vulkan/vulkan_shaders.h` 与 `src/vulkan/vulkan_trf_shaders.h`），如需重新生成：
> ```bash
> GLSLC=/path/to/glslc python scripts/compile_vk_shaders.py
> ```

### 使用示例

```bash
# 普通模式编码（Vulkan GPU，自动多流）
./tsac-ng --vulkan -m dac_mono_q8.bin -M tsac_mono_q8.bin c input.wav output.tsac

# 普通模式解码（Vulkan GPU）
./tsac-ng --vulkan -m dac_mono_q8.bin -M tsac_mono_q8.bin d input.tsac output.wav

# 快速模式编解码（跳过 Transformer）
./tsac-ng --vulkan -f -m dac_mono_q8.bin c input.wav output.txc
./tsac-ng --vulkan -f -m dac_mono_q8.bin d input.txc output.wav

# 纯 CPU 解码（去掉 --vulkan）
./tsac-ng -m dac_mono_q8.bin -M tsac_mono_q8.bin d input.tsac output.wav
```

## 后端状态

| 后端 | 构建 | 运行时 | 备注 |
|---------|:-----:|:-------:|-------|
| **Vulkan** | ✅ | ✅ | 主力 GPU 后端；完整 DAC + 普通模式 Transformer 编解码；运行时动态加载 |
| **CPU (x86-64)** | ✅ | ✅ | AVX/AVX2/AVX-512 自动调度 + 标量回退 |
| **CPU (ARM64)** | ✅ | ✅ | NEON + SVE 自动检测 |
| **CPU (RISC-V)** | ✅ | ✅ | RVV + 标量回退 |
| **CUDA** | ✅ | ⚠️ | SM 8.0+ |
| **HIP/ROCm** | ✅ | ⚠️ | gfx1030+ |
| **LLVM JIT** | ✅ | ⚠️ | 实验性 |

## 许可证

MIT

```
tsac-ng v0.2.0 — Copyright (c) 2026 Hope2333 (幽零小喵)
```
