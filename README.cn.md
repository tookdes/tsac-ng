# tsac-ng

[English](README.md) · [API](docs/API.md) · [码流格式](docs/ARCHITECTURE.md) · [实机验证](docs/LOCAL_VALIDATION.md)

tsac-ng 是 [Fabrice Bellard 的 TSAC](https://bellard.org/tsac/) **有损音频编解码器**的独立 C/C++ 实现。项目通过 AI 辅助逆向分析开发，可搭配 TSAC Q8 权重读写 FBAZ 码流。运行时无需原版可执行文件，本项目也不是官方发行版。

## 编译和测试

需要 CMake 3.20+ 及 C11 工具链。从仓库根目录运行：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
cmake --install build --prefix ./stage --config Release
```

需要 GPU 加速时先安装 Vulkan 头文件和驱动，再给第一条命令加上 `-DUSE_VULKAN=ON`。若配置阶段提示找不到头文件，构建成功也不代表包含 Vulkan。Windows 可在 Visual Studio 开发者终端使用相同命令；多配置生成器通常输出到 `build/Release/tsac-ng.exe`。另见[后端说明](docs/GPU_BACKENDS.md)。

## 下载模型

代码仓库不含权重，CMake 不会自动下载。在 POSIX shell 中运行下列命令，需安装 curl 或 wget，以及 sha256sum 或 shasum：

```sh
sh scripts/download_models.sh ./models/tsac
```

脚本会按[固定的 SHA-256 清单](scripts/models.sha256)核验现有文件和新下载的文件。也可从[上游发布页](https://github.com/Hope2333/tsac-ng/releases/expanded_assets/v0.1.0-models)手动下载四个文件并保留原名。详见[来源与授权说明](THIRD_PARTY.md)。

## 使用

输入要求：44,100 Hz 的单声道或双声道 RIFF/WAVE，整数 PCM（8/16/24/32 位）或 32 位浮点。其他采样率请先转换。解码输出为 32 位浮点 WAV，最后一块可能补齐到 512 个采样点的整数倍。请分别指定输入和输出路径。

```sh
# 普通模式，CPU。传入目录后按声道选模型。
./build/tsac-ng -m ./models/tsac c input.wav audio.tsac
./build/tsac-ng -m ./models/tsac d audio.tsac decoded.wav

# 快速模式。解码按文件头识别模式，不依赖扩展名。
./build/tsac-ng -f -m ./models/tsac c input.wav fast.txc
./build/tsac-ng -m ./models/tsac d fast.txc fast.wav

# 明确指定单声道权重，使用 Vulkan 加速 DAC 并显示诊断信息
./build/tsac-ng -v --vulkan -m ./models/tsac/dac_mono_q8.bin -M ./models/tsac/tsac_mono_q8.bin c mono.wav mono.tsac
```

选项放在命令前：`c` 压缩，`d` 解压，`t` 将 WAV 压缩后再解压回 WAV。`-q N` 指定码本数，单声道 1–9、联合立体声 1–12，默认取上限。`-T N` 设置 CPU 线程数。不支持 `-s`、`-c` 或 `--batch_size`，与原版命令行并非完全兼容。

## 兼容性与性能边界

- **普通模式（v1）**使用 Transformer 和区间编码。解码只有在码本索引通过 CRC32 校验后才算成功。校验通过不代表输出 WAV 逐采样一致。
- **快速模式（v0）**仅按 10 位打包索引，不用 Transformer，**没有 CRC**。需要检查文件完整性时请另存摘要。
- 默认使用 **CPU**。`--vulkan` 默认同时启用 GPU DAC 与 GPU 普通模式 Transformer 前向推理（区间编解码仍在 CPU），遇到可恢复的设备或容量限制时会自动回退到 CPU。
- **如需最高跨驱动兼容性**，可加 `--vulkan --no-vulkan-transformer` 仅加速 DAC、普通模式强制走 CPU 熵编解码（解码遇到 CPU CRC 不匹配时仍可用 Vulkan 重试旧码流）。Fast 模式不使用 Transformer。
- CUDA、HIP、LLVM 代码仅供研究，当前不能选用。
- 文件接口会缓冲整段 PCM。以 977,205 帧单声道为例，仅 PCM 缓冲就需要 2,001,315,840 字节（1.86 GiB）。旧版输出的 `max_memory` 是按模型大小推算的数字，不是进程峰值。速度和峰值请在目标机器实测。

跨设备使用前请按[实机清单](docs/LOCAL_VALIDATION.md)验证，务必保留原始音频。另见[排查指南](docs/TROUBLESHOOTING.md)。

## 许可证

[MIT](LICENSE) · Copyright (c) 2026 Hope2333 (幽零小喵)。[第三方声明与来源](THIRD_PARTY.md)。
