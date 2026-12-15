# 本机验收：Windows RTX 4070 / Linux RX 6900 XT

以下步骤可直接交给两台机器上的本地 Agent。任务只读本机已安装的工具和模型，用合成音频测试本次构建。**不上传录音、模型或日志，不替换已有程序，不改驱动、系统配置或原始音频。** 缺工具时记为未测。两机使用同一提交，分别记录实际的 GPU 和驱动版本。

## 1. 准备

- 从仓库根目录执行。需要 CMake 3.20+、C11 工具链、Vulkan 头文件和驱动、Python 3.8+。以下路径均为示例，换成本地实际路径。构建目录和输出目录应为新的空闲路径。
- 设置 `MODELS` 为含四个 Q8 权重的本地目录。脚本按 `scripts/models.sha256` 校验，**不会下载**。只有单声道权重时追加 `--mono-only`，记录立体声未测。
- `BELLARD` 指向本机已有的[原版 TSAC](https://bellard.org/tsac/)程序，保留其配套权重与库。没有就删掉整组 `--bellard 路径`，标记「官方互通未测」。脚本不替你安装、下载、查找或运行其他版本。Linux AMD 上原版用 CPU，Windows NVIDIA 上原版默认也用 CPU，有可用的 CUDA 环境时另开新目录追加一次 `--bellard-cuda` 验证（只用于原版）。两台机器上的 **tsac-ng 均测 CPU 与 Vulkan**，不依赖 CUDA 或 ROCm。
- 每条命令都要检查退出码。构建阶段找不到 Vulkan 头文件、没有匹配的 GPU 或缺少模型时先排除环境问题，不能把回落到 CPU 的结果当作 GPU 通过。

## 2. 分别构建并运行稳定路径

本节对比纯 CPU 与 `--vulkan`（GPU DAC + CPU Normal 熵编解码），不运行实验 Transformer。GitHub Actions 只编译后端并运行无模型测试，不能替代这里的验收。

**Windows，RTX 4070**：从 Visual Studio 开发者 PowerShell 运行。以下按 Visual Studio 多配置目录布局；Ninja 输出一般不带 `Release` 子目录。

```powershell
$MODELS = 'D:\TSAC\models'
$BELLARD = 'D:\TSAC\official\tsac.exe'
git rev-parse HEAD
Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion
cmake -S . -B build-check -DUSE_VULKAN=ON "-DTSAC_TEST_MODEL_DIR=$MODELS"
if ($LASTEXITCODE) { throw "配置失败" }
cmake --build build-check --config Release --parallel
if ($LASTEXITCODE) { throw "编译失败" }
ctest --test-dir build-check -C Release --output-on-failure --no-tests=error
if ($LASTEXITCODE) { throw "CTest 失败" }
ctest --test-dir build-check -C Release -R '^transformer_mono$' --output-on-failure --no-tests=error
if ($LASTEXITCODE) { throw "CRC 验收未通过" }
py -3 scripts/validate_local.py --ng .\build-check\Release\tsac-ng.exe --models $MODELS --gpu '4070' --bellard $BELLARD --out "$env:TEMP\tsac-4070-a"
if ($LASTEXITCODE) { throw "互通检查失败，保留日志" }
```

**Linux，RX 6900 XT**：在普通用户终端运行。若 `vulkaninfo` 未安装，另行记录驱动和物理设备名。

```sh
set -e
MODELS="$HOME/tsac/models"
BELLARD="$HOME/tsac/official/tsac"
git rev-parse HEAD
if command -v vulkaninfo >/dev/null; then vulkaninfo --summary; fi
cmake -S . -B build-check -DCMAKE_BUILD_TYPE=Release -DUSE_VULKAN=ON -DTSAC_TEST_MODEL_DIR="$MODELS"
cmake --build build-check --config Release --parallel
ctest --test-dir build-check -C Release --output-on-failure --no-tests=error
ctest --test-dir build-check -C Release -R '^transformer_mono$' --output-on-failure --no-tests=error
python3 scripts/validate_local.py --ng ./build-check/tsac-ng --models "$MODELS" --gpu '6900' --bellard "$BELLARD" --out /tmp/tsac-6900-a
```

驱动若只显示 GPU 代号，先用系统工具确认设备身份，再把 `--gpu` 修改为该设备的唯一名称片段。不得用 llvmpipe、软件渲染器或集成显卡代替目标卡。**未传 `--gpu` 就不测 Vulkan。**

## 3. 另测实验 Vulkan Transformer

实验测试与稳定结果分开保存、分开汇报。先通过稳定路径，核验四个权重的 SHA-256，再用同一套命令和工具链配置新目录 `build-vk-test`，额外加 `-DTSAC_TEST_VULKAN_TRANSFORMER=ON`。构建后运行：

```sh
ctest --test-dir build-vk-test -C Release -R '^vk_transformer_(mono|stereo)$' --output-on-failure --no-tests=error
```

短测试用随机索引输入，单声道和联合立体声各 16 帧 / q6 / 单流，检查 Vulkan 自解、错误 CRC 拒绝、以及 CPU ↔ Vulkan 两个方向的码本索引和 CRC。相同流布局的字节一致性仅供诊断。必须在日志中核对实体 GPU；llvmpipe 等软件驱动的结果须单列。

- **CLI 互通矩阵：** 用 `build-vk-test` 里的二进制运行第 2 节 Python 命令，换全新输出目录，追加 `--vulkan-transformer`。脚本以 `vk-trf` 实验后端代替 `vk`，Normal 必须真正使用 GPU Transformer，任何 CPU 回退都不算通过。可再用 `--max-quality` 测默认码本上限。
- **流数边界：** 配置再加 `-DTSAC_TEST_VULKAN_TRANSFORMER_LONG=ON` 后，运行 `ctest --test-dir build-vk-test -C Release -L vulkan-transformer-long --output-on-failure --no-tests=error`。单声道、联合立体声各检查 1024 帧单流和 1025 帧双流，使用 q1 控制耗时。前者检查恰好满上下文，后者检查多流的尾帧；反向 CPU 单流在 1025 帧时还跨过上下文重填。短 CTest 未覆盖这些边界。
- **CLI 确认头部实际流数：** 需要验证支持两条流的实体卡时，在实验 Python 命令分别加 `--blocks 1024 --require-vulkan-streams 1`、`--blocks 1025 --require-vulkan-streams 2`，各用新输出目录；慢机器可增加 `--timeout 3600`。未要求精确值时，设备按资源上限减少流数不算失败，但不能把单流产物当作已测双流。有容量限制时报告实际流数。

短测试失败时先报告具体方向和 CRC，不用稳定路径成功替代实验结果。GPU Transformer 只做概率推理，区间编解码仍在 CPU。

## 4. 通过标准

1. 稳定 CTest 不能跳过 `transformer_mono`。它先核对索引，再只改变传给解码器的预期 CRC，错误校验必须返回失败。不要修改文件或拿损坏码流测试原版程序。Fast v0 没有 CRC；实验测试单列见第 3 节。
2. `scripts/validate_local.py` 默认用 44.1 kHz、16 位、每声道 48 × 512 个采样点的合成信号，q6 分别测单声道和联合立体声，普通 v1 和 Fast v0。各启用的编码器产物均交给各启用的解码器。可用 `--max-quality` 测默认上限（单声道 9、联合立体声 12），`--blocks 300` 测跨 DAC 批次。只统计实际执行的组合。
3. 每次正常编解码均须退出 0，产物非空，文件头、声道、采样率和采样帧数正确。稳定 Vulkan 和实验 Vulkan 都必须出现目标 `[vk] GPU:` 与对应的 `[vk_enc]` 或 `[vk_dac]`。稳定 Normal（包括使用 Vulkan DAC）必须出现 `[trf_enc]` 或 `[trf_dec]`；实验 Normal 必须出现 `[vk_trf_enc]` 或 `[vk_trf_dec]`。Fast 不应出现任何 Transformer 日志。CRC 错误、旧版重试、回退均不算本轮干净互通。
4. 波形必须有限且每声道 RMS 大于 `1e-4`；立体声合成音还须分别在左声道检出 440 Hz、右声道检出 659 Hz，左右交换即不合格。仅对同一码流的 `tsac-ng` CPU ↔ Vulkan 结果执行 RMSE ≤ `0.001`、最大绝对差 ≤ `0.01` 的严格波形门槛（满幅 1）。原版比较仍核对上述格式、CRC（Normal）、声道顺序和非静音条件，RMSE 和峰差只报告，不按这两个数中止矩阵。不要求不同编码器写出相同字节，也不要求有损解码等于原始 PCM。
5. 遇到失败即停，未执行的组合标为未测。每条命令的日志保存在新输出目录内；超时也保留已捕获日志。`--timeout SECONDS` 可调整单条命令的默认 1800 秒。报告只需错误摘要，不带私人路径。

### 已有的独立双声道 Fast 文件

若本机已有用户信任的短 v0 样本（原版独立编码的两个单声道，左右内容彼此不同、均非静音，不超过 4096 块），给 Python 命令追加 `--dual-fast 文件路径`，换用新输出目录。只解码，不要求 tsac-ng 支持 `-s` 编码。脚本检查模式和码本、按两条流计算帧数、逐声道 RMS、左右差值 RMS > `1e-4`，并与已启用的其他解码器对比。有原版时对比左右差值信号核对顺序，相关性不足时不判定为通过；没有原版则不能仅凭两边不相同断言顺序正确。没有合适样本记为未测，不上传个人音频。

## 5. 两机互解

两机确认使用相同的模型 SHA-256 后，将 Windows/MSVC 与 Linux/GCC 各自成功生成的每份普通码流都在对方机器解码。本机 Fast 通过不能替代这一步。只将上述合成音的 `cpu-*.tsac`、`cpu-*.txc`、`vk-*.tsac`、`vk-*.txc` （实验用 `vk-trf-*` 文件名）以及有的话 `bellard-*.tsac`、`bellard-*.txc` 经用户批准的方式复制到对方单独的目录，保留文件名。没有获批的传输方式就暂不跨机。两方参数（`--blocks`、`--mono-only`、`--max-quality`）必须一致。稳定和实验目录分开交换，实验用 `--vulkan-transformer` 解实验矩阵。

重复上面的 Python 命令，改用全新 `--out`，追加 `--peer 对方码流目录`。此轮会额外使用本机解码器解对方目录中已有的 CPU、Vulkan 及原版码流；若对方缺少某组文件（例如仅提供 Vulkan 码流），脚本会将其标记为未测跳过而不是视为兼容失败（但每种模式/声道组合至少需存在 1 份对方码流）。分别报告 Windows → Linux 与 Linux → Windows 的结果。只在本机自解成功不能替代这一步。

## 6. 性能和内存

默认短样本只做正确性检查。下方 `--vulkan` 测稳定路径；实验行为须单列，回退不能算 GPU Transformer 的速度。性能对照使用同一份较长的合成 WAV 和同一份码流，固定码本、线程数与驱动。先预热一次，再独立运行至少三次并更换输出文件名。以下是逐项复核的命令语法，`tsac-ng` 替换为上面实际构建的路径：

```text
tsac-ng -v -T 1 -m MODELS -q 6 c tone-1ch.wav cpu.tsac
tsac-ng -v -T 1 --vulkan -m MODELS -q 6 c tone-1ch.wav vk.tsac
tsac-ng -v -T 1 -m MODELS d cpu.tsac cpu.wav
tsac-ng -v -T 1 --vulkan -m MODELS d cpu.tsac vk.wav
tsac-ng -v -T 1 --vulkan -f -m MODELS -q 6 c tone-1ch.wav fast.txc
tsac-ng -v -T 1 --vulkan -m MODELS d fast.txc fast.wav
```

- 脚本输出整次进程墙钟耗时和实时倍数（音频秒数 ÷ 墙钟秒数），含加载权重及文件 I/O。按编码、解码分别报告中位数。三次中最大和最小耗时相差超过中位数的 10% 时再测，排查其他 GPU 任务。没有同机同输入基线不要下「提速」结论。
- Linux 可在单条命令前加 `/usr/bin/time -v` 记录最大常驻集；Windows 可用进程监视器记录峰值工作集。显存另计，不能拿模型大小或旧版 `max_memory` 代替。不得把一张卡或单个样本的成功外推到全平台。
- 回报格式：提交、OS、实际设备/驱动、权重核验、CTest/错误 CRC、普通/Fast 分声道互通、官方互通、两机互解、最大误差与 RMSE、耗时中位数/峰值内存、未测项。
