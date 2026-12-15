# 本机验收：Windows RTX 4070 / Linux RX 6900 XT

以下步骤可直接交给两台机器上的本地 Agent。任务只读本机已安装的工具和模型，用合成音频测试本次构建。**不上传录音、模型或日志，不替换已有程序，不改驱动、系统配置或原始音频。** 缺工具时记为未测。两机使用同一提交，分别记录实际的 GPU 和驱动版本。

## 1. 准备

- 从仓库根目录执行。需要 CMake 3.20+、C11 工具链、Vulkan 头文件和驱动、Python 3.8+。以下路径均为示例，换成本地实际路径。构建目录和输出目录应为新的空闲路径。
- 设置 `MODELS` 为含四个 Q8 权重的本地目录。脚本按 `scripts/models.sha256` 校验，**不会下载**。只有单声道权重时追加 `--mono-only`，记录立体声未测。
- `BELLARD` 指向本机已有的[原版 TSAC](https://bellard.org/tsac/)程序，保留其配套权重与库。没有就删掉整组 `--bellard 路径`，标记「官方互通未测」。脚本不替你安装、下载、查找或运行其他版本。Linux AMD 上原版用 CPU，Windows NVIDIA 上原版默认也用 CPU，有可用的 CUDA 环境时另开新目录追加一次 `--bellard-cuda` 验证（只用于原版）。两台机器上的 **tsac-ng 均测 CPU 与 Vulkan**，不依赖 CUDA 或 ROCm。
- 每条命令都要检查退出码。构建阶段找不到 Vulkan 头文件、没有匹配的 GPU 或缺少模型时先排除环境问题，不能把回落到 CPU 的结果当作 GPU 通过。

## 2. 分别构建并运行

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
ctest --test-dir build-check -C Release -R transformer_mono --output-on-failure --no-tests=error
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
ctest --test-dir build-check -C Release -R transformer_mono --output-on-failure --no-tests=error
python3 scripts/validate_local.py --ng ./build-check/tsac-ng --models "$MODELS" --gpu '6900' --bellard "$BELLARD" --out /tmp/tsac-6900-a
```

驱动若只显示 GPU 代号，先用系统工具确认设备身份，再把 `--gpu` 修改为该设备的唯一名称片段。不得用 llvmpipe、软件渲染器或集成显卡代替目标卡。**未传 `--gpu` 就不测 Vulkan。**

## 3. 通过标准

1. CTest 不能跳过 `transformer_mono`（启用 Vulkan 时同时包含 `vk_transformer_mono`）。它们对同一条正常负载先核对索引，再只改变传给解码器的预期 CRC，错误校验必须返回失败。不要修改文件或拿损坏码流测试原版程序。Fast v0 没有 CRC，不适用此项。
2. `scripts/validate_local.py` 用 44.1 kHz、16 位、每声道 48 × 512 个采样点的合成信号，统一用 `-q 6` 分别测单声道和联合立体声，普通 v1 和 Fast v0。可另加 `--max-quality` 检查默认上限（单声道 9、联合立体声 12）。CPU、Vulkan、原版分别编码，每份码流再由所有已启用的解码器读回。只统计实际列出的组合。可用 `--blocks 300` 追加跨批次样本。
3. 每次正常编解码必须退出 0，产物非空，文件头、声道、采样率和总采样数正确；不得有 CRC 错误或意外回退。GPU 日志必须同时出现目标 `[vk] GPU:` 和对应的 `[vk_enc]` 或 `[vk_dac]`。普通模式下，CPU 路径日志应出现 `[trf_enc]` / `[trf_dec]`，Vulkan 路径日志应出现 `[vk_trf_enc]` / `[vk_trf_dec]` 且不得静默回退到 CPU。Fast 不应调用 Transformer。
4. 样本不得有 NaN/Inf，测试音每声道 RMS 必须大于 `1e-4`；立体声还需满足左右声道分离度要求。仅对**同一码流**的 `tsac-ng` 内部解码结果（CPU ↔ Vulkan）执行严格波形阈值：RMSE 不超过 `0.001`，最大绝对差不超过 `0.01`，按满幅 1 计算；超限即停并保留日志复核。与原版 TSAC 比较时，Normal 互通按退出码、CRC（无 CRC 报错）、声道、采样率、精确帧数及有效非静音波形判定，Fast 互通（无 CRC）按退出码、声道、采样率、精确帧数、有效非静音波形及立体声左右分离判定；跨实现 PCM 的 RMSE 与峰差单独列出汇总，不因音质阈值超限中止后续矩阵。不要求不同编码器产生相同的字节，也不要求有损解码和原音相同。
5. 脚本遇到失败即停，未执行的组合记为未测。每条调用的输出日志在新目录内，重新执行时换一个目录名。报告只需错误摘要，不带私人路径。

### 已有的独立双声道 Fast 文件

若本机已有用户信任的短 v0 样本（原版独立编码的两个单声道，左右内容彼此不同、均非静音，不超过 4096 块），给 Python 命令追加 `--dual-fast 文件路径`，换用新输出目录。只解码，不要求 tsac-ng 支持 `-s` 编码。脚本检查模式和码本、按两条流计算帧数、逐声道 RMS、左右差值 RMS > `1e-4`，并与已启用的其他解码器对比。有原版时用它的输出核对左右顺序；没有原版就不能仅凭两边不相同断言顺序正确。没有合适样本记为未测，不上传个人音频。

## 4. 两机互解

两机确认使用相同的模型 SHA-256 后，将 Windows/MSVC 与 Linux/GCC 各自成功生成的每份普通码流都在对方机器解码。本机 Fast 通过不能替代这一步。只将上述合成音的 `cpu-*.tsac`、`cpu-*.txc`、`vk-*.tsac`、`vk-*.txc` 以及有的话 `bellard-*.tsac`、`bellard-*.txc` 经用户批准的方式复制到对方单独的目录，保留文件名。没有获批的传输方式就暂不跨机。两方参数（`--blocks`、`--mono-only`、`--max-quality`）必须一致。

重复上面的 Python 命令，改用全新 `--out`，追加 `--peer 对方码流目录`。此轮会额外使用本机解码器解对方目录中已有的 CPU、Vulkan 及原版码流；若对方缺少某组文件（例如仅提供 Vulkan 码流），脚本会将其标记为未测跳过而不是视为兼容失败（但每种模式/声道组合至少需存在 1 份对方码流）。分别报告 Windows → Linux 与 Linux → Windows 的结果。只在本机自解成功不能替代这一步。

## 5. 性能和内存

默认的短样本只做正确性检查。性能对照使用同一份较长的合成 WAV 和同一份码流，固定码本、线程数与驱动。先预热一次，再独立运行至少三次并更换输出文件名。以下是逐项复核的命令语法，`tsac-ng` 替换为上面实际构建的路径：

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
