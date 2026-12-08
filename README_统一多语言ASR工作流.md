# ASR_workflow 2.1.3.1 Lite — 统一多语言字幕识别与中译工作流

> **V2.1.3 端到端翻译完整性修正**：三语工作流只有在原文识别、QA/Rumble、中文逐条翻译、中文 SRT 与中文在上双语 SRT 全部通过后才返回成功。翻译仍有失败/占位/字幕数或时间轴不匹配时返回退出码 5，保留逐条检查点，可用相同命令续跑。PLaMo 服务启动现正确接收线程数；三语一键测试显式强制开启翻译与自动补译。

## 一、支持的语言流程

入口固定为 `ASR_workflow.bat`。英语、日语、韩语共用统一启动参数、路径解析、运行计时、自动续接和翻译补救开关。

- **English**：Parakeet V3 主识别 → 可选 Whisper/VAD-OFF/左右声道/电话增强/重点窗补救 → QA/Rumble 自适应核对与字幕完整性保护 → 英文修复定稿 → 基于修复版重新翻译中文 → 中文在上、英文在下双语字幕。
- **Japanese**：Haas-ja 长音频分段识别 → QA/Rumble 核对 → 翻译补漏 → 日文原文、中文译文、中文在上/日文在下双语字幕。
- **Korean**：Whisper Large-v3 Turbo 长音频识别（固定 `-mc 0`）→ QA/Rumble → 韩语规则补救 → 翻译补漏 → 韩文原文、中文译文、中文在上/韩文在下双语字幕。

## 二、重要行为

1. 线程数传递到相应识别器、Haas、Rumble 和 llama.cpp；PLaMo 服务启动同样接收线程参数。
2. Whisper legacy 调用使用固定的 `-mc 0`，不附带已验证环境中不适用的 `--backend whisper` 或 `-pr`。
3. 默认断点续接，复用已验证的识别、QA、模型输出、翻译缓存和逐条检查点；使用相同命令重跑以继续任务。
4. 翻译失败会按超时、服务异常、原文回显或质量检查失败等原因分类，并自动重试未通过条目。
5. 默认执行首次翻译及最多 3 轮外层补译。若仍未完成，保留检查点并返回退出码 5，不把部分完成误报为端到端成功。
6. 输出文件基于输入媒体文件名。双语字幕固定中文在上、原文在下，不添加“简体中文”等语言前缀。
7. 默认不自动打开 HTML 报告；报告仍正常保存。
8. Lite 包不包含独立多模型横向比较器/自动模型扫描器。

## 三、安装

1. 先关闭正在运行的 ASR/翻译任务，并备份工作目录内自行添加的文件。
2. 将 ZIP 中的所有文件解压到 `ASR_workbench` 根目录，确保能直接看到 `ASR_workflow.bat`、`ASR_workflow.py`、`pipeline_english.py` 等文件，不要多套一层目录。
3. 编辑 `ASR_config.json`。其中 `C:\ASR\...` 是通用示例路径，并非自动检测到的路径；请改成自己的安装位置。
4. 确认 Python 3.10+ 可从 CMD 启动。BAT 会尝试 PATH 中的 `python.exe`、Python 3.14 常见安装位置和 `py -3` 启动器。

### 外部依赖（使用者需自行安装）

- CrispASR 程序与 Vulkan 运行库
- Parakeet V3、Silero VAD、Whisper Large-v3 Turbo、Rumble-2-Flash、PLaMo Translate、Haas-ja 等所需模型权重
- llama.cpp `llama.exe`
- FFmpeg / FFprobe

本 ZIP 不包含模型权重、`crispasr.exe`、Vulkan DLL、`llama.exe` 或 FFmpeg。模型文件应按其上游来源和许可自行获取。

## 四、CMD 常用命令

### 英语默认流程

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" English --thread 8
```

### 英语：额外启用 Whisper 全片补救

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" English --thread 8 --whisper-rescue on
```

### 英语：启用全部常用补救通道（耗时会增加）

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" English --thread 8 --whisper-rescue on --vad-off-rescue on --channel-rescue on --phone-enhance-rescue on --focus-rescue on
```

### 日语默认流程

```cmd
ASR_workflow.bat "C:\Videos\sample.mkv" Japanese --thread 8
```

### 韩语默认流程

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" Korean --thread 8
```

### 韩语：左右声道 + 响度归一化补救

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" Korean --thread 8 --channel-rescue on --normalized-rescue on
```

### 仅检查路径和命令，不启动模型

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" English --thread 8 --dry-run
```

查看版本/参数：

```cmd
ASR_workflow.bat --version
ASR_workflow.bat --help
```

暂停后使用完全相同的媒体路径和参数再次运行，即可按默认 `--resume on` 续跑。

## 五、三语一键测试

默认把 `japan.mp4`、`englishi.mp4`、`korea.mp4` 放在 `ASR_workbench\test_media`。也可通过环境变量 `ASR_TEST_SOURCE_DIR` 指定其他源视频目录，通过 `FFMPEG_EXE` 指定 FFmpeg 可执行文件。

```cmd
ASR_三语一键测试.bat
ASR_三语一键测试.bat 00:05:00 120 8
ASR_三语一键测试.bat 00:05:00 120 8 --re-extract
```

测试脚本强制打开中文翻译和自动补译（首次翻译后最多额外 3 轮）。每种语言只有在原文识别、QA/Rumble、逐条中文翻译、中文 SRT 与中文在上双语 SRT 完整性审计全部通过时才记为 PASS。任意一种语言失败不会阻止另外两种语言继续运行。

## 六、关键参数

- `--thread N` / `--threads N`：CPU 工作线程数。
- `--llama-threads N`：单独指定 llama.cpp 线程数；默认跟随 `--thread`。
- `--gpu-backend auto|vulkan|cpu`：识别后端。
- `--resume on|off`：断点续接，默认 on。
- `--rumble on|off`：第二模型核对，默认 on。
- `--translation on|off`：简体中文翻译，默认 on。
- `--open-report on|off`：是否自动打开 HTML 报告，默认 off。
- `--whisper-rescue on|off`：英语专用 Whisper 补救，默认 off。
- `--vad-off-rescue on|off`：英语专用 VAD-OFF 补救，默认 off。
- `--channel-rescue on|off`：英语/韩语左右声道补救，默认 off。
- `--phone-enhance-rescue on|off`：英语电话频段/响度补救，默认 off。
- `--focus-rescue on|off`：英语困难时间窗重扫，默认 off。
- `--normalized-rescue on|off`：韩语归一化补救，默认 off。
- `--translation-timeout N`、`--translation-retries N`、`--translation-auto-repair-rounds N`：控制翻译超时、单条重试与外层补译轮数。
- `--crispasr-home PATH`、`--llama-exe PATH`、`--parakeet-model PATH`、`--vad-model PATH`、`--whisper-model PATH`、`--rumble-model PATH`、`--translation-model PATH`、`--haas-model PATH`：覆盖本机程序或模型路径。
- `--ffmpeg PATH`、`--ffprobe PATH`：覆盖 FFmpeg 工具路径。

完整参数以 `ASR_workflow.bat --help` 为准。

## 七、验证边界与故障排查

完整性检查能够发现缺失字幕、占位符、字幕数量/时间轴不一致及双语顺序异常，但不能证明 ASR 绝无漏听，也不能保证翻译语义完全准确。打包环境中的语法和模拟检查不能替代使用者本机真实模型推理验证。

- 找不到模型/程序：检查 `ASR_config.json` 中的路径，或使用命令行路径参数覆盖。
- Python 命令找不到：将 Python 安装目录加入 PATH，或使用 `py -3`。
- 翻译不完整：查看 `translation_report.txt`、`translation_progress.csv` 和 `plamo_server.log`；退出码 5 表示端到端未通过，检查点会保留。
- 显存不足：可尝试降低 `--llama-gpu-layers` 或 `--llama-context-size`，也可测试 `--gpu-backend cpu`。
- 报告未自动弹出：这是默认行为；报告仍保存在输出目录。

版本：2.1.3.1 Lite
