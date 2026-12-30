# ASR Workflow Unified — V2.5.31 Lite（多文件批量入口更新）

> 当前发布版为 V2.5.31 Lite。批量处理请先阅读根目录 README.md 与 README_BATCH.md；本文件保留原多语言单文件工作流的详细参数说明。

> **V2.1.3 端到端翻译完整性修正**：三语工作流只有在原文识别、QA/Rumble、中文逐条翻译、中文 SRT 与中文在上双语 SRT 全部通过后才返回成功。翻译仍有失败/占位/字幕数或时间轴不匹配时返回退出码 5，保留逐条检查点，可用相同命令续跑。PLaMo 服务启动现正确接收 `--thread` 对应线程数；三语一键测试显式强制开启翻译与自动补译。

## 一、这次统一了什么

单文件入口为 `ASR_workflow.bat`，批量入口为 `ASR_batch.bat`。两个入口统一使用 `--thread N <媒体路径> --language <语言>` 参数顺序；批量入口还可增加 `--recursive`。英语、日语、韩语共用既有识别、路径解析、运行计时、自动续接和翻译补救流程。

内置语言流程：
  English  : Parakeet V3 主识别 → 可选 Whisper/VAD-OFF/左右声道/电话增强/重点窗补救
             → V2.13 QA、Rumble 自适应抽样、证据门控、历史短语/时间轴/字幕完整性保护
             → 英文修复定稿 → 按修复版重新翻译中文 → 中文在上、英文在下双语字幕。
  Japanese : Haas-ja 分段长音频识别 → QA/Rumble 自适应交叉核对 → 统一翻译引擎补漏
             → 日文原文、中文译文、中文在上/日文在下双语字幕。
  Korean   : Whisper Large-v3 Turbo 长音频识别（固定 -mc 0）→ QA/Rumble → 韩语上下文与语气词规则
             → 统一翻译引擎补漏 → 韩文原文、中文译文、中文在上/韩文在下双语字幕。

### 重要改动：

  1. 统一使用 `--thread` / `--threads`，线程数传递到相应识别器、Haas、Rumble 和 llama.cpp；PLaMo 服务启动命令也会接收对应 `-t` 线程数。
  2. 韩语 Whisper 主识别、英语 Whisper rescue、比较器中的 CrispASR legacy Whisper 均固定 -mc 0。
     Whisper 命令不再附带已验证环境中不适用的 `--backend` whisper 或 -pr。
  3. 自动续跑：复用已验证识别结果、QA 结果、模型输出、翻译缓存和逐条检查点；Ctrl+C 后用原命令重跑。
  4. 翻译自动诊断：按超时、服务异常、原文回显/质量检查失败等原因分组；重启本地翻译服务，延长超时或增加失败条目重试次数。
     只重试未通过的条目，已通过且上下文/时间戳/模型身份完全一致的译文会复用。
  5. 翻译自动补救默认执行首次翻译 + 最多 3 轮外层补译。若仍有条目未通过，保留检查点、报告和“【中文译文待生成】”占位符，
     但工作流返回退出码 5；不能把“原文识别/QA 已完成”误报为“端到端字幕任务成功”。
  6. 输出文件基于媒体文件名，不再统一叫 `final.srt`；双语格式固定中文在上、原文在下，不加“简体中文”等前缀。
  7. 默认不自动打开 HTML 报告；报告仍正常保存在运行目录。
  8. BAT 不会先切换当前目录，输入媒体相对路径仍按用户启动 BAT 时所在的目录解析；传给子流程前会转成绝对路径。
  9. Lite 包专注三种语言的正式字幕工作流；独立多模型横向比较器/自动模型扫描器不包含在此精简包中。
     如需模型横向比较，请使用完整版比较器包；它不影响这里的三语字幕识别、翻译或续接。

## 二、安装与覆盖方式

1. 先关闭正在运行的 ASR/翻译任务。
2. 备份 ASR_workbench 里自己额外保存的文件（若有）。
3. 删除 ASR_workbench 目录中的旧脚本/旧配置文件，然后把本 ZIP 内的全部内容解压到 ASR_workbench 根目录。
   解压后应能直接看到 `ASR_workflow.bat`、`ASR_workflow.py`、`pipeline_english.py` 等文件，不能多套一层子目录。
4. 不要删除或覆盖 C:\ASR\crispasr-vulkan、模型文件、llama.cpp、FFmpeg。
   本 ZIP 不含大模型文件、`crispasr.exe`、Vulkan DLL 或 `llama.exe`。配置文件中的路径为通用示例，需按本机目录修改。
5. `ASR_config.json` 中提供的是通用示例路径（`C:\ASR\...`），不是自动探测到的安装位置。首次运行前请按本机实际位置编辑该 JSON，或在命令行使用对应参数覆盖。
6. 确认 Python 3.10+ 可从 CMD 使用；BAT 会尝试 PATH 中的 `python.exe`、Python 3.14 常见安装位置和 py -3 启动器。

### 外部依赖（需由用户本机提供；以下以 `C:\ASR` 为示例根目录）：

- `C:\ASR\crispasr-vulkan\crispasr.exe`
- `C:\ASR\crispasr-vulkan\models\parakeet-tdt-0.6b-v3-q8_0.gguf`
- `C:\ASR\crispasr-vulkan\models\ggml-silero-v6.2.0.bin`
- `C:\ASR\crispasr-vulkan\models\ggml-large-v3-turbo-q5_0.bin`
- `C:\ASR\crispasr-vulkan\models\rumble-2-flash-q4_k.gguf`
- `C:\ASR\crispasr-vulkan\models\plamo-3-translate-0.8b-Q4_K_M.gguf`
- `C:\ASR\crispasr-vulkan\models\haas-ja-v1.0-q8_0.gguf`
- `C:\ASR\llama-vulkan-x64\llama.exe`
  FFmpeg / FFprobe

Python 核心工作流主要使用标准库，无需安装一组额外的 Python 包。以下仅是可选组件：
  - 日语 Haas JSON 后处理：可安装 tinysegmenter（轻量）或 SudachiPy + 日语词典；不安装时会保留 ASR 原始单元，不会下载词典。
  - 自动发现的其他模型运行时：Transformers 需要 torch + transformers；faster-whisper 需要 faster-whisper；Vosk 需要 vosk；Sherpa 需要 numpy + sherpa-onnx。它们不是英语/日语/韩语主工作流的必需依赖。

## 三、最常用命令（在 CMD 中运行）

### 英语默认流程：

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" English --thread 8
```

### 英语：额外运行 Whisper 全片补救：

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" English --thread 8 --whisper-rescue on
```

### 英语：启用全部常用补救通道（会增加耗时）：

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" English --thread 8 --whisper-rescue on --vad-off-rescue on --channel-rescue on --phone-enhance-rescue on --focus-rescue on
```

### 日语默认流程：

```cmd
ASR_workflow.bat "C:\Videos\sample.mkv" Japanese --thread 8
```

### 韩语默认流程：

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" Korean --thread 8
```

### 韩语：启用左右声道 + 响度归一化补救：

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" Korean --thread 8 --channel-rescue on --normalized-rescue on
```

### 暂停后续跑：

```cmd
使用完全相同的媒体路径和参数再次运行原命令即可。默认 --resume on。
```

### 只检查路径和命令，不启动模型：

```cmd
ASR_workflow.bat "C:\Videos\sample.mp4" English --thread 8 --dry-run
```

### 查看版本或完整参数：

```cmd
ASR_workflow.bat --version
ASR_workflow.bat --help
```

### 独立模型比较器说明：

本 Lite 包不包含 `--list-models` / `--compare-models` 所需的独立比较器与自动适配模块。它们属于可选诊断工具，不影响三语主工作流；请勿在 Lite 包中使用这两个选项。

## 四、参数完整说明

### 语言与线程

  media                         必填。输入音频/视频文件，可使用带空格/中文的路径，建议加双引号。
  English / Japanese / Korean   必填。源语言；也支持 en/ja/ko、英语/日语/韩语。
  `--thread` N / `--threads` N      CPU 工作线程数，默认 8，至少为 1。两个写法等价。
  `--llama-threads` N             单独设置 llama.cpp 线程数；不填时跟随 `--thread`。
  `--gpu-backend` auto|vulkan|cpu 识别器 GPU 后端，默认 vulkan。
  `--audio-stream-index` N        选择媒体中的音轨序号，从 0 开始，默认 0。

### 阶段开关

  `--resume` on|off               默认 on。on 时复用成功阶段和逐条检查点；off 时关闭工作流续接。
  `--rumble` on|off               默认 on。启用/关闭 Rumble 第二模型交叉核对。
  `--translation` on|off          默认 on。启用/关闭 PLaMo 简体中文翻译及双语字幕。
  `--open-report` on|off          默认 off。是否自动打开 HTML 报告；报告本身仍会生成。
  `--keep-intermediate-audio`     保留抽取/增强 WAV；默认清理成功阶段的中间音频以节省空间。
  `--dry-run`                     只列出命令和缺失依赖，不启动 ASR/翻译模型。

### 可选补救模型/音频通道（默认全部关闭，按需打开）

  `--whisper-rescue` on|off        英语专用。增加独立 Whisper Large-v3 Turbo 全片候选；采用 legacy Whisper 参数，固定 -mc 0。
  `--vad-off-rescue` on|off        英语专用。增加 Parakeet VAD-OFF 全片识别，用于寻找 VAD 漏掉的语音。
  `--channel-rescue` on|off         英语/韩语。左右声道分别识别并作为候选；单声道源无法发挥该选项作用。
  `--phone-enhance-rescue` on|off   英语专用。电话频段滤波/动态响度归一化后再做 Parakeet 补救。
  `--focus-rescue` on|off           英语专用。对历史困难时间窗执行定点重扫，不是全片重复识别。
  `--normalized-rescue` on|off      韩语专用。对归一化音频再做 Whisper 补救。
  语言不支持的 rescue 参数会给出提示并忽略，不会改变主语言识别器。

### 分块与 QA/Rumble

  `--chunk-seconds` N              Whisper 旧版分块参数兼容项，默认 30。当前已验证 Whisper legacy 长音频调用使用原生长音频模式，
                                 不会把该参数传给 Whisper；韩语也固定为原生长音频 + -mc 0。
  `--chunk-overlap` N              上一参数的旧版重叠兼容项，默认 3.0 秒；在上述 legacy Whisper 模式中不生效。
  `--haas-chunk-seconds` N         日语 Haas 初始识别分块长度，默认 600 秒。
  `--haas-overlap-seconds` N       日语 Haas 分块重叠，默认 3.0 秒。
  `--sample-count` N               QA 全片分层抽样数量，默认 20。
  `--max-clips` N                  QA/Rumble 最大片段数，默认 100；设 0 表示不限制。
  `--rumble-seconds` N             Rumble 全片覆盖窗口长度，默认 60 秒。
  `--rumble-overlap` N             Rumble 窗口重叠，默认 3 秒，必须小于窗口长度。

### 翻译与自动补漏

  `--translation-context-cues` N   每条翻译前后附带的上下文字幕数，默认 2。
  `--translation-timeout` N        单条请求等待时间，默认 180 秒。
  `--translation-retries` N         每条字幕在单轮中的最大重试数，默认 3。
  `--translation-auto-repair` on|off 默认 on。出现缺失、超时、疑似原文回显或质量检查失败时，自动分类并重试失败条目。
  `--translation-auto-repair-rounds` N 默认 3。首次翻译之外的额外自动补译轮数，允许 0–8。
  `--llama-context-size` N          PLaMo 服务上下文长度，默认 8192。
  `--llama-gpu-layers` N            PLaMo GPU/Vulkan 层数，默认 99；显存不够可尝试 0。

### 路径覆盖（不传则读取 ASR_config.json）

  `--crispasr-home` PATH            CrispASR 安装目录。
  `--llama-exe` PATH                `llama.exe` 完整路径。
  `--learning-dir` PATH             英语人工确认纠错记忆库；默认放在 CrispASR\output\_ASR_workflow_learning。
  `--parakeet-model` PATH           Parakeet V3 模型。
  `--vad-model` PATH                Parakeet/QA 使用的 Silero VAD 模型。
  `--whisper-model` PATH            Whisper Large-v3 Turbo 模型。
  `--rumble-model` PATH             Rumble 模型。
  `--rumble-vad-model` PATH         Rumble 使用的 Silero VAD 模型；默认与 `--vad-model` 共用。
  `--translation-model` PATH        PLaMo 翻译 GGUF。
  `--haas-model` PATH               Haas 日语模型。
  `--haas-script` PATH              覆盖包内 `haas_batch_transcribe_v3_1.py`。
  `--haas-postprocessor` PATH       覆盖包内 `haas_json_to_srt_v2_1.py`。
  `--ffmpeg` PATH                   `ffmpeg.exe` 完整路径。
  `--ffprobe` PATH                  `ffprobe.exe` 完整路径。

## 五、三语一键端到端测试

`ASR_三语一键测试.bat` 默认从脚本旁的 `test_media` 文件夹读取 `japan.mp4`、`englishi.mp4`、`korea.mp4`，截取各自 2 分钟片段，然后依次执行 Japanese、English、Korean。也可通过环境变量 `ASR_TEST_SOURCE_DIR` 指定其他源视频目录，通过 `FFMPEG_EXE` 指定 FFmpeg 路径。默认复用已经存在且非空的测试片段；只有缺失片段或显式传入 `--re-extract` 才重新截取。

```cmd
ASR_三语一键测试.bat
ASR_三语一键测试.bat 00:05:00 120 8
ASR_三语一键测试.bat 00:05:00 120 8 --re-extract
```

三语一键测试会强制打开中文翻译和自动补译（首次翻译后最多额外 3 轮）。每种语言只有在原文识别、QA/Rumble、中文逐条翻译、中文 SRT 与中文在上双语 SRT 的完整性审计全部通过时才记为 PASS。任何一种语言翻译未完成都会返回非零状态，但另外两种语言仍会继续测试。

测试汇总保存在源视频目录的 `ASR_three_language_test_summary.txt`；三种语言各自的 `translation_report.txt`、`translation_progress.csv` 和 `workflow_runtime_summary.txt` 保存在对应运行输出目录。

## 六、输出与续跑机制

输出根目录在 CrispASR 的 output 子目录中，不放在 ASR_workbench 脚本目录里。
典型输出包括：
- `<媒体名>_parakeet_en.srt / JSON（英语初始识别，具体按当前 V2.13 run 目录组织）`
- `<媒体名>_repaired.srt（英语修复定稿）`
- `<媒体名>_zh_repaired.srt（基于修复版重新翻译的中文）`
- `<媒体名>_bilingual_repaired.srt（中文在上、英文在下）`
- `<媒体名>_ja_repaired.srt / <媒体名>_ko_repaired.srt（对应日/韩原文定稿）`
- `<媒体名>_zh_repaired.srt 与 <媒体名>_bilingual_repaired.srt（日/韩对应中文及双语输出）`
  `report.html`、`START_HERE.txt`、manifest JSON、翻译 progress CSV、翻译 report TXT、runtime summary。

每条字幕成功后就会写入进度文件。中断后再次运行相同命令时：
  - 已验证的初始 ASR SRT/JSON 不重新识别；
  - 已完成的 QA/Rumble 阶段按 manifest 和输入身份判断是否复用；
  - 已通过的逐条译文按原文、时间戳、前后文、翻译模型身份和设置精确复用；
  - 失败、缺失、被判定疑似未翻译的条目进入自动补译队列。

如果自动补译轮数用完仍未解决：保留成功译文、未完成条目占位、CSV 检查点与失败原因；原文/QA 字幕不会丢弃，但本次工作流返回退出码 5。
退出码 5 明确表示“端到端未通过”，请检查翻译报告后使用完全相同的命令续跑。

### 运行时间：

  - 主窗口显示 ASR_workflow 总耗时与日志路径；
  - 英语 manifest/runtime_summary 记录 Parakeet、各 rescue、QA/Rumble/PLaMo、修复与翻译耗时；
  - 日语 `workflow_runtime_summary.txt` 记录 Haas、QA、Rumble、翻译阶段；
  - 韩语 `workflow_runtime_summary.txt` 记录 Whisper、QA/Rumble、翻译阶段；
  - 翻译目录还保留每次模型启动、请求耗时、请求数与逐条进度。
  恢复运行时只记录本次实际发生的耗时；旧阶段从 checkpoint 复用时不会伪造本次耗时。

英语自学习记忆：模型分歧候选会单独保留为待检查证据，不会自动伪装成人工确认真值。`asr_learning.py` 只把用户明确确认的修订登记进长期纠错库；可导出已确认的音频-文本样本元数据，供后续训练数据整理。程序不会自行修改模型权重或宣称已经完成微调。

## 七、ASR_workbench 内所有 Python 文件作用

主控与三语流程：
- `ASR_workflow.py`：统一参数入口、配置读取、语言分派、依赖预检、线程/环境变量、总计时、日志、Ctrl+C 子进程收尾与模型工具路由。
- `pipeline_english.py`：英语 V2.13 完整主流程：Parakeet、可选补救、断点、Rumble/QA、证据门控和最终修复/翻译；接收统一的 PLaMo 超时/重试/上下文参数。
- `pipeline_japanese.py`：日语 Haas → QA/Rumble → 定稿后翻译，处理日语输出命名、报告与分阶段运行时间。
- `pipeline_korean.py`：韩语 Whisper legacy 主流程、-mc 0、ASCII 安全暂存路径、QA/Rumble、翻译和运行时间。

通用 QA、模型服务和字幕流：
- `audio_srt_qa.py`：三语共用的主要 QA/抽样/候选比较/报告工作流入口。
- `plamo_local.py`：启动和关闭本地 llama.cpp 服务；逐条翻译、严格重试、质量检查及检查点。
- `rumble_local.py`：本地 Rumble 模型服务与音频片段转写适配。
- `rumble_smart_sampling.py`：自适应 Rumble 风险抽样、VAD 覆盖检查、窗口生成及时间戳映射。
- `consensus_review.py`：多模型共识/分歧证据审核与候选摘要。
- `process_stream.py`：统一子进程输出流、心跳、回车刷新处理和实时进度透传。
- `crispasr_live_output.py`：检测 CrispASR 的实时字幕刷新能力，生成兼容的输出参数。

字幕修复与长期记忆：
- `asr_learning.py`：人工确认修订的本地 SQLite 记忆库、历史匹配和音频-文本样本导出。
- `asr_v23_auto_memory.py`：管理英语模型候选记忆及自动记忆的状态/导出接口。
- `asr_v23_repair.py`：英语候选字幕分析、缺口补齐、历史版本对照、时间映射及回归保护。
- `asr_v24_candidate_guard.py`：候选证据台账，记录来源与替代假设，避免无证据覆盖主字幕。
- `asr_v26_pipeline_diagnostics.py`：英语流程诊断和异常阶段总结。
- `asr_v27_short_phrase_guard.py`：历史短语/短句保护与补回候选。
- `asr_v28_alignment_guard.py`：字幕时间轴、短语错位与历史时间窗对照。
- `asr_v29_subtitle_integrity.py`：重复字幕、过早结束、时间轴异常和历史文本完整性检查。
- `asr_v210_finalize_repair.py`：基于候选证据执行英语最终字幕修复并保留审计报告。
- `asr_v212_repaired_bilingual.py`：英语修复定稿后的中文重新翻译、检查点复用和中英双语输出。
- `asr_multilingual_bilingual.py`：英/日/韩统一翻译引擎：语言残留质量检查、逐条精确缓存、韩语语境/语气词处理、失败自动诊断与补译。

日语 Haas 工具：
- `haas_batch_transcribe_v3_1.py`：Haas 长音频分段转写、断点与识别 JSON 输出。
- `haas_json_to_srt_v2_1.py`：Haas JSON 的字幕整理、时间戳转换及 SRT 生成。

模型比较工具：本 Lite 包不包含 `multi_asr_compare.py`、`rumble_asr_adapter.py`、`asr_auto_adapter.py` 和 `asr_runtime_runner.py`；这些文件仅用于独立模型比较，不是三语主流程依赖。

本 Lite ZIP 不打包独立开发测试脚本，以减少运行目录文件数量。发布前的构建验证记录另存为 `BUILD_VERIFICATION_V2_1_3.txt`；其中包括模拟 PLaMo 启动失败后自动重启、逐条补译、三语输出完整性审计以及线程参数传递测试。

## 八、验证边界与故障排查

本包已在打包环境通过全部 Python 文件语法编译、统一入口 `--version`/`--help`、三语翻译接口模拟测试、PLaMo 首轮服务异常后的自动重启与检查点续接、中文/双语 SRT 完整性审计、Whisper -mc 0 和三语 CLI 参数检查。
打包环境不是用户的 Windows + Intel Arc Vulkan 模型环境，因此没有在此执行真实 CrispASR、Haas、Rumble 或 PLaMo 推理；首次实际运行前建议先用 `--dry-run` 检查路径，之后以真实视频确认 GPU 推理和翻译质量。

### 常见排查：

  - 找不到模型/程序：检查 `ASR_config.json` 中的路径，或使用命令行路径参数。
  - 中文/用户目录路径出问题：程序会将源媒体路径解析为绝对路径；韩语 CrispASR 输入/输出还使用 ASCII 安全暂存目录。
  - Python 命令找不到：将 Python 安装目录加入 PATH，或使用 py -3。
  - 翻译不完整：查看 `translation_report.txt`、`translation_progress.csv` 和 `plamo_server.log`；退出码 5 表示未通过，不代表完整成功。相同命令会复用 ASR/QA 并继续补译。
  - 显存不足：尝试 `--llama-gpu-layers` 0，或降低 `--llama-context-size`；ASR 后端也可试 `--gpu-backend` cpu。
  - 报告未自动弹出：这是默认行为；报告仍在输出目录，可手动打开 `report.html`。

版本：2.1.3 Lite
打包内容不包含模型权重、CrispASR 本体、Vulkan DLL、llama.cpp 可执行文件或 FFmpeg。


## 端到端测试的通过标准与退出码

`ASR_三语一键测试.bat` 的 **PASS 不再表示“识别/QA 子进程没有异常”**。每种语言都必须满足：

1. 原文 SRT/JSON 有效，QA/Rumble 完成；
2. 中文翻译逐条完成，不能存在失败条目或 `【中文译文待生成】` 等占位符；
3. 中文 SRT 与双语 SRT 的字幕数量、时间戳一致，双语字幕中文在上、原文在下；
4. 最终字幕文件完整性检查通过。

重要退出码：`0` = 本次启用的所有阶段完整成功；`5` = ASR/QA 已完成但中文翻译仍不完整或最终字幕文件审计未通过，检查点已保留，应使用同一命令续跑；其他非零值表示启动、路径、识别、QA 或翻译服务异常。测试 BAT 仍会继续运行其余语言，不会因某一种语言失败而提前结束。


## V2.5.32 统一命令写法

单文件和批量处理现在统一使用下面的参数顺序：

```cmd
ASR_workflow.bat --thread 14 "D:\Videos\sample.mkv" --language English
ASR_batch.bat --thread 14 "D:\Videos" --language English
ASR_batch.bat --thread 14 "D:\Videos" --language English --recursive
```

单文件入口仍兼容原来的位置语言参数；批量入口也仍兼容旧版 `-- --thread 14` 写法。
