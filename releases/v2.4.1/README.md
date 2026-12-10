# ASR Workflow Unified V2.4.1 Lite

**V2.4.1 是完整独立安装包：V2.4.0 Lite 全部功能 + CrispASR 实时进度显示修复。** 无需先安装 V2.4.0。

本包包含完整的英语 / 日语 / 韩语本地 ASR 工作流，包括交叉核对、声道补救、QA 与补漏、PLaMo 简体中文翻译、翻译自修复、错误诊断捕获，以及 ASS 字幕样式导出。V2.4.1 的实时进度修复已直接合入完整包，不是要求另行安装的补丁。

## 版本组成

- **完整功能基线：V2.4.0 Lite**，保留 V2.3.3 的 ASR / 音频 / QA 处理身份及可复用检查点。
- **V2.4.1 过程修复：**统一 ASR 模型命令加入 CrispASR `-pp`；内层和外层进程包装器使用共享字节流读取器，即时转发 CR（回车）进度更新。
- `ASR_workflow.py --version` 应显示 `ASR_workflow 2.4.1`。
- 完整 ZIP 可独立安装，不要求先安装 V2.4.0。

## 快速安装

### 全新安装
1. 解压完整 Lite ZIP 到工作目录，例如 `D:\software\ASR_workbench`。
2. 将 `ASR_config.example.json` 复制为 `ASR_config.json`，按本机修改 CrispASR、模型、FFmpeg / FFprobe 和 llama.cpp 路径。
3. 准备 Python 3.10+、FFmpeg / FFprobe、CrispASR、相应模型和 llama.cpp。
4. 在 CMD 中执行 `ASR_workflow.bat --help` 检查参数。

### 从 V2.3.3 或 V2.4.0 升级
备份工作目录后，将完整 V2.4.1 ZIP 解压覆盖程序文件。**保留原有 `ASR_config.json`。** 从 V2.3.3 升级时运行 `MERGE_V2_4_DEFAULTS.bat` 补齐新增默认配置；该工具会保留已有模型路径、后端和线程等个人设置，并在首次修改前创建备份。V2.4.0 用户也可直接覆盖升级。

## 主要输出

双语字幕固定为**中文在上、原文在下**；中文译文不带“简体中文”等语言标签。标准 SRT 继续保留。最终验证通过后还可生成：
- `<media>_final_zh.ass`：样式化中文字幕。
- `<media>_final_bilingual.ass`：样式化双语字幕，中文在上、原文在下。

ASS 是独立软字幕文件，不会自动封装进 MP4 / MKV；需要视频内软字幕时须另行封装。SRT 不会被 ASS 样式设置修改。

## 字幕字体、颜色和样式参数

所有颜色使用 `#RRGGBB`。以下命令行参数均由 V2.4.1 的 `--help` 实际提供：

| 参数 | 作用 | 默认值 |
|---|---|---|
| `--subtitle-font` | 中文字幕字体 | `Microsoft YaHei` |
| `--subtitle-size` | 中文字幕字号（8–120） | `42` |
| `--subtitle-color` | 中文字幕颜色 | `#FFFFFF` |
| `--subtitle-original-font` | 双语原文行字体 | `Arial` |
| `--subtitle-original-size` | 双语原文行字号（8–120） | `34` |
| `--subtitle-original-color` | 双语原文行颜色 | `#E6E6E6` |
| `--subtitle-outline-color` | 描边颜色 | `#000000` |
| `--subtitle-outline-width` | 描边宽度 | `2.0` |
| `--subtitle-shadow` | 阴影宽度 | `0.5` |
| `--subtitle-background-color` | 底框 / 背景颜色 | `#000000` |
| `--subtitle-background-alpha` | 底框 Alpha：0=不透明，255=完全透明 | `128` |
| `--subtitle-opaque-box` | 是否显示整行矩形底框 | `off` |
| `--subtitle-bold` | 中文字幕是否加粗 | `off` |
| `--subtitle-italic` | 中文字幕是否斜体 | `off` |
| `--subtitle-alignment` | ASS 对齐位置 1–9；2=底部居中 | `2` |
| `--subtitle-style` | 是否生成 ASS 样式副本 | `on` |

示例：

```cmd
ASR_workflow.bat --subtitle-font "Microsoft YaHei" --subtitle-size 46 --subtitle-color "#FFFFFF" --subtitle-original-font "Yu Gothic UI" --subtitle-original-size 32 --subtitle-original-color "#FFF0B3" --subtitle-outline-color "#000000" --subtitle-outline-width 2.5 --subtitle-shadow 0.5 --subtitle-background-color "#000000" --subtitle-background-alpha 128 --subtitle-opaque-box off --subtitle-alignment 2 "D:\video\drama.mkv" Japanese
```

### 边距设置（配置文件）

左、右和垂直边距**不是命令行参数**。需要在 `ASR_config.json` 的 `subtitle_style` 对象中设置：

```json
"subtitle_style": {
  "margin_left": 60,
  "margin_right": 60,
  "margin_vertical": 38
}
```

默认值分别为 60、60、38（ASS 1920×1080 PlayRes 坐标）。完整配置还支持 `font_name`、`font_size`、`font_color`、`original_font_name`、`original_font_size`、`original_font_color`、`outline_color`、`outline_width`、`shadow`、`background_color`、`background_alpha`、`opaque_box`、`bold`、`italic` 和 `alignment`。也可在 `subtitle_style` 中添加 `chinese` 与 `original` 子对象，以分别覆盖中文和原文行的样式。

关闭 ASS 生成但保留 SRT：

```cmd
ASR_workflow.bat --subtitle-style off "D:\video\movie.mp4" English
```

字体必须存在于播放设备，否则播放器可能替换字体。

## 常用运行命令

```cmd
ASR_workflow.bat --thread 14 "D:\video\movie.mp4" English
ASR_workflow.bat --thread 14 "D:\video\drama.mkv" Japanese
ASR_workflow.bat --thread 14 "D:\video\show.mp4" Korean
```

关闭 SenseVoice 交叉核对：`--cross-check off`。关闭翻译自修复：`--translation-self-repair off`。完整参数以 `ASR_workflow.bat --help` 为准。

## 进度修复说明

V2.4.1 为统一 ASR 命令传入 `-pp`。主程序和外层日志包装器都改用即时字节块读取；控制台保留原始 CR 更新，日志将每次 CR 刷新转换为独立可搜索行。进度粒度由后端处理分段决定，不是精确音频百分比。

## 诊断与隐私

工作流保存 UTF-8 CMD 文本日志。非零退出时尝试捕获 Windows 虚拟桌面截图，并按配置生成本地诊断 ZIP。源视频和模型权重默认排除。诊断资料可能包含字幕文本和日志，分享前请检查；文件只保存在本机，不会自动上传。

## 包含范围与限制

完整 Lite ZIP 包含工作流 Python / BAT / Lua 源码、配置模板、测试和文档；不包含个人 `ASR_config.json`、媒体、ASR/PLaMo 模型权重、CrispASR / llama.cpp 可执行文件、FFmpeg 或 Vulkan DLL。

已完成 29 项自动测试和 ZIP 校验。未在真实 Intel Arc / Vulkan 长视频任务或原生 Windows CMD 中验证最终进度条视觉刷新；真实推理与最终控制台效果仍需在目标 Windows 机器上确认。翻译质量检查为启发式，不能保证所有语义判断完全正确。
