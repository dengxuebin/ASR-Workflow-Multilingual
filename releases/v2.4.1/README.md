# ASR Workflow Unified V2.4.1 Lite — 精简完整包

**这是完整独立安装包，不是补丁包。** 以 V2.4.0 Lite 完整工作流为基线，合入 V2.4.1 CrispASR 实时进度修复；无需先安装 V2.4.0。

## 包体精简

本版安装 ZIP 由原先 79 个文件精简为 **19 个文件**（13 个必要 Python 模块、3 个 BAT 工具、配置模板、单一使用手册和包清单），压缩包大小从 380,805 bytes 降至 157,364 bytes，减少约 **58.7%**。

移除内容包括历史补丁文档、旧版独立语言流水线、开发测试脚本及测试日志、重复手册 / 历史清单和 Cmder 补全辅助文件。保留统一入口实际运行所需的导入依赖、配置合并工具和三语抽样测试入口。

## 完整功能

- 英语、日语、韩语本地 ASR，支持配置主模型和 SenseVoice 交叉核对。
- 声道补救、Audio-SRT QA、候选比较、字幕修复及完整性检查。
- 本地 PLaMo 简体中文翻译、检查点续接及三语自适应翻译自修复。
- 本地诊断日志；错误时尝试捕获 Windows 桌面并生成诊断 ZIP。
- 最终验证通过后可生成 ASS 样式中文字幕和双语字幕。双语顺序为**中文在上、原文在下**。
- V2.4.1 加入 CrispASR `-pp`，并修复内外包装器对 CR（回车）进度刷新的转发。

## 下载与完整包校验

主安装包：`ASR_workflow_unified_v2_4_1_Lite.zip`

- 大小：157,364 bytes
- SHA256：`2866340fb105e830bec3e15fc2a5a0c033053e660d01bef400aa0db281362252`
- 文件清单：见同目录 `SOURCE_MANIFEST_V2_4_1.json`
- 校验文件：`ASR_workflow_unified_v2_4_1_Lite.zip.sha256`

> 当前仓库连接可更新发布分支文档，但不能上传 GitHub Release 二进制附件。正式发布页面还需将上述完整 ZIP 作为 Release asset 上传；不要使用旧的 `Progress_Hotfix.zip` 作为主安装包。

## 安装与升级

### 全新安装
1. 解压完整 ZIP 到工作目录，例如 `D:\software\ASR_workbench`。
2. 将 `ASR_config.example.json` 复制为 `ASR_config.json`，按本机路径修改。
3. 准备 Python 3.10+、FFmpeg / FFprobe、CrispASR、对应 ASR 模型、llama.cpp 和 PLaMo 模型。
4. 在 CMD 执行 `ASR_workflow.bat --help`。

### 从 V2.3.3 / V2.4.0 升级
备份工作目录后，解压完整 ZIP 覆盖程序文件。保留原有 `ASR_config.json`。从 V2.3.3 升级时运行 `MERGE_V2_4_DEFAULTS.bat` 补齐新默认配置；它会保留现有模型路径、后端和线程设置，并在修改前创建备份。V2.4.0 用户也可以直接覆盖升级。

## 三语一键 3 分钟抽样测试

将三个视频放在安装目录的 `test_media` 子目录，文件名固定为：

- `english.mp4`
- `japan.mp4`
- `korea.mp4`

双击 `ASR_三语一键测试_3分钟.bat` 即可。脚本先从三种视频分别截取 180 秒，再依次运行英语、日语、韩语工作流。默认从 `00:01:00` 开始，使用 FFmpeg stream copy，不重新编码，输出 MKV 样本到 `_ASR_test_clips_3min`。FFprobe 检查时长，低于 178 秒或高于 182 秒的片段会被判为失败，不会误送入识别。

也可通过 CMD 指定目录、线程数和抽样起点：

```cmd
ASR_三语一键测试_3分钟.bat "D:\video\test_media" 8 00:00:00
```

参数顺序：源文件夹、线程数、开始时间、可选 FFmpeg 完整路径。默认线程数为 8，抽取长度固定为 180 秒。摘要保存在源目录的 `ASR_V2_4_1_THREE_LANGUAGE_3MIN_TEST_SUMMARY.txt`。

## 字幕字体与样式参数

标准 SRT 不保存字体和颜色。程序保留普通 SRT，并在最终字幕通过验证后额外生成 `<media>_final_zh.ass` 与 `<media>_final_bilingual.ass`。ASS 是独立软字幕，不会自动封装进视频。

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--subtitle-font` | 中文字幕字体 | `Microsoft YaHei` |
| `--subtitle-size` | 中文字幕字号（8–120） | `42` |
| `--subtitle-color` | 中文字幕颜色 | `#FFFFFF` |
| `--subtitle-original-font` | 原文行字体 | `Arial` |
| `--subtitle-original-size` | 原文行字号（8–120） | `34` |
| `--subtitle-original-color` | 原文行颜色 | `#E6E6E6` |
| `--subtitle-outline-color` | 描边颜色 | `#000000` |
| `--subtitle-outline-width` | 描边宽度 | `2.0` |
| `--subtitle-shadow` | 阴影宽度 | `0.5` |
| `--subtitle-background-color` | 底框颜色 | `#000000` |
| `--subtitle-background-alpha` | 底框透明度（0不透明，255全透明） | `128` |
| `--subtitle-opaque-box` | 是否显示整行矩形底框 | `off` |
| `--subtitle-bold` | 中文字幕加粗 | `off` |
| `--subtitle-italic` | 中文字幕斜体 | `off` |
| `--subtitle-alignment` | ASS 对齐 1–9；2为底部居中 | `2` |
| `--subtitle-style` | 是否生成 ASS | `on` |

颜色使用 `#RRGGBB`。左 / 右 / 垂直边距不是命令行参数，在 `ASR_config.json` 的 `subtitle_style` 中设置：

```json
"subtitle_style": {
  "margin_left": 60,
  "margin_right": 60,
  "margin_vertical": 38
}
```

完整样式示例：

```cmd
ASR_workflow.bat --subtitle-font "Microsoft YaHei" --subtitle-size 46 --subtitle-color "#FFFFFF" --subtitle-original-font "Yu Gothic UI" --subtitle-original-size 32 --subtitle-original-color "#FFF0B3" --subtitle-outline-color "#000000" --subtitle-outline-width 2.5 --subtitle-shadow 0.5 --subtitle-background-color "#000000" --subtitle-background-alpha 128 --subtitle-opaque-box off --subtitle-alignment 2 "D:\video\drama.mkv" Japanese
```

## 普通运行命令

```cmd
ASR_workflow.bat --thread 14 "D:\video\movie.mp4" English
ASR_workflow.bat --thread 14 "D:\video\drama.mkv" Japanese
ASR_workflow.bat --thread 14 "D:\video\show.mp4" Korean
```

## 验证范围与限制

本次完成 13 个发布 Python 模块编译、CLI 版本 / 帮助检查、29 项回归测试、包内清单哈希检查及 ZIP CRC 检查。三分钟 BAT 已做静态检查，等效 FFmpeg stream-copy 冒烟测试生成 180.011 秒样本。

尚未在原生 Windows CMD 中执行 BAT，也未在 Intel Arc / Vulkan 上进行真实 ASR、PLaMo 或三语言端到端推理。实际 Windows 控制台进度刷新仍需目标机器验证。模型翻译质量检查是启发式的，不保证所有语义判断完全正确。
