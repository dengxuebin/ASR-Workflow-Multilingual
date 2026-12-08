# 统一多语言本地 ASR 工作流（英语 / 日语 / 韩语）

**当前版本：V2.1.3.1 Lite**

本项目提供 Windows 本地字幕工作流：语音识别 → QA/Rumble 交叉核对 → 修复与补漏 → 简体中文翻译 → 中文在上、原文在下的双语 SRT。

## 下载与项目文档

- [V2.1.3.1 Lite 发布包（GitHub Release）](https://github.com/dengxuebin/ASR-Workflow-Multilingual/releases/tag/v2_1_3_1_Lite)
- [完整安装与参数说明](README_统一多语言ASR工作流.md)
- [V2.1.3.1 发布说明](RELEASE_NOTES_V2_1_3_1.md)
- [通用配置模板](ASR_config.example.json)
- [源码文件校验清单](SOURCE_MANIFEST_V2_1_3_1.json)

## 支持语言

| 源语言 | 主要流程 | 输出 |
|---|---|---|
| English | Parakeet → QA/Rumble → 英文修复 | 英文、中文、中文在上/英文在下双语 SRT |
| Japanese | Haas → QA/Rumble → 翻译补漏 | 日文、中文、中文在上/日文在下双语 SRT |
| Korean | Whisper Large-v3 Turbo → QA/Rumble → 翻译补漏 | 韩文、中文、中文在上/韩文在下双语 SRT |

完整 Python / BAT 源码现已直接保存在仓库根目录，可从 ASR_workflow.py 和 ASR_workflow.bat 开始阅读。

## 快速开始

1. 从 [GitHub Releases](https://github.com/dengxuebin/ASR-Workflow-Multilingual/releases) 下载 V2.1.3.1 Lite ZIP 并解压到 ASR_workbench 文件夹。
2. 安装 Python 3.10+、FFmpeg，以及工作流需要的 CrispASR、llama.cpp 和模型权重。模型文件不随本仓库分发。
3. 复制 ASR_config.example.json 为 ASR_config.json，按本机路径编辑。默认值 C:\ASR\... 仅作示例。
4. 在 CMD 中执行：

~~~cmd
ASR_workflow.bat "C:\Videos\sample.mp4" English --thread 8
ASR_workflow.bat "C:\Videos\sample.mkv" Japanese --thread 8
ASR_workflow.bat "C:\Videos\sample.mp4" Korean --thread 8
~~~

默认启用断点续接和翻译自动补救，不自动打开 HTML 报告。双语字幕为中文在上、原文在下。

## 三语测试

将 japan.mp4、englishi.mp4、korea.mp4 放进 test_media 文件夹（与 BAT 同级），然后在 CMD 运行 ASR_三语一键测试.bat。也可以设置 ASR_TEST_SOURCE_DIR 指向其他媒体目录，设置 FFMPEG_EXE 覆盖 FFmpeg 路径。

## 重要说明

- 项目不包含模型权重、CrispASR、llama.cpp、Vulkan DLL、FFmpeg、用户视频或运行日志。
- 具体模型的下载来源、再分发条件和使用限制请分别遵循上游项目及模型许可。
- 自动质量检查不等于人工语义校对，不能保证 ASR 完全无漏听或翻译完全无误。
- 当前 Release 提供可直接解压使用的 Lite ZIP；仓库 main 分支也保存了与该发布包对应的源代码文件。
- 仓库尚未指定开源许可证。
