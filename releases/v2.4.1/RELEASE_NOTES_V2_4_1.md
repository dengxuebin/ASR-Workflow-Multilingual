# ASR Workflow Unified V2.4.1 Lite — 发布说明

## 发布定位
V2.4.1 是完整独立安装包，不是单独补丁。它以 V2.4.0 Lite 完整版为基线，将进度输出修复直接合入完整目录；用户无需先安装 V2.4.0。

## 继承的 V2.4.0 完整功能
- 英语、日语、韩语统一本地 ASR 工作流及模型交叉核对。
- 声道补救、音频时间轴策略、QA、补漏和字幕完整性验证。
- PLaMo 简体中文翻译与自适应翻译自修复，支持检查点续接。
- 本地 CMD 日志、错误时虚拟桌面截图尝试和诊断 ZIP。
- ASS 字幕样式副本，双语字幕中文在上、原文在下。
- 完整配置模板、配置合并工具、测试和文档。

## V2.4.1 新增修复：CrispASR 实时进度
1. 统一 ASR `model_command()` 加入 `-pp`，请求 CrispASR 显示后端片段级进度。
2. 内层 `ASR_workflow.py` 改用即时字节块读取和转发，不再依赖 LF 行结束。
3. 外层 `run_logged.py` 使用同一转发器；控制台保留原始 CR 更新，文本日志把 CR 刷新规范化为独立行。
4. `process_stream.py` 提供共享输出转发和 CR 日志规范化逻辑。

进度是后端内部片段级状态，不承诺精确音频百分比。此次未改动 ASR 模型、解码、VAD、QA 或翻译算法，处理身份兼容性仍为 `2.3.3`。

## 字幕样式
README 已补齐字体、字号、颜色、描边、阴影、底框、粗体、斜体、对齐等命令行参数，并明确左 / 右 / 垂直边距通过 `ASR_config.json` 的 `subtitle_style.margin_left`、`margin_right`、`margin_vertical` 设置，而不是命令行参数。SRT 不携带样式；ASS 是独立软字幕，不会自动封装进视频。

## 升级方式
- 全新安装：直接解压完整 V2.4.1 Lite ZIP 并创建 `ASR_config.json`。
- 从 V2.3.3 或 V2.4.0 升级：解压完整 ZIP 覆盖程序文件；保留个人 `ASR_config.json`。V2.3.3 升级后运行 `MERGE_V2_4_DEFAULTS.bat`。
