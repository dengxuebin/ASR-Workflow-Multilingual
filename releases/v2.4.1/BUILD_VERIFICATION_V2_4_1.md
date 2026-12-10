# V2.4.1 Lite 精简完整包 — 构建与验证

## 构建组成
- 基线：V2.4.0 Lite 完整运行时。
- 合入：V2.4.1 进度修复文件。
- 完整 ZIP 独立安装，无需先装 V2.4.0。
- 包体 19 个文件：13 个 Python 模块、3 个 BAT、1 个 JSON 配置模板、README、PACKAGE_MANIFEST。
- 保留统一入口所需依赖、配置合并工具和三语 3 分钟测试入口；移除旧流程、历史文档、测试脚本 / 日志和 Cmder 辅助文件。

## 检查结果
- PASS：13 个发布 Python 模块编译。
- PASS：`ASR_workflow.py --version` → `ASR_workflow 2.4.1`。
- PASS：`ASR_workflow.py --help`。
- PASS：V2.4.0 回归 + V2.4.1 进度专项测试，共 29 项。
- PASS：包内 18 个非自引用文件的大小与 SHA256 校验。
- PASS：三语 3 分钟 BAT 静态检查，先抽取三份片段，再运行三语工作流。
- PASS：等效 FFmpeg stream-copy 冒烟测试，样本时长 180.011 秒。
- PASS：ZIP CRC、19 个路径唯一。

## 安装包摘要
- 文件：`ASR_workflow_unified_v2_4_1_Lite.zip`
- 大小：157364 bytes
- SHA256：`2866340fb105e830bec3e15fc2a5a0c033053e660d01bef400aa0db281362252`
- 相比旧完整包 380,805 bytes，减少约 58.7%。

## 未执行
- 未在原生 Windows CMD 中运行三语 BAT。
- 未执行真实 Intel Arc / Vulkan ASR 长视频任务。
- 未执行真实 PLaMo GGUF 推理或三语媒体端到端运行。
- 未在 Windows 桌面执行 Win32 虚拟桌面截图验证。
