# V2.4.1 Lite 完整版构建与验证记录

## 构建组成
- 基线：V2.4.0 Lite 完整包。
- 合入 V2.4.1 Hotfix 的四个运行文件：`ASR_workflow.py`、`ASR_workflow.bat`、`run_logged.py`、`process_stream.py`。
- 示例配置及配置合并工具版本标记更新为 2.4.1。
- `IDENTITY_COMPAT_VERSION` 保持 `2.3.3`，ASR / 音频 / VAD / QA 处理身份不变。

## 自动化检查
- PASS：完整 Lite 目录 39 个 Python 文件编译。
- PASS：`ASR_workflow.py --version` 返回 `ASR_workflow 2.4.1`。
- PASS：CLI help 显示所有字幕样式参数。
- PASS：V2.4.0 基线回归测试 25 项通过。
- PASS：新增 V2.4.1 进度专项测试 4 项通过；总计 29 项通过。
- PASS：Cohere V2、SenseVoice 和 Parakeet 命令均且仅含一个 `-pp`。
- PASS：CR 更新在分块读取中保留原始控制台刷新，并在日志中变成独立可搜索行。
- PASS：内层、外层流程均调用共享 `forward_process_output()`。
- PASS：配置合并工具更新配置版本标记，并保留用户设置、只补缺失默认项。
- PASS：ZIP CRC、文件路径唯一性和 SHA256 检查。

## 未执行
- 未在真实 Intel Arc / Vulkan 环境执行长视频 ASR。
- 未在原生 Windows CMD 中实测控制台进度条视觉刷新。
- 未执行真实 PLaMo GGUF 推理或三语媒体端到端运行。
- 未在实际 Windows 桌面验证 Win32 虚拟桌面截图捕获。
- 进度粒度依赖后端分段，不是精确音频百分比；翻译语义仍有启发式检查的限制。
