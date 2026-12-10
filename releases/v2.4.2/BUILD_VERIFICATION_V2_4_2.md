# V2.4.2 Heartbeat Update — 构建与验证

## 包体
- 完整独立 Lite 安装包；基线为 V2.4.1 精简完整包。
- 19 个文件：13 个 Python 运行模块、3 个 BAT、配置模板、README 和 PACKAGE_MANIFEST。
- ZIP 大小：159,616 bytes。
- SHA256：`0f31f4a10052d0b288de5d89d241d2a060d7774d3a8e07b809541aac0ec182ce`。

## 检查结果
- PASS：13 个发布 Python 运行模块编译。
- PASS：`ASR_workflow.py --version` → `ASR_workflow 2.4.2`。
- PASS：CLI help 与字幕样式参数。
- PASS：31 项回归和心跳测试。
- PASS：子进程心跳出现在控制台和模型日志。
- PASS：外层工作流心跳出现在控制台和总日志。
- PASS：CR 真实进度转发未回归，静默时 idle 回调触发。
- PASS：包内清单所有文件 SHA256 和字节数一致。
- PASS：ZIP CRC、19 个唯一路径；无测试脚本和日志文件混入安装包。
- PASS：三语 3 分钟测试 BAT 保留。

## 未执行
- 未在原生 Windows CMD / BAT 环境执行。
- 未在用户的 Intel Arc / Vulkan 上执行真实长音频 Cohere V2 推理。
- 未获取 Cohere V2 单次长音频调用的后端真实内部百分比回调。

心跳默认间隔：模型子任务 15 秒；外层工作流 60 秒。心跳是 elapsed-time 状态，不是识别百分比或 ETA。未通过强制音频切割制造虚假进度。
