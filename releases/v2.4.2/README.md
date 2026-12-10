# ASR Workflow Unified V2.4.2 Lite

**V2.4.2 是完整独立安装包，不是单独补丁。** 它以 V2.4.1 精简完整 Lite 为基线，加入长时间无子进程输出时的运行心跳；无需先安装 V2.4.0 / V2.4.1。

## 本版调整：静默阶段运行心跳

- 继续把 CrispASR 的真实 CR / CRLF 进度输出即时转发到 CMD。
- ASR / FFmpeg / QA 子进程默认在连续 15 秒没有新输出时显示一次心跳，包含已运行时间，并写入对应子进程日志。
- 外层整个工作流默认在连续 60 秒没有新输出时显示一次总体心跳，并写入总控制台日志。
- 有新的子进程输出时，静默计时重新开始。
- 可用 CMD 环境变量调整频率：
  `ASR_PROGRESS_HEARTBEAT_SECONDS`（默认 15 秒）和 `ASR_WORKFLOW_HEARTBEAT_SECONDS`（默认 60 秒）。

**重要限制：心跳只表示进程仍在运行并展示已运行时间，不是识别完成百分比，也不提供 ETA。** CrispASR 的 `-pp` 仍会按原样透传后端实际提供的进度事件；Cohere V2 的整段音频单次调用路径可能不提供中间百分比，因此本版不伪造进度，也不强制切割长音频。

## 完整功能沿袭

保留 V2.4.1 精简完整包的英语 / 日语 / 韩语本地 ASR、多模型交叉核对、声道补救、QA 与补漏、PLaMo 中文翻译和翻译自修复、本地诊断捕获、ASS 字幕样式、配置合并以及三语一键 3 分钟抽样测试。双语字幕中文在上、原文在下。

## 精简包内容

- 共 19 个文件：13 个必要 Python 运行模块、3 个 BAT、配置模板、README 和包清单。
- 不包含历史补丁、旧版独立流水线、开发测试文件、测试日志、重复文档、模型权重和外部运行时。
- 包含 `ASR_三语一键测试_3分钟.bat`：分别截取英语、日语、韩语各 180 秒，再依次运行完整工作流。

## 安装与升级

1. 解压完整 ZIP 到工作目录，例如 `D:\software\ASR_workbench`。
2. 首次安装时复制 `ASR_config.example.json` 为 `ASR_config.json`，再按本机路径修改。
3. 从 V2.3.3 / V2.4.0 / V2.4.1 升级时，备份目录后解压覆盖程序文件，保留个人 `ASR_config.json`。从 V2.3.3 或更早 V2.4 配置升级时运行 `MERGE_V2_4_DEFAULTS.bat` 补齐缺失默认项。
4. 在 CMD 运行 `ASR_workflow.bat --help`；`ASR_workflow.py --version` 应返回 `ASR_workflow 2.4.2`。

## 常用命令

```cmd
ASR_workflow.bat --thread 14 "D:\video\movie.mp4" English
ASR_workflow.bat --thread 14 "D:\video\drama.mkv" Japanese
ASR_workflow.bat --thread 14 "D:\video\show.mp4" Korean
```

三语 3 分钟抽样：将 `english.mp4`、`japan.mp4`、`korea.mp4` 放入 `test_media`，双击 `ASR_三语一键测试_3分钟.bat`。脚本会先提取三段 180 秒样本，再运行三语工作流并生成摘要。

## 验证结果

31 项回归和心跳测试通过；13 个运行模块编译通过；版本 / 帮助、清单哈希、ZIP CRC 和 19 个唯一文件路径检查通过。心跳专项测试确认子任务心跳写入控制台和模型日志，外层工作流心跳写入控制台和总日志。

尚未在原生 Windows CMD 中执行 BAT，也没有在用户的 Intel Arc / Vulkan 设备上运行真实两小时 Cohere V2 任务。真实百分比仍依赖 CrispASR 后端是否提供中间进度事件。

## 完整包信息

- 文件：`ASR_workflow_unified_v2_4_2_Lite.zip`
- 大小：159,616 bytes
- SHA256：`0f31f4a10052d0b288de5d89d241d2a060d7774d3a8e07b809541aac0ec182ce`
- 校验文件：`ASR_workflow_unified_v2_4_2_Lite.zip.sha256`

GitHub 仓库连接可以更新此发布分支的源文档和清单，但当前不提供上传 GitHub Release 二进制附件的操作。请在 Releases 页面上传此完整 ZIP 及其 SHA256 文件；不要把旧的 V2.4.1 progress-only hotfix 当作主安装包。
