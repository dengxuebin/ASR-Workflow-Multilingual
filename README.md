# ASR Workflow Unified — V2.5.31 Lite

**V2.5.31 Lite 在 V2.5.30 基础上加入原生多文件批量处理入口。** 原有英语、日语、韩语单文件 ASR、QA/Rumble、修复、翻译、字幕输出和断点续接流程保持独立；批处理只负责按顺序调度这些单文件任务。

## 新增：批量处理

新增 ASR_batch.bat / ASR_batch.py，支持：
- 一个媒体文件、一个目录或多个输入来源。
- 通配符，例如 D:\Videos\a*.mkv。
- 默认扫描常见音频/视频格式；可以用 --extensions 自定义扩展名。
- --recursive 递归扫描子目录。
- 多来源自动去重、按文件路径排序。
- 串行执行，避免多个 ASR / 翻译模型同时争用 GPU 显存。
- 单个文件失败后默认继续处理后续文件；--stop-on-error 可改为遇错停止。
- 每批生成 JSON 汇总报告，记录每个文件的状态、退出码、耗时和未匹配输入。
- --dry-run 只显示匹配到的文件与命令，不启动模型。

## CMD 快速使用

在解压后的工作目录中打开 CMD：

### 处理一个目录（默认不递归）
~~~cmd
ASR_batch.bat "D:\Videos" --language Japanese -- --thread 8
~~~
### 递归处理目录及其子目录
~~~cmd
ASR_batch.bat "D:\Videos" --language Japanese --recursive -- --thread 8
~~~
### 通配符
~~~cmd
ASR_batch.bat "D:\Videos\a*.mkv" --language Japanese -- --thread 8
~~~
### 多个目录或通配符
~~~cmd
ASR_batch.bat "D:\Videos\*.mkv" "E:\Archive\*.mp4" --language English -- --thread 8
~~~
### 自定义目录扫描的文件类型
~~~cmd
ASR_batch.bat "D:\Videos" --language English --extensions .mkv,.mp4,.wav -- --thread 8
~~~
### 传递原有单文件流程参数
-- 前是批处理参数；-- 后的参数会原样传给每个单文件任务：
~~~cmd
ASR_batch.bat "D:\Videos" --language Korean --recursive -- --thread 8 --rumble off
~~~
### 预览匹配清单，不启动 ASR
~~~cmd
ASR_batch.bat "D:\Videos" --language Japanese --recursive --dry-run -- --thread 8
~~~
### 遇到失败立即停止
~~~cmd
ASR_batch.bat "D:\Videos" --language English --stop-on-error -- --thread 8
~~~

## 原有单文件用法仍然有效

~~~cmd
ASR_workflow.bat "D:\Videos\sample.mp4" English --thread 8
ASR_workflow.bat "D:\Videos\sample.mkv" Japanese --thread 8
ASR_workflow.bat "D:\Videos\sample.mp4" Korean --thread 8
~~~

## 配置、升级与外部依赖

- 本 ZIP 是完整 Lite 源码/脚本包，不包含 ASR_config.json、模型权重、CrispASR、llama.cpp、Vulkan DLL、FFmpeg、用户媒体、日志或运行检查点。
- 保留你现有安装目录中的 ASR_config.json、自定义术语表、模型、检查点和输出。不要用 ZIP 中的 ASR_config.example.json 覆盖自己的配置；如需新建配置，再复制示例模板并按本机路径修改。
- 建议先备份工作目录，再将 ZIP 解压到新的空目录进行验证；确认可用后再按需替换旧脚本。
- Python 3.10+、FFmpeg、CrispASR、llama.cpp 和对应语言模型仍需由本机提供。

批处理不改变单个文件内部的 ASR / VAD / QA / Rumble / 翻译策略，不会通过降低识别覆盖来加快批处理。每个文件继续使用原工作流自己的断点续接和输出目录。完整用法见 README_BATCH.md 与 README_统一多语言ASR工作流.md。
