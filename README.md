# ASR Workflow Unified — V2.5.33 Lite

**V2.5.33 Lite 让批量入口也兼容旧式位置语言参数。** 批量命令可在全部输入来源之后直接写 `English` / `Japanese` / `Korean`，也可继续使用 `--language English`；线程参数 `--thread N` 仍可放在输入路径前后。单文件识别、三语管线、QA/Rumble、翻译修复和断点续接仍沿用原有实现。

## 批量处理

新增的 `ASR_batch.bat` / `ASR_batch.py` 支持目录、通配符、多个输入来源、递归扫描、自定义扩展名、去重和串行处理。每批生成 JSON 总览；单个文件失败默认继续后续任务。

## 统一 CMD 命令写法

单文件和批量入口现在使用一致的参数顺序：

```cmd
ASR_workflow.bat --thread 14 "D:\Videos\sample.mkv" --language English
ASR_batch.bat --thread 14 "D:\Videos" English
ASR_batch.bat --thread 14 "D:\Videos" English --recursive
```

需要扫描子文件夹时，只需额外加 `--recursive`。线程数 `--thread 14` 不再需要放进额外的 `--` 分隔符后面。

## 批量处理示例

```cmd
ASR_batch.bat --thread 14 "G:\movie\H\English\Ashley Lane" English
ASR_batch.bat --thread 14 "G:\movie\H\English\Ashley Lane" --language english --recursive
ASR_batch.bat --thread 14 "D:\Videos\a*.mkv" --language Japanese
ASR_batch.bat --thread 8 "D:\Videos\*.mkv" "E:\Archive\*.mp4" English
ASR_batch.bat --thread 8 "D:\Videos" --language Korean --extensions .mkv,.mp4,.wav
ASR_batch.bat --thread 8 "D:\Videos" --language English --stop-on-error
ASR_batch.bat --thread 8 "D:\Videos" --language Japanese --recursive --dry-run
```

其他较少使用的单文件高级参数仍可通过旧式 `--` 分隔符传递，例如：

```cmd
ASR_batch.bat --thread 14 "D:\Videos" --language English -- --rumble off --translation on
```

旧版写法 `ASR_batch.bat "D:\Videos" --language English -- --thread 14` 仍兼容。位置语言与 `--language` 不能同时使用；位置语言须写在全部来源之后、`--` 之前。若存在同名的相对文件/目录，程序优先将其视为来源。

## 旧单文件命令仍兼容

以下旧格式仍可继续使用：

```cmd
ASR_workflow.bat "D:\Videos\sample.mp4" English --thread 8
ASR_workflow.bat "D:\Videos\sample.mkv" Japanese --thread 8
ASR_workflow.bat "D:\Videos\sample.mp4" Korean --thread 8
```

## 外部依赖与配置保护

- ZIP 是完整 Lite 源码/脚本包，不包含 `ASR_config.json`、模型权重、CrispASR、llama.cpp、Vulkan DLL、FFmpeg、用户媒体、日志或运行检查点。
- 保留现有安装目录中的 `ASR_config.json`、自定义术语表、模型、检查点和输出；不要用示例配置覆盖自己的配置。
- 建议先备份工作目录，再解压到新的空目录验证。
- Python 3.10+、FFmpeg、CrispASR、llama.cpp 和对应语言模型仍需由本机提供。

批处理默认串行，不会并发启动多套模型争用 GPU 显存，也不改变每个文件的 ASR/VAD/QA/Rumble/翻译策略。完整参数说明见 `README_BATCH.md` 和 `README_统一多语言ASR工作流.md`。