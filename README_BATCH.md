# V2.5.36 Lite — 批量入口兼容位置语言参数

## 统一的参数顺序

单文件与批量入口的常用参数保持一致。批量入口现在也兼容旧式位置语言参数：在所有输入来源之后直接写 `English`、`Japanese` 或 `Korean`；也可继续使用 `--language English`。两种语言写法二选一。

```cmd
ASR_workflow.bat --thread 14 "G:\movie\H\English\sample.mkv" --language english
ASR_batch.bat --thread 14 "G:\movie\H\English\Ashley Lane" English
ASR_batch.bat --thread 14 "G:\movie\H\English\Ashley Lane" English --recursive
```

## 批量入口参数

| 参数 | 说明 |
|---|---|
| `SOURCE` | 文件、文件夹或通配符；可传多个来源 |
| `--thread N` / `--threads N` | 每个文件使用的 ASR 线程数；可放在 SOURCE 前或后 |
| `LANGUAGE` 或 `--language LANGUAGE` | 每个来源统一使用的语音语言：English、Japanese、Korean，也支持 en/ja/ko；位置语言写在所有输入来源之后，两种写法二选一 |
| `--recursive` | 递归扫描子目录 |
| `--extensions` | 自定义扩展名列表，例如 `.mkv,.mp4,.wav`；`*` 表示任何扩展名 |
| `--stop-on-error` | 当前文件返回非零退出码时停止队列；默认失败后继续 |
| `--dry-run` | 打印实际命中的文件和命令，不启动模型 |
| `--report-dir` | JSON 汇总报告目录；默认 `ASR_workbench\logs` |
| `--version` | 显示批量入口版本 |

## 更多示例

```cmd
ASR_batch.bat --thread 8 "D:\Videos" Japanese
ASR_batch.bat --thread 8 "D:\Videos" Japanese --recursive
ASR_batch.bat --thread 8 "D:\Videos\a*.mkv" --language Japanese
ASR_batch.bat --thread 8 "D:\Videos\*.mkv" "E:\Archive\*.mp4" English
ASR_batch.bat --thread 8 "D:\Videos" --language English --extensions .mkv,.mp4,.wav
ASR_batch.bat --thread 8 "D:\Videos" --language Korean --recursive --dry-run
```

其他单文件高级参数（例如 `--rumble off`、`--translation on`）仍可放在 `--` 后面：

```cmd
ASR_batch.bat --thread 8 "D:\Videos" --language Korean --recursive -- --rumble off
```

旧版写法也继续兼容：

```cmd
ASR_batch.bat "D:\Videos" --language English -- --thread 8
```

## 输入行为

1. 直接指定的文件会被处理，即使其扩展名不在默认目录扫描列表中。
2. 扫描目录或通配符时，只纳入默认扩展名列表；可用 `--extensions` 替换列表。
3. 默认目录扫描只扫描当前层级；传入 `--recursive` 后扫描子目录。
4. 多来源重复命中的文件只处理一次，并按完整路径排序。
5. 未匹配来源会显示 `[未匹配]`，不影响其他来源；若没有任何匹配文件则退出码为 2。
6. 所有输入文件依次运行，绝不并发启动多个完整模型任务。
7. 默认失败后继续；汇总 JSON 中分别记录 `failed`、`success`、`not_run`。
8. Ctrl+C 会停止当前任务并记录已完成与未运行项目；各单文件任务仍可使用既有断点续接。
9. 位置语言参数必须放在所有输入来源之后、批量参数区内（即 `--` 之前）；与 `--language` 同时使用会报错。
10. 如果当前工作目录中确实存在名为 `English`、`Japanese` 或 `Korean` 的文件/目录，会优先把它当作输入来源；有歧义时可改用显式的 `--language`。

## 每批输出

默认报告位置：`logs\batch_YYYYMMDD_HHMMSS_<language>.json`。

报告包含版本、语言、递归状态、扩展名、单文件参数、总耗时、成功/失败/中断/未运行计数，以及逐文件退出码和耗时。批处理报告是总览，不替代单文件 QA 报告和检查点。

## 资源策略与退出码

批处理默认串行，避免多个 llama.cpp / CrispASR / Haas / Whisper 实例争用显存。不会更改每个文件的 ASR 参数或 VAD 策略。

- `0`：所有文件均成功。
- `1`：至少一个文件失败或停止后尚有文件未运行。
- `2`：参数、入口或输入文件列表有问题。
- `130`：用户按 Ctrl+C 中断。

## V2.5.35 文件名兼容

如果媒体文件名包含方括号编号，例如 `Episode [16542716].mp4`，统一入口会先检查该路径是否真实存在。存在的文件按单文件任务启动，不会因为方括号被 glob 语法识别为字符集合而再次进入批量调度。


## V2.5.36 批次启动前依赖预检

正式批量执行前，程序只做一次统一预检：读取本包同目录的 `ASR_config.json`，并根据所选语言及本次开关检查 CrispASR、llama.cpp、相应模型及工作流脚本。配置文件存在但 JSON 格式无效时立即停止；必要依赖缺失时一次性列出完整路径清单，并保证尚未启动任何视频。修正配置后原命令重跑即可。若配置文件不存在，会明确显示正在采用内置默认路径；只有这些默认路径所需的文件全部存在时才继续。
