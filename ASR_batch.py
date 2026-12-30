#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Serial multi-file launcher for the existing ASR_workflow.py pipeline."""
from __future__ import annotations
import argparse, datetime as dt, glob, json, os, subprocess, sys, time
from pathlib import Path

VERSION = "2.5.36"
ROOT = Path(__file__).resolve().parent
WORKFLOW = ROOT / "ASR_workflow.py"
DEFAULT_EXTENSIONS = {
    ".mkv", ".mp4", ".mov", ".avi", ".webm", ".m4v", ".mpg", ".mpeg",
    ".wmv", ".flv", ".ts", ".m2ts", ".mp3", ".wav", ".m4a", ".flac",
    ".aac", ".ogg", ".opus", ".wma", ".aiff", ".aif",
}
LANGUAGES = {
    "en": "English", "english": "English", "英文": "English", "英语": "English",
    "ja": "Japanese", "japanese": "Japanese", "日文": "Japanese", "日语": "Japanese",
    "ko": "Korean", "korean": "Korean", "韩文": "Korean", "韩语": "Korean",
}

def language_value(value):
    result = LANGUAGES.get(str(value).strip().lower())
    if not result:
        raise argparse.ArgumentTypeError("语言必须是 English、Japanese 或 Korean，也可用 en/ja/ko")
    return result

def normalize_position_language(batch_args):
    """Allow a trailing language token as an alternative to --language.

    Existing files/directories named exactly like a language remain sources.
    Option values are skipped so values such as --report-dir English are safe.
    """
    explicit_language = any(
        token == "--language" or token.startswith("--language=")
        for token in batch_args
    )
    value_options = {"--thread", "--threads", "--extensions", "--report-dir", "--language"}
    candidates = []
    source_seen = False
    i = 0
    while i < len(batch_args):
        token = str(batch_args[i])
        if token == "--":
            break
        if token.startswith("-"):
            option = token.split("=", 1)[0]
            if "=" not in token and option in value_options:
                i += 2
            else:
                i += 1
            continue
        if token.strip().lower() in LANGUAGES and source_seen:
            # A real relative/absolute path called "English", "Japanese", etc. wins.
            if not Path(token).expanduser().exists():
                candidates.append(i)
            else:
                source_seen = True
        else:
            source_seen = True
        i += 1

    if not candidates:
        return list(batch_args)
    if explicit_language:
        raise ValueError("位置语言参数与 --language 不能同时使用；请保留其中一种。")
    index = candidates[-1]
    language = batch_args[index]
    return list(batch_args[:index]) + list(batch_args[index + 1:]) + ["--language", language]


def parse_extensions(value):
    parts = value.split(",") if isinstance(value, str) else list(value)
    result = {("." + p.strip().lower().lstrip(".")) if p.strip() != "*" else "*" for p in parts if p.strip()}
    if not result:
        raise ValueError("扩展名列表不能为空")
    return result

def _allowed(path, extensions):
    return "*" in extensions or path.suffix.lower() in extensions

def collect_media_files(sources, extensions=None, recursive=False):
    """Expand folders, explicit files and wildcard sources; deduplicate and sort."""
    allowed = extensions or DEFAULT_EXTENSIONS
    found, unmatched = {}, []
    for raw in sources:
        raw = str(raw).strip().strip('"')
        if not raw:
            continue
        source = Path(raw).expanduser()
        if source.is_file():
            p = source.resolve()
            found.setdefault(os.path.normcase(str(p)), p)
            continue
        if source.is_dir():
            iterator = source.rglob("*") if recursive else source.iterdir()
            matches = [p for p in iterator if p.is_file() and _allowed(p, allowed)]
        elif glob.has_magic(raw):
            if recursive and "**" not in raw and source.parent.is_dir() and not glob.has_magic(str(source.parent)):
                matches = [p for p in source.parent.rglob(source.name) if p.is_file() and _allowed(p, allowed)]
            else:
                matches = [Path(p) for p in glob.glob(raw, recursive=True)
                           if Path(p).is_file() and _allowed(Path(p), allowed)]
        else:
            unmatched.append(raw)
            continue
        if not matches:
            unmatched.append(raw)
        for p in matches:
            p = p.resolve()
            found.setdefault(os.path.normcase(str(p)), p)
    return sorted(found.values(), key=lambda p: str(p).casefold()), unmatched

def build_parser():
    p = argparse.ArgumentParser(
        prog="ASR_batch.bat",
        description="批量调度文件、文件夹或通配符；每个文件独立调用原 ASR_workflow.py，默认串行。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=("统一参数写法（--language 和末尾位置语言二选一）：\n"
                '  ASR_batch.bat --thread 8 "D:\\Videos" Japanese --recursive\n'
                '  ASR_batch.bat --thread 8 "D:\\Videos\\a*.mkv" --language Japanese\n'
                '  ASR_batch.bat --thread 8 "D:\\Videos\\*.mkv" "E:\\Archive\\*.mp4" --language English\n'
                "原单文件工作流的其他高级参数仍可写在 -- 之后；--thread 可直接放在输入路径前后。"))
    p.add_argument("sources", nargs="+", help="一个或多个文件、目录或通配符")
    p.add_argument("--language", required=True, type=language_value, help="English/Japanese/Korean 或 en/ja/ko")
    p.add_argument("--thread", "--threads", dest="workflow_thread", type=int, default=None,
                   help="每个文件使用的 ASR 线程数；直接传递给单文件工作流，可放在输入路径前后")
    p.add_argument("--recursive", action="store_true", help="递归扫描子目录")
    p.add_argument("--extensions", default=",".join(sorted(DEFAULT_EXTENSIONS)),
                   help="目录/通配符扫描的扩展名，逗号分隔；* 表示全部扩展名")
    p.add_argument("--stop-on-error", action="store_true", help="遇到首个失败后停止；默认继续")
    p.add_argument("--dry-run", action="store_true", help="只显示匹配结果和命令，不启动模型")
    p.add_argument("--report-dir", default="", help="JSON 汇总报告目录；默认是本包 logs")
    p.add_argument("--version", action="version", version=f"ASR_batch {VERSION}")
    return p

def inspect_batch_dependencies(files, language, workflow_args):
    """Resolve the same dependency set as the single-file workflow, exactly once."""
    import ASR_workflow as workflow

    _cfg, config_status, config_detail = workflow._read_config()
    result = {
        "config_path": str(workflow.CONFIG_PATH.resolve()),
        "config_status": config_status,
        "config_detail": config_detail,
        "required": [],
        "missing": [],
        "argument_error": "",
    }
    if config_status == "invalid":
        result["argument_error"] = "ASR_config.json 格式错误：" + config_detail
        return result

    parser = workflow.build_parser()
    try:
        workflow_args_ns = parser.parse_args([str(files[0]), language, *workflow_args])
    except SystemExit as exc:
        result["argument_error"] = f"单文件工作流参数无效（exit={exc.code}）。"
        return result

    if workflow_args_ns.language_option is not None and workflow_args_ns.language_option != language:
        result["argument_error"] = "批量语言参数与转发的 --language 参数不一致。"
        return result

    required = workflow.required_external_paths(workflow_args_ns)
    result["required"] = [str(path) for path in required]
    result["missing"] = [str(path) for path in required if not path.is_file()]
    return result


def print_batch_preflight(result, language, file_count):
    print("\\n" + "=" * 72)
    print("批次启动前依赖预检")
    print(f"语言：{language} | 待处理文件：{file_count}")
    print(f"配置文件：{result['config_path']}")
    if result["config_status"] == "ok":
        print("配置状态：已成功读取 ASR_config.json")
    elif result["config_status"] == "missing":
        print("配置状态：未找到 ASR_config.json，将使用内置默认路径")
    else:
        print("配置状态：读取失败")
    if result["argument_error"]:
        print("预检失败：" + result["argument_error"])
        print("尚未启动任何视频。请先修正配置或命令参数。")
        print("=" * 72)
        return False
    if result["missing"]:
        print(f"预检失败：发现 {len(result['missing'])} 个必要文件不存在：")
        for path in result["missing"]:
            print("  - " + path)
        print("尚未启动任何视频。请修正 ASR_config.json 中的路径，或用命令行参数覆盖后重试。")
        print("=" * 72)
        return False
    print(f"预检通过：{len(result['required'])} 个必要依赖均已找到。")
    if result["config_status"] == "missing":
        print("提示：当前未使用外部配置文件；若需自定义安装路径，请创建 ASR_config.json。")
    print("即将按队列逐个启动原有单文件 ASR 流程。")
    print("=" * 72)
    return True


def _write_report(path, data):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")
        return True
    except OSError as exc:
        print(f"警告：批处理报告写入失败：{path} ({exc})", file=sys.stderr)
        return False

def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        i = raw.index("--")
        batch_args, workflow_args = raw[:i], raw[i + 1:]
    else:
        batch_args, workflow_args = raw, []
    parser = build_parser()
    try:
        batch_args = normalize_position_language(batch_args)
    except ValueError as exc:
        parser.error(str(exc))
    args = parser.parse_args(batch_args)
    if args.workflow_thread is not None:
        if args.workflow_thread < 1:
            parser.error("--thread/--threads 必须至少为 1")
        if "--thread" in workflow_args or "--threads" in workflow_args:
            parser.error("--thread 不要同时放在主参数区和旧式 -- 分隔符后")
        workflow_args = ["--thread", str(args.workflow_thread), *workflow_args]
    if not WORKFLOW.is_file():
        print(f"ERROR：找不到单文件工作流：{WORKFLOW}", file=sys.stderr)
        return 2
    try:
        extensions = parse_extensions(args.extensions)
    except ValueError as exc:
        parser.error(str(exc))
    files, unmatched = collect_media_files(args.sources, extensions, args.recursive)
    for item in unmatched:
        print(f"[未匹配] {item}")
    if not files:
        print("ERROR：没有找到媒体文件。请检查输入路径、通配符或扩展名。", file=sys.stderr)
        return 2

    commands = [[sys.executable, "-u", str(WORKFLOW), str(media), args.language, *workflow_args] for media in files]
    print("=" * 72)
    print(f"ASR 批处理 {VERSION} | {args.language} | 共 {len(files)} 个文件")
    print("执行方式：串行；每个文件仍使用原有独立检查点和断点续接。")
    print("失败处理：默认记录失败并继续；可用 --stop-on-error 改为遇错停止。")
    if workflow_args:
        print("单文件参数：" + subprocess.list2cmdline(workflow_args))
    print("=" * 72)
    if args.dry_run:
        for n, (media, cmd) in enumerate(zip(files, commands), 1):
            print(f"[{n:03d}/{len(files):03d}] {media}")
            print("  " + subprocess.list2cmdline(cmd))
        print("Dry-run 完成；没有启动模型。")
        return 0

    preflight = inspect_batch_dependencies(files, args.language, workflow_args)
    if not print_batch_preflight(preflight, args.language, len(files)):
        return 2

    now = dt.datetime.now().astimezone()
    stamp = now.strftime("%Y%m%d_%H%M%S")
    report_dir = Path(args.report_dir).expanduser().resolve() if args.report_dir else ROOT / "logs"
    report_path = report_dir / f"batch_{stamp}_{args.language.lower()}.json"
    records, interrupted, stopped = [], False, False
    t_all = time.perf_counter()

    for n, (media, cmd) in enumerate(zip(files, commands), 1):
        print("\n" + "#" * 72)
        print(f"[{n:03d}/{len(files):03d}] 正在处理：{media}")
        print("#" * 72, flush=True)
        started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        t0, proc = time.perf_counter(), None
        try:
            env = os.environ.copy()
            env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
            proc = subprocess.Popen(cmd, cwd=os.getcwd(), env=env)
            rc = proc.wait()
            status = "success" if rc == 0 else "failed"
        except KeyboardInterrupt:
            interrupted, rc, status = True, 130, "interrupted"
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        except OSError as exc:
            rc, status = 127, "failed"
            print(f"启动 ASR 子进程失败：{exc}", file=sys.stderr)
        elapsed = round(time.perf_counter() - t0, 3)
        records.append({"index": n, "media": str(media), "status": status, "exit_code": rc,
                        "started_at": started,
                        "completed_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                        "elapsed_seconds": elapsed})
        print(f"[{n:03d}/{len(files):03d}] {status.upper()} | exit={rc} | {elapsed:.1f}s")
        if interrupted:
            break
        if status == "failed" and args.stop_on_error:
            stopped = True
            break

    completed = {x["media"] for x in records}
    for n, media in enumerate(files, 1):
        if str(media) not in completed:
            records.append({"index": n, "media": str(media), "status": "not_run", "exit_code": None,
                            "started_at": None, "completed_at": None, "elapsed_seconds": 0.0})
    counts = {key: sum(x["status"] == key for x in records)
              for key in ("success", "failed", "interrupted", "not_run")}
    elapsed_all = round(time.perf_counter() - t_all, 3)
    report = {
        "batch_version": VERSION, "language": args.language, "recursive": args.recursive,
        "thread": args.workflow_thread,
        "extensions": sorted(extensions), "serial_execution": True, "workflow_arguments": workflow_args,
        "started_at": now.isoformat(timespec="seconds"),
        "completed_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_seconds": elapsed_all, "counts": counts, "unmatched_sources": unmatched,
        "stopped_early": stopped, "interrupted": interrupted,
        "items": sorted(records, key=lambda x: x["index"]),
    }
    wrote = _write_report(report_path, report)
    print("\n" + "=" * 72)
    print(f"汇总：总数 {len(files)} | 成功 {counts['success']} | 失败 {counts['failed']} | 未运行 {counts['not_run']}")
    print(f"总耗时：{elapsed_all:.1f} 秒")
    print(f"汇总报告：{report_path if wrote else '写入失败'}")
    print("=" * 72)
    if interrupted:
        return 130
    return 1 if counts["failed"] or counts["not_run"] else 0

if __name__ == "__main__":
    raise SystemExit(main())
