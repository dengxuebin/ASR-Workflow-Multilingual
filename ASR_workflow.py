#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified local multilingual ASR entry point (English / Japanese / Korean)."""
from __future__ import annotations
import argparse, datetime as _dt, glob, json, os, re, subprocess, sys, time
from pathlib import Path

VERSION = "2.5.36"
ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "ASR_config.json"

def _read_config() -> tuple[dict, str, str]:
    """Read ASR_config.json and retain a diagnostic instead of hiding parse errors."""
    if not CONFIG_PATH.is_file():
        return {}, "missing", ""
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {}, "invalid", f"{type(exc).__name__}: {exc}"
    if not isinstance(data, dict):
        return {}, "invalid", "配置文件顶层必须是 JSON object。"
    return data, "ok", ""


def _load_config() -> dict:
    data, _status, _detail = _read_config()
    return data


def required_external_paths(args: argparse.Namespace) -> list[Path]:
    """Return all required external executables, models and workflow scripts."""
    paths: list[Path] = []

    def add(value):
        path = Path(value).expanduser().resolve()
        if path not in paths:
            paths.append(path)

    crisp = Path(args.crispasr_home).expanduser().resolve()
    add(crisp / "crispasr.exe")

    if args.language == "English":
        add(args.parakeet_model)
        add(args.vad_model)
        if args.whisper_rescue == "on":
            add(args.whisper_model)
    elif args.language == "Korean":
        add(args.whisper_model)
    else:
        add(args.haas_model)
        add(args.haas_script if args.haas_script else ROOT / "haas_batch_transcribe_v3_1.py")
        add(args.haas_postprocessor if args.haas_postprocessor else ROOT / "haas_json_to_srt_v2_1.py")

    if args.rumble == "on":
        add(args.rumble_model)
        add(args.rumble_vad_model)
    if args.translation == "on":
        add(args.llama_exe)
        add(args.translation_model)

    add(ROOT / "audio_srt_qa.py")
    if args.ffmpeg:
        add(args.ffmpeg)
    if args.ffprobe:
        add(args.ffprobe)
    return paths

def _bool_on_off(value: str) -> str:
    raw = str(value).strip().lower()
    aliases = {"1":"on", "true":"on", "yes":"on", "enable":"on", "enabled":"on",
               "0":"off", "false":"off", "no":"off", "disable":"off", "disabled":"off"}
    raw = aliases.get(raw, raw)
    if raw not in {"on", "off"}:
        raise argparse.ArgumentTypeError("只能填写 on 或 off")
    return raw

def _language(value: str) -> str:
    raw = value.strip().lower()
    values = {
        "en":"English", "english":"English", "英文":"English", "英语":"English",
        "ja":"Japanese", "japanese":"Japanese", "日文":"Japanese", "日语":"Japanese",
        "ko":"Korean", "korean":"Korean", "韩文":"Korean", "韩语":"Korean",
    }
    if raw not in values:
        raise argparse.ArgumentTypeError("语言必须是 English、Japanese 或 Korean（也可用 en/ja/ko）")
    return values[raw]

def _duration(seconds: float) -> str:
    whole = max(0, int(round(seconds)))
    h, rem = divmod(whole, 3600); m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

def build_parser() -> argparse.ArgumentParser:
    cfg = _load_config(); models = cfg.get("models", {})
    p = argparse.ArgumentParser(
        prog="ASR_workflow.bat",
        description="统一本地多语言字幕工作流；多个来源/目录/通配符自动串行批量处理，单文件仍走原流程。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=("示例：\n"
                '  ASR_workflow.bat "C:\\Videos\\clip.mp4" English --threads 8 --whisper-rescue off\n'
                '  ASR_workflow.bat "C:\\Videos\\clip.mp4" Japanese --threads 8 --rumble on\n'
                '  ASR_workflow.bat "C:\\Videos\\clip.mp4" Korean --threads 8 --normalized-rescue off --channel-rescue on\n'),
    )
    p.add_argument("media", help="输入音频/视频文件路径")
    p.add_argument("language", nargs="?", type=_language, help="English / Japanese / Korean，也可使用 en / ja / ko")
    p.add_argument("--language", dest="language_option", type=_language,
                   help="语言参数的统一写法；与位置参数任选其一")
    p.add_argument("--threads", "--thread", type=int, default=int(cfg.get("threads", 8)), help="CPU 工作线程数；应用于 CrispASR、Haas、Rumble 和 PLaMo 服务")
    p.add_argument("--llama-threads", type=int, default=None, help="单独指定 PLaMo/llama.cpp 线程数；默认与 --threads 相同")
    p.add_argument("--gpu-backend", choices=["auto", "vulkan", "cpu"], default=cfg.get("gpu_backend", "vulkan"))
    p.add_argument("--resume", type=_bool_on_off, default="on", help="是否自动复用成功阶段、逐条翻译检查点和 QA 结果")
    p.add_argument("--rumble", type=_bool_on_off, default="on", help="是否启用 Rumble 第二套 ASR 全片/片段交叉核对")
    p.add_argument("--translation", type=_bool_on_off, default="on", help="是否启用 PLaMo 中文翻译和双语字幕生成")
    p.add_argument("--open-report", type=_bool_on_off, default="off", help="是否在完成后自动打开 HTML 报告；默认不自动打开")
    p.add_argument("--whisper-rescue", type=_bool_on_off, default="off", help="英语专用：是否增加独立全片 Whisper Large-v3 Turbo 补救识别")
    p.add_argument("--vad-off-rescue", type=_bool_on_off, default="off", help="英语专用：是否增加 Parakeet VAD-OFF 全片补救识别")
    p.add_argument("--channel-rescue", type=_bool_on_off, default="off", help="英语/韩语：是否分别识别左右声道作为候选")
    p.add_argument("--phone-enhance-rescue", type=_bool_on_off, default="off", help="英语专用：是否启用电话频段/动态归一化 Parakeet 补救")
    p.add_argument("--normalized-rescue", type=_bool_on_off, default="off", help="韩语专用：是否启用动态响度归一化 Whisper 补救")
    p.add_argument("--focus-rescue", type=_bool_on_off, default="off", help="英语专用：是否重扫重点困难时间窗")
    p.add_argument("--chunk-seconds", type=int, default=30,
                   help="英语 Whisper 外部分块秒数；韩语固定使用原生长音频模式 + -mc 0，此项不影响韩语")
    p.add_argument("--chunk-overlap", type=float, default=3.0,
                   help="英语 Whisper 分块重叠秒数；韩语固定使用原生长音频模式 + -mc 0，此项不影响韩语")
    p.add_argument("--haas-chunk-seconds", type=int, default=600, help="日语 Haas 初始识别分块秒数")
    p.add_argument("--haas-overlap-seconds", type=float, default=3.0, help="日语 Haas 分块重叠秒数")
    p.add_argument("--sample-count", type=int, default=20, help="QA 全片分层抽样数量")
    p.add_argument("--max-clips", type=int, default=100, help="QA/Rumble 片段上限；0 表示不限制")
    p.add_argument("--rumble-seconds", type=float, default=60.0, help="Rumble 全片覆盖分块秒数")
    p.add_argument("--rumble-overlap", type=float, default=3.0, help="Rumble 分块重叠秒数")
    p.add_argument("--audio-stream-index", type=int, default=0, help="选择第几条音频流，从 0 开始")
    trans_cfg = cfg.get("translation", {})
    p.add_argument("--translation-context-cues", type=int, default=int(trans_cfg.get("context_cues", 2)), help="每条翻译附带的前后文字幕数")
    p.add_argument("--translation-timeout", type=float, default=float(trans_cfg.get("request_timeout_seconds", 180)), help="单条翻译请求超时/补漏阶段等待秒数")
    p.add_argument("--llama-context-size", type=int, default=int(trans_cfg.get("llama_context_size", 8192)), help="PLaMo 服务上下文长度")
    p.add_argument("--llama-gpu-layers", type=int, default=int(trans_cfg.get("llama_gpu_layers", 99)), help="PLaMo 放到 GPU/Vulkan 的层数；显存不足可设 0")
    p.add_argument("--translation-retries", type=int, default=int(trans_cfg.get("per_cue_retries", 3)), help="每条字幕单轮翻译失败后的最大尝试次数")
    p.add_argument("--translation-auto-repair", type=_bool_on_off, default=("on" if trans_cfg.get("auto_repair", True) else "off"), help="翻译不完整/疑似原文回显时，自动分析失败原因并重试未通过条目")
    p.add_argument("--translation-auto-repair-rounds", type=int, default=int(trans_cfg.get("auto_repair_rounds", 3)), help="逐条翻译引擎外层自动补译轮数；不含首次翻译，建议 2-4")
    p.add_argument("--keep-intermediate-audio", action="store_true", help="保留抽取/归一化后的中间 WAV（会占用较多磁盘空间）")
    p.add_argument("--crispasr-home", default=cfg.get("crispasr_home", r"C:\ASR\crispasr-vulkan"))
    p.add_argument("--llama-exe", default=cfg.get("llama_exe", r"C:\ASR\llama-vulkan-x64\llama.exe"))
    p.add_argument("--learning-dir", default=cfg.get("learning_dir", ""), help=r"英语长期学习/修正记忆库目录；默认放在 CrispASR\output 外部持久目录")
    crisp_default = str(cfg.get("crispasr_home", r"C:\ASR\crispasr-vulkan"))
    model_root = Path(crisp_default) / "models"
    p.add_argument("--parakeet-model", default=models.get("parakeet") or str(model_root / "parakeet-tdt-0.6b-v3-q8_0.gguf"))
    p.add_argument("--vad-model", default=models.get("vad") or str(model_root / "ggml-silero-v6.2.0.bin"))
    p.add_argument("--whisper-model", default=models.get("whisper") or str(model_root / "ggml-large-v3-turbo-q5_0.bin"))
    p.add_argument("--rumble-model", default=models.get("rumble") or str(model_root / "rumble-2-flash-q4_k.gguf"))
    p.add_argument("--rumble-vad-model", default=models.get("vad") or str(model_root / "ggml-silero-v6.2.0.bin"), help="Rumble VAD 模型；默认与 Silero VAD 共用")
    p.add_argument("--translation-model", default=models.get("translation") or str(model_root / "plamo-3-translate-0.8b-Q4_K_M.gguf"))
    p.add_argument("--haas-model", default=models.get("haas_ja") or str(model_root / "haas-ja-v1.0-q8_0.gguf"))
    p.add_argument("--haas-script", default="", help="日语 Haas 批处理脚本；默认使用本包内置版本")
    p.add_argument("--haas-postprocessor", default="", help="日语 Haas JSON→SRT 后处理脚本；默认使用本包内置版本")
    p.add_argument("--ffmpeg", default=cfg.get("ffmpeg", ""), help="可选：ffmpeg 完整路径；默认从配置或 PATH 查找")
    p.add_argument("--ffprobe", default=cfg.get("ffprobe", ""), help="可选：ffprobe 完整路径；默认从配置或 PATH 查找")
    p.add_argument("--dry-run", action="store_true", help="只校验输入和外部依赖并显示将执行的命令，不真正运行")
    p.add_argument("--version", action="version", version=f"ASR_workflow {VERSION}")
    return p

def _make_command(args: argparse.Namespace, media: Path) -> tuple[list[str], dict[str, str], list[str]]:
    lang = args.language
    crisp = Path(args.crispasr_home).expanduser().resolve()
    llama = Path(args.llama_exe).expanduser().resolve()
    model = lambda value: str(Path(value).expanduser().resolve()) if value else ""
    py = sys.executable
    env = os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED":"1", "PYTHONIOENCODING":"utf-8",
        "ASR_THREADS":str(max(1,args.threads)),
        "ASR_RUMBLE_THREADS":str(max(1,args.threads)),
        "ASR_GPU_BACKEND":args.gpu_backend,
        "ASR_LLAMA_THREADS":str(max(1,args.llama_threads if args.llama_threads is not None else args.threads)),
        "ASR_RUMBLE_ENABLED":"1" if args.rumble == "on" else "0",
        "ASR_OPEN_REPORT":"1" if args.open_report == "on" else "0",
        "ASR_TRANSLATION_AUTO_REPAIR":"1" if args.translation_auto_repair == "on" else "0",
        "ASR_TRANSLATION_AUTO_REPAIR_ROUNDS":str(max(0, args.translation_auto_repair_rounds)),
    })
    learning_dir = (Path(args.learning_dir).expanduser().resolve() if args.learning_dir
                    else crisp / "output" / "_ASR_workflow_learning")
    learning_dir.mkdir(parents=True, exist_ok=True)
    env["ASR_LEARNING_DIR"] = str(learning_dir)
    warnings=[]
    common=["--media",str(media),"--crispasr-home",str(crisp),"--llama-exe",str(llama),"--gpu-backend",args.gpu_backend,
            "--audio-stream-index",str(args.audio_stream_index),"--sample-count",str(args.sample_count),"--max-clips",str(args.max_clips),
            "--rumble-full-coverage-seconds",str(args.rumble_seconds),"--rumble-full-coverage-overlap",str(args.rumble_overlap)]
    if args.ffmpeg: common += ["--ffmpeg",str(Path(args.ffmpeg).expanduser().resolve())]
    if args.ffprobe: common += ["--ffprobe",str(Path(args.ffprobe).expanduser().resolve())]
    if args.keep_intermediate_audio: common += ["--keep-intermediate-audio"]
    if args.resume == "off": common += ["--no-resume"]
    if args.translation == "off": common += ["--no-translation"]

    if lang == "English":
        cmd=[py,"-u",str(ROOT/"pipeline_english.py")]+common
        cmd += ["--parakeet-model",model(args.parakeet_model),"--vad-model",model(args.vad_model),
                "--whisper-model",model(args.whisper_model),"--rumble-model",model(args.rumble_model),
                "--rumble-vad-model",model(args.rumble_vad_model),
                "--translation-model",model(args.translation_model),"--whisper-chunk-seconds",str(args.chunk_seconds),
                "--whisper-chunk-overlap",str(args.chunk_overlap),"--translation-context-cues",str(args.translation_context_cues),
                "--llama-context-size",str(args.llama_context_size),"--llama-gpu-layers",str(args.llama_gpu_layers)]
        if args.whisper_rescue=="on": cmd.append("--whisper-rescue")
        if args.vad_off_rescue=="on": cmd.append("--vad-off-rescue")
        if args.channel_rescue=="on": cmd.append("--channel-rescue")
        if args.phone_enhance_rescue=="on": cmd.append("--phone-enhance-rescue")
        if args.focus_rescue=="on": cmd.append("--focus-rescue")
        if args.normalized_rescue=="on": warnings.append("英语不使用 --normalized-rescue；如需电话音频增强请用 --phone-enhance-rescue on。")
    elif lang == "Korean":
        cmd=[py,"-u",str(ROOT/"pipeline_korean.py"),"--media",str(media),"--crispasr-home",str(crisp),"--llama-exe",str(llama),
             "--whisper-model",model(args.whisper_model),"--rumble-model",model(args.rumble_model),
             "--rumble-vad-model",model(args.rumble_vad_model),
             "--translation-model",model(args.translation_model),"--gpu-backend",args.gpu_backend,
             "--audio-stream-index",str(args.audio_stream_index),"--chunk-seconds",str(args.chunk_seconds),"--chunk-overlap",str(args.chunk_overlap),
             "--sample-count",str(args.sample_count),"--max-clips",str(args.max_clips),
             "--rumble-full-coverage-seconds",str(args.rumble_seconds),"--rumble-full-coverage-overlap",str(args.rumble_overlap),
             "--llama-context-size",str(args.llama_context_size),"--llama-gpu-layers",str(args.llama_gpu_layers),
             "--translation-max-retries",str(args.translation_retries),
             "--translation-request-timeout",str(args.translation_timeout),
             "--translation-context-cues",str(args.translation_context_cues)]
        if args.keep_intermediate_audio: cmd.append("--keep-intermediate-audio")
        if args.ffmpeg: cmd += ["--ffmpeg",str(Path(args.ffmpeg).expanduser().resolve())]
        if args.ffprobe: cmd += ["--ffprobe",str(Path(args.ffprobe).expanduser().resolve())]
        if args.rumble=="off": cmd.append("--no-rumble")
        if args.translation=="off": cmd.append("--no-translation")
        if args.resume=="off": cmd.append("--no-resume")
        if args.normalized_rescue=="on": cmd.append("--normalized-rescue")
        if args.channel_rescue=="on": cmd.append("--channel-rescue")
        if args.whisper_rescue=="on": warnings.append("韩语主识别器本身就是 Whisper Large-v3 Turbo，因此不再额外运行 Whisper rescue。")
        if args.vad_off_rescue=="on" or args.phone_enhance_rescue=="on" or args.focus_rescue=="on":
            warnings.append("VAD-OFF/电话频段/重点窗补救仅在英语 Parakeet 工作流中实现；本次韩语流程忽略这些英语专用开关。")
    else:
        cmd=[py,"-u",str(ROOT/"pipeline_japanese.py"),"--media",str(media),"--crispasr-home",str(crisp),"--llama-exe",str(llama),
             "--model",model(args.translation_model),"--threads",str(args.threads),"--gpu-backend",args.gpu_backend,
             "--rumble-vad-model",model(args.rumble_vad_model),
             "--sample-count",str(args.sample_count),"--max-clips",str(args.max_clips),"--rumble-seconds",str(args.rumble_seconds),
             "--rumble-overlap",str(args.rumble_overlap),"--audio-stream-index",str(args.audio_stream_index),
             "--haas-chunk-seconds",str(args.haas_chunk_seconds),"--haas-overlap-seconds",str(args.haas_overlap_seconds),
             "--translation-retries",str(args.translation_retries),"--translation-context-cues",str(args.translation_context_cues),
             "--translation-timeout",str(args.translation_timeout),"--llama-context-size",str(args.llama_context_size),
             "--llama-gpu-layers",str(args.llama_gpu_layers)]
        if args.keep_intermediate_audio: warnings.append("日语 Haas 工作流使用分段检查点；当前不保留临时 WAV，此参数仅适用于英语/韩语。")
        if args.ffmpeg: cmd += ["--ffmpeg",str(Path(args.ffmpeg).expanduser().resolve())]
        if args.ffprobe: cmd += ["--ffprobe",str(Path(args.ffprobe).expanduser().resolve())]
        if args.haas_script: cmd += ["--haas-script",str(Path(args.haas_script).expanduser().resolve())]
        if args.haas_model: cmd += ["--haas-model",model(args.haas_model)]
        if args.haas_postprocessor: cmd += ["--haas-postprocessor",str(Path(args.haas_postprocessor).expanduser().resolve())]
        cmd += ["--haas-output-dir",str(crisp / "output" / f"{media.stem}-batch-full")]
        if args.rumble=="off": cmd.append("--no-rumble")
        if args.translation=="off": cmd.append("--no-translation")
        if args.open_report=="on": cmd.append("--open-report")
        if args.resume=="off": cmd.append("--no-resume")
        if args.whisper_rescue=="on" or args.channel_rescue=="on" or args.normalized_rescue=="on" or args.vad_off_rescue=="on" or args.phone_enhance_rescue=="on" or args.focus_rescue=="on":
            warnings.append("日语主识别器使用 Haas-ja；当前统一版未对日语增加独立 Whisper/声道/电话频段补救。Rumble 仍可进行第二套片段交叉核对。")
    return cmd, env, warnings

def _find_run_dir(lines: list[str], language: str) -> Path | None:
    patterns = [r"(?im)^Output folder:\s*(.+?)\s*$", r"(?im)^\s*输出：\s*(.+?)\s*$", r"(?im)^\s*本次 QA 运行目录：\s*(.+?)\s*$"]
    for line in reversed(lines):
        for pattern in patterns:
            m=re.match(pattern,line)
            if m:
                candidate=Path(m.group(1).strip().strip('"'))
                if candidate.is_dir(): return candidate.resolve()
    # Some resumed language pipelines print the QA path in a combined message.
    for line in reversed(lines):
        m=re.search(r"(?:QA run folder|Reusing completed Japanese QA run):\s*(.+?)\s*$",line,re.I)
        if m:
            candidate=Path(m.group(1).strip().strip('"'))
            if candidate.is_dir(): return candidate.resolve()
    return None

def _model_tool_mode(argv: list[str]) -> int | None:
    """Optional auto-discovery/benchmark utility, separate from the main workflow."""
    if not argv or argv[0] not in {"--list-models", "--compare-models"}:
        return None
    tool = ROOT / "multi_asr_compare.py"
    if not tool.is_file():
        print(f"ERROR: 模型比较器不存在：{tool}", file=sys.stderr)
        return 2
    if argv[0] == "--list-models":
        cmd = [sys.executable, str(tool), "--list-models"] + argv[1:]
    else:
        import argparse as _argparse
        q = _argparse.ArgumentParser(prog="ASR_workflow.bat --compare-models")
        q.add_argument("media")
        q.add_argument("language", type=_language)
        q.add_argument("--thread", "--threads", type=int, default=8)
        q.add_argument("--gpu-backend", choices=["auto", "vulkan", "cpu"], default="vulkan")
        q.add_argument("--limit-seconds", type=float, default=600.0)
        q.add_argument("--start-seconds", type=float, default=0.0)
        q.add_argument("--model-ids", default="")
        q.add_argument("--reference-srt", default="")
        q.add_argument("--audio-stream-index", type=int, default=0)
        opt = q.parse_args(argv[1:])
        lang_code = {"English":"en", "Japanese":"ja", "Korean":"ko"}[opt.language]
        cmd = [sys.executable, str(tool), str(Path(opt.media).expanduser().resolve()),
               "--language", lang_code, "--threads", str(opt.thread),
               "--gpu-backend", opt.gpu_backend, "--limit-seconds", str(opt.limit_seconds),
               "--start-seconds", str(opt.start_seconds), "--audio-stream-index", str(opt.audio_stream_index)]
        if opt.model_ids: cmd += ["--model-ids", opt.model_ids]
        if opt.reference_srt: cmd += ["--reference-srt", str(Path(opt.reference_srt).expanduser().resolve())]
    return subprocess.run(cmd, cwd=str(ROOT), check=False).returncode


_BATCH_VALUE_OPTIONS = {"--thread", "--threads", "--language", "--extensions", "--report-dir"}
_BATCH_FLAG_OPTIONS = {"--recursive", "--stop-on-error", "--dry-run"}


def _route_multi_source_batch(argv: list[str]) -> list[str] | None:
    """Route multiple sources, folders or wildcard patterns through ASR_batch."""
    parser = build_parser()
    option_actions = parser._option_string_actions
    sources: list[str] = []
    batch_options: list[str] = []
    workflow_options: list[str] = []
    explicit_language = False
    i = 0

    while i < len(argv):
        token = str(argv[i])
        if token == "--":
            workflow_options.extend(argv[i + 1:])
            break

        if token.startswith("-"):
            option, has_inline_value, _inline_value = token.partition("=")
            if option in _BATCH_VALUE_OPTIONS:
                batch_options.append(token)
                if option == "--language":
                    explicit_language = True
                if not has_inline_value:
                    if i + 1 < len(argv):
                        batch_options.append(str(argv[i + 1]))
                        i += 2
                    else:
                        workflow_options.append(token)
                        i += 1
                else:
                    i += 1
                continue

            if option in _BATCH_FLAG_OPTIONS:
                batch_options.append(token)
                i += 1
                continue

            workflow_options.append(token)
            action = option_actions.get(option)
            if not has_inline_value and action is not None and action.nargs is None:
                if i + 1 < len(argv):
                    workflow_options.append(str(argv[i + 1]))
                    i += 2
                else:
                    i += 1
            elif not has_inline_value and action is not None and isinstance(action.nargs, int):
                count = max(0, action.nargs)
                workflow_options.extend(str(x) for x in argv[i + 1:i + 1 + count])
                i += 1 + count
            else:
                i += 1
            continue

        sources.append(token)
        i += 1

    positional_language = False
    if not explicit_language and len(sources) >= 2:
        try:
            _language(sources[-1])
            positional_language = True
        except argparse.ArgumentTypeError:
            pass

    media_sources = sources[:-1] if positional_language else list(sources)
    looks_like_folder_or_pattern = any(
        (lambda path: path.is_dir() or (not path.is_file() and glob.has_magic(value)))(
            Path(value).expanduser()
        )
        for value in media_sources
    )
    is_batch = (
        (explicit_language and (len(media_sources) >= 2 or looks_like_folder_or_pattern))
        or (positional_language and (len(media_sources) >= 2 or looks_like_folder_or_pattern))
    )
    if not is_batch:
        return None

    batch_argv = [*batch_options, *media_sources]
    if positional_language:
        batch_argv.append(sources[-1])
    if workflow_options:
        batch_argv.extend(["--", *workflow_options])
    return batch_argv


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    utility_result = _model_tool_mode(raw_argv)
    if utility_result is not None:
        return utility_result
    batch_argv = _route_multi_source_batch(raw_argv)
    if batch_argv is not None:
        import ASR_batch
        return ASR_batch.main(batch_argv)
    parser=build_parser(); args=parser.parse_args(raw_argv)
    if args.language_option is not None:
        if args.language is not None and args.language != args.language_option:
            parser.error("位置语言参数与 --language 不一致")
        args.language = args.language_option
    if args.language is None:
        parser.error("必须指定语言：English / Japanese / Korean，或使用 --language")
    if args.threads < 1 or (args.llama_threads is not None and args.llama_threads < 1):
        parser.error("线程数必须至少为 1")
    if args.sample_count < 0 or args.max_clips < 0 or args.rumble_seconds <= 0:
        parser.error("sample-count/max-clips 不能小于 0，rumble-seconds 必须大于 0")
    if args.rumble_overlap < 0 or args.rumble_overlap >= args.rumble_seconds:
        parser.error("rumble-overlap 必须大于等于 0 且小于 rumble-seconds")
    if args.haas_chunk_seconds < 30 or args.haas_overlap_seconds < 0 or args.haas_overlap_seconds >= args.haas_chunk_seconds:
        parser.error("Haas 分块秒数至少 30，overlap 必须大于等于 0 且小于分块长度")
    if args.translation_retries < 1 or args.translation_timeout < 10 or args.translation_context_cues < 0:
        parser.error("translation-retries 至少 1、timeout 至少 10 秒、context-cues 不能小于 0")
    if args.translation_auto_repair_rounds < 0 or args.translation_auto_repair_rounds > 8:
        parser.error("translation-auto-repair-rounds 必须在 0 到 8 之间")
    media=Path(args.media).expanduser().resolve()
    if not media.is_file():
        parser.error(f"输入媒体不存在：{media}")
    cmd, env, warnings=_make_command(args,media)
    crisp=Path(args.crispasr_home).expanduser().resolve()
    learning_dir=(Path(args.learning_dir).expanduser().resolve() if args.learning_dir
                  else crisp/"output"/"_ASR_workflow_learning")
    config_data, config_status, config_detail = _read_config()
    if config_status == "invalid":
        print(f"ERROR: ASR_config.json 无法读取：{CONFIG_PATH}", file=sys.stderr)
        print(f"原因：{config_detail}", file=sys.stderr)
        return 2
    required = required_external_paths(args)
    missing=[p for p in required if not p.is_file()]
    if args.dry_run:
        print("ASR_workflow dry-run：不会启动任何模型。")
        learning_display = Path(args.learning_dir).expanduser() if args.learning_dir else Path(args.crispasr_home).expanduser() / "output" / "_ASR_workflow_learning"
        print("语言：",args.language,"\n媒体：",media,"\n线程：",args.threads,"\nGPU：",args.gpu_backend)
        print("长期学习记忆库：",learning_display)
        print("命令：",subprocess.list2cmdline(cmd) if os.name=="nt" else " ".join(cmd))
        if warnings:
            for w in warnings: print("提示：",w)
        if missing:
            print("以下外部文件当前不存在（模型/安装由用户自行保留，不在本包中）：")
            for m in missing: print("  -",m)
        return 0
    if missing:
        if config_status == "missing":
            print(f"提示：未找到配置文件 {CONFIG_PATH}，当前采用内置默认路径。", file=sys.stderr)
        print("ERROR: 找不到必要的外部程序或模型：",file=sys.stderr)
        for m in missing: print("  -",m,file=sys.stderr)
        print("请修正 ASR_config.json，或用命令行参数覆盖路径。",file=sys.stderr)
        return 2
    log_dir=ROOT/"logs"; log_dir.mkdir(parents=True,exist_ok=True)
    stamp=_dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe=re.sub(r"[^A-Za-z0-9_-]+","_",media.stem)[:50] or "media"
    log_path=log_dir/f"{stamp}_{args.language.lower()}_{safe}.log"
    print("="*72)
    print(f"ASR_workflow {VERSION} | {args.language} | threads={args.threads} | GPU={args.gpu_backend}")
    print(f"Media: {media}")
    print(f"长期英语学习记忆库：{learning_dir}")
    print(f"Resume: {args.resume}; Rumble: {args.rumble}; Translation: {args.translation}")
    print(f"翻译自动诊断/补译：{args.translation_auto_repair}；额外轮数：{args.translation_auto_repair_rounds}")
    print("补救参数：Whisper={}, VAD-OFF={}, Channel={}, Phone={}, Normalized={}, Focus={}".format(
        args.whisper_rescue,args.vad_off_rescue,args.channel_rescue,args.phone_enhance_rescue,args.normalized_rescue,args.focus_rescue))
    for w in warnings: print("提示："+w)
    print("日志：",log_path)
    print("="*72,flush=True)
    started_at=_dt.datetime.now().astimezone().isoformat(timespec="seconds")
    t0=time.perf_counter(); captured=[]; rc=2; proc=None
    try:
        with log_path.open("w",encoding="utf-8",newline="\n") as log:
            log.write(subprocess.list2cmdline(cmd)+"\n\n")
            proc=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,encoding="utf-8",errors="replace",bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line); sys.stdout.flush(); log.write(line); log.flush()
                captured.append(line.rstrip("\r\n"))
            rc=proc.wait()
            log.write(f"\n[exit code: {rc}]\n")
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C，正在停止当前子进程。已落盘的 manifest/检查点会保留；请使用相同命令续跑。",file=sys.stderr)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
        rc=130
    elapsed=time.perf_counter()-t0
    run_dir=_find_run_dir(captured,args.language)
    timing={"version":VERSION,"language":args.language,"media":str(media),"started_at":started_at,
            "completed_at":_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "exit_code":rc,"invocation_elapsed_seconds":round(elapsed,3),"invocation_elapsed_hms":_duration(elapsed),
            "threads":args.threads,"llama_threads":args.llama_threads or args.threads,"gpu_backend":args.gpu_backend,
            "resume":args.resume,"rumble":args.rumble,"translation":args.translation,
            "translation_auto_repair":args.translation_auto_repair,
            "translation_auto_repair_rounds":args.translation_auto_repair_rounds,"command":cmd,
            "log":str(log_path),"run_directory":str(run_dir) if run_dir else ""}
    timing_path=(run_dir/"ASR_workflow_invocation_runtime.json") if run_dir else (log_dir/f"{stamp}_{args.language.lower()}_{safe}.runtime.json")
    try: timing_path.write_text(json.dumps(timing,ensure_ascii=False,indent=2)+"\n",encoding="utf-8-sig")
    except OSError: pass
    print("\n"+"="*72)
    print("统一入口运行统计")
    print(f"本次 ASR_workflow 调用耗时：{_duration(elapsed)}（{elapsed:.1f} 秒）")
    print(f"结束代码：{rc}")
    print(f"终端日志：{log_path}")
    if run_dir: print(f"本次识别/QA 运行目录：{run_dir}")
    print(f"入口运行计时 JSON：{timing_path}")
    print("更细的识别、Rumble、PLaMo 和翻译分阶段耗时由各语言 manifest/runtime_summary 记录；恢复时不会虚构旧阶段耗时。")
    print("="*72,flush=True)
    return rc

if __name__ == "__main__":
    raise SystemExit(main())
