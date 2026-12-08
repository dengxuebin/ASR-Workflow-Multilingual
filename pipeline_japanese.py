#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the Japanese Haas -> QA/Rumble -> PLaMo -> translation-repair pipeline.

This wrapper uses timing hooks in audio_srt_qa.py, captures the QA run directory, then calls
the shared EN/JA/KO translation engine directly for Japanese failed/suspected subtitle
repair. The original recognition and QA stages remain unchanged.
If the initial PLaMo stage produced no bilingual SRT, it builds a placeholder bilingual
input from final.srt/final_auto.srt so the repair pass can retry all source cues.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import json
from pathlib import Path
from process_stream import CarriageReturnNormalizer, iter_process_output_chunks

from asr_multilingual_bilingual import run_repaired_japanese_translation

DEFAULT_MEDIA = Path(__file__).resolve().parent / "input" / "source.mp4"
DEFAULT_LLAMA = Path(r"C:\ASR\llama-vulkan-x64\llama.exe")
DEFAULT_MODEL = Path(r"C:\ASR\crispasr-vulkan\models\plamo-3-translate-0.8b-Q4_K_M.gguf")
RUN_DIR_RE = re.compile(r"^\s*输出：\s*(.+?)\s*$")
PLACEHOLDER = "【中文译文待生成】"


def _completed_hass_srt(media: Path, crispasr_home: Path, output_dir: Path | None = None) -> Path | None:
    """Resolve an already completed Haas chunk-run SRT for resume."""
    out_dir = output_dir or (crispasr_home / "output" / f"{media.stem}-batch-full")
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if data.get("status") != "completed" or not data.get("whole_video_complete"):
            return None
        value = data.get("final_srt") or str(out_dir / f"{media.stem}_full.srt")
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = (out_dir / candidate).resolve()
        return candidate if candidate.is_file() else None
    except Exception:
        return None


def _completed_qa_run(srt: Path) -> Path | None:
    """Find a complete prior QA result; incomplete folders are never resumed as complete."""
    root = srt.parent / f"{srt.stem}_qa_runs"
    if not root.is_dir():
        return None
    candidates = sorted((p for p in root.glob("run_*") if p.is_dir()),
                        key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for folder in candidates:
        if not all((folder / name).is_file() for name in ("START_HERE.txt", "report.html", "validation_summary.txt")):
            continue
        # Resolve a real candidate SRT; report completeness alone is not sufficient.
        source = _newest_matching(folder, ("final.srt", "*_final.srt", "*_candidate.srt", "*.srt"),
                                  exclude=("bilingual", "translation", "_zh", "_auto"))
        if source is not None and source.stat().st_size > 0:
            return folder
    return None


def _latest_incomplete_qa_run(srt: Path) -> Path | None:
    """Find a prior QA run with resumable manifest but without completed outputs."""
    root = srt.parent / f"{srt.stem}_qa_runs"
    if not root.is_dir():
        return None
    candidates = sorted((p for p in root.glob("run_*") if p.is_dir()),
                        key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for folder in candidates:
        marker = folder / "qa_resume_manifest.json"
        if not marker.is_file():
            continue
        try:
            data = json.loads(marker.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if str(data.get("status", "")).casefold() != "completed":
            return folder
    return None


def read_text_auto(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp932", "shift_jis", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def build_placeholder_bilingual(source_srt: Path, bilingual_srt: Path) -> None:
    """Create a Chinese-first placeholder SRT while preserving Japanese source cues."""
    if bilingual_srt.exists():
        raise FileExistsError(f"为避免覆盖现有字幕，拒绝创建：{bilingual_srt}")
    raw = read_text_auto(source_srt)
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff").strip()
    blocks = [block.strip() for block in re.split(r"\n\s*\n", normalized) if block.strip()]
    output_blocks: list[str] = []
    for block_no, block in enumerate(blocks, 1):
        lines = block.split("\n")
        time_idx = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_idx is None:
            raise ValueError(f"源 SRT 第 {block_no} 个区块没有时间轴行，无法安全构造双语字幕。")
        prefix = lines[:time_idx + 1]
        body = lines[time_idx + 1:]
        output_blocks.append("\n".join(prefix + [PLACEHOLDER] + body))
    if not output_blocks:
        raise ValueError(f"源 SRT 没有可用字幕：{source_srt}")
    bilingual_srt.parent.mkdir(parents=True, exist_ok=True)
    bilingual_srt.write_text("\n\n".join(output_blocks) + "\n", encoding="utf-8-sig", newline="\n")


def run_streamed(
    command: list[str], cwd: Path, env: dict[str, str], capture_run_dir: bool = False
) -> tuple[int, Path | None, dict[str, float], float]:
    print("\n执行：" + subprocess.list2cmdline(command), flush=True)
    started = time.perf_counter()
    proc = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=False,
        bufsize=0,
    )
    run_dir: Path | None = None
    runtime_markers: dict[str, float] = {}
    assert proc.stdout is not None
    normalizer = CarriageReturnNormalizer()
    pending_line = ""

    def process_line(clean_line: str) -> None:
        nonlocal run_dir
        marker = clean_line.strip()
        if marker.startswith("__ASR_RUNTIME__") and "=" in marker:
            key, raw_value = marker[len("__ASR_RUNTIME__"):].split("=", 1)
            try:
                runtime_markers[key.strip()] = max(0.0, float(raw_value.strip()))
            except ValueError:
                pass
            return
        if capture_run_dir:
            match = RUN_DIR_RE.match(clean_line)
            if match:
                run_dir = Path(match.group(1).strip().strip('"')).expanduser()

    for chunk in iter_process_output_chunks(proc.stdout, heartbeat_seconds=15.0):
        if chunk is None:
            heartbeat = (f"\n[日语工作流子进程] 仍在运行；已耗时 {time.perf_counter() - started:.1f}s；"
                         "等待下一条阶段输出。\n")
            sys.stdout.write(heartbeat)
            sys.stdout.flush()
            continue
        visible = normalizer.feed(chunk)
        if visible:
            sys.stdout.write(visible)
            sys.stdout.flush()
            pending_line += visible
            while "\n" in pending_line:
                clean_line, pending_line = pending_line.split("\n", 1)
                process_line(clean_line)
    proc.stdout.close()
    tail = normalizer.finish()
    if tail:
        sys.stdout.write(tail)
        sys.stdout.flush()
        pending_line += tail
    if pending_line:
        process_line(pending_line)
    return_code = proc.wait()
    elapsed = time.perf_counter() - started
    return return_code, run_dir, runtime_markers, elapsed


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "未记录"
    value = max(0.0, float(seconds))
    whole = int(value)
    hours, remain = divmod(whole, 3600)
    minutes, secs = divmod(remain, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}（{value:.1f} 秒）"
    if minutes:
        return f"{minutes:02d}:{secs:02d}（{value:.1f} 秒）"
    return f"{value:.1f} 秒"


def read_rumble_timing(run_dir: Path) -> tuple[float | None, float | None]:
    status_file = run_dir / "rumble_status.txt"
    if not status_file.is_file():
        return None, None
    try:
        content = status_file.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return None, None
    start_match = re.search(r"模型启动时间\s*[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*秒", content)
    inference_match = re.search(r"推理累计时间\s*[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*秒", content)
    startup = float(start_match.group(1)) if start_match else None
    inference = float(inference_match.group(1)) if inference_match else None
    return startup, inference



def read_persisted_runtime_timing(run_dir: Path) -> dict[str, float]:
    path = run_dir / "runtime_timing.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    result: dict[str, float] = {}
    rumble = payload.get("rumble", {}) if isinstance(payload, dict) else {}
    plamo = payload.get("plamo", {}) if isinstance(payload, dict) else {}
    qa = payload.get("qa", {}) if isinstance(payload, dict) else {}
    for key, value in (
        ("RUMBLE_STARTUP_SECONDS", rumble.get("model_start_seconds_total")),
        ("RUMBLE_INFERENCE_SECONDS", rumble.get("request_inference_seconds_total")),
        ("PLAMO_PHASE_SECONDS", plamo.get("stage_wall_seconds_total")),
        ("QA_STAGE_SECONDS", qa.get("stage_wall_seconds_total")),
    ):
        try:
            if value is not None:
                result[key] = max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    return result


def read_hass_elapsed_seconds(haas_output_dir: Path) -> float | None:
    path = haas_output_dir / "manifest.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        value = payload.get("elapsed_seconds_total", payload.get("elapsed_seconds_this_run"))
        return max(0.0, float(value)) if value is not None else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None

def print_runtime_summary(
    total_seconds: float,
    qa_seconds: float,
    qa_markers: dict[str, float],
    rumble_startup: float | None,
    rumble_inference: float | None,
    repair_seconds: float | None,
    repair_skipped: bool = False,
    summary_path: Path | None = None,
) -> None:
    haas = qa_markers.get("HAAS_STAGE_SECONDS")
    plamo_initial = qa_markers.get("PLAMO_PHASE_SECONDS")
    rumble_total = (rumble_startup + rumble_inference) if rumble_startup is not None and rumble_inference is not None else None
    lines = [
        "模型使用时间与整条工作流总耗时",
        "-" * 72,
        f"Haas-ja 批处理阶段（切片、识别、合并）：{format_duration(haas)}",
        f"Rumble-2-Flash 模型加载：{format_duration(rumble_startup)}",
        f"Rumble-2-Flash 累计片段请求推理：{format_duration(rumble_inference)}",
        f"Rumble-2-Flash 计时小计（加载 + 请求）：{format_duration(rumble_total)}",
        f"QA 内部翻译阶段：已关闭（避免识别定稿前重复翻译）；计时值：{format_duration(plamo_initial)}",
        "PLaMo 定稿后唯一翻译阶段：本轮跳过" if repair_skipped else f"PLaMo 定稿后唯一翻译阶段（加载 + 一次性翻译 + 输出）：{format_duration(repair_seconds)}",
        f"QA 全阶段实际耗时（Haas/Rumble/源字幕检查，不含正式翻译）：{format_duration(qa_seconds)}",
        "-" * 72,
        f"整条工作流总耗时（启动至修复字幕生成）：{format_duration(total_seconds)}",
        "计时口径：Haas 为完整批处理阶段时间；Rumble 请求时间是 API 单段请求累计，不是纯 GPU kernel 时间；PLaMo 仅在源字幕定稿后运行一次，QA 内部翻译已关闭。",
    ]
    print("\n" + "=" * 72)
    print("\n".join(lines))
    if summary_path is not None:
        try:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
            print(f"运行时间报告：{summary_path}")
        except OSError as exc:
            print(f"WARNING: 无法写入运行时间报告：{exc}", file=sys.stderr)
    print("=" * 72, flush=True)


def _newest_matching(run_dir: Path, patterns: tuple[str, ...], exclude: tuple[str, ...] = ()) -> Path | None:
    """Find a QA output using both canonical and media-stem-prefixed naming schemes."""
    found: dict[str, Path] = {}
    for pattern in patterns:
        for path in run_dir.glob(pattern):
            if not path.is_file():
                continue
            lower = path.name.casefold()
            if any(token.casefold() in lower for token in exclude):
                continue
            found[str(path.resolve()).casefold()] = path
    if not found:
        return None
    return max(found.values(), key=lambda path: (path.stat().st_mtime_ns, path.name.casefold()))


def choose_or_create_bilingual(run_dir: Path) -> Path | None:
    # Canonical naming used by newer QA versions.
    for name in ("final_bilingual_original_zh.srt", "bilingual_original_zh.srt"):
        candidate = run_dir / name
        if candidate.is_file():
            return candidate

    # Media-stem-prefixed naming used by this user's QA version:
    # <media>_final_bilingual.srt and <media>_bilingual.srt.
    candidate = _newest_matching(run_dir, ("*_final_bilingual.srt", "*_final_bilingual_zh.srt"))
    if candidate is not None:
        return candidate
    candidate = _newest_matching(
        run_dir, ("*_bilingual.srt", "*_bilingual_zh.srt"), exclude=("_final_bilingual",)
    )
    if candidate is not None:
        return candidate

    # If initial translation created no bilingual file, make a placeholder from
    # the Japanese candidate. Support both canonical and media-stem QA names.
    source_srt = None
    for name in ("final.srt", "final_auto.srt", "candidate.srt"):
        candidate = run_dir / name
        if candidate.is_file():
            source_srt = candidate
            break
    if source_srt is None:
        for pattern in ("*_final.srt", "*_auto.srt", "*_candidate.srt"):
            source_srt = _newest_matching(
                run_dir, (pattern,), exclude=("bilingual", "translation", "_zh")
            )
            if source_srt is not None:
                break
    if source_srt is None:
        # In the older naming scheme, the final Japanese candidate is <media>.srt.
        candidates = [
            path for path in run_dir.glob("*.srt") if path.is_file()
            and not any(token in path.name.casefold() for token in
                        ("bilingual", "translation", "_zh", "_auto", "_candidate"))
        ]
        if len(candidates) == 1:
            source_srt = candidates[0]
    if source_srt is None:
        return None

    fallback = run_dir / "final_bilingual_original_zh.srt"
    build_placeholder_bilingual(source_srt, fallback)
    print("\n初次 PLaMo 没有生成双语 SRT；已从日文候选字幕构造待补译版本：", flush=True)
    print(str(fallback), flush=True)
    return fallback


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="日语 Haas ASR + 自适应 Rumble + 定稿后一次性 PLaMo 翻译。")
    parser.add_argument("--media", default=str(DEFAULT_MEDIA), help="输入视频/音频文件")
    parser.add_argument("--qa-script", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--llama-exe", default=str(DEFAULT_LLAMA), help="llama.cpp llama.exe 路径")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="PLaMo GGUF 模型路径")
    parser.add_argument("--skip-repair", action="store_true", help="只运行原始日文 ASR/QA/PLaMo，不执行末尾补漏")
    parser.add_argument("--crispasr-home", default=r"C:\ASR\crispasr-vulkan")
    parser.add_argument("--haas-script", default=None)
    parser.add_argument("--haas-model", default=None)
    parser.add_argument("--haas-postprocessor", default=None)
    parser.add_argument("--haas-output-dir", default=None, help=r"Haas 分段结果目录；默认放在 CrispASR 的 output\<media>-batch-full")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--gpu-backend", choices=["auto", "vulkan", "cpu"], default="vulkan")
    parser.add_argument("--sample-count", type=int, default=20)
    parser.add_argument("--max-clips", type=int, default=100)
    parser.add_argument("--rumble-seconds", type=float, default=60.0)
    parser.add_argument("--audio-stream-index", type=int, default=0)
    parser.add_argument("--haas-chunk-seconds", type=int, default=600)
    parser.add_argument("--haas-overlap-seconds", type=float, default=3.0)
    parser.add_argument("--rumble-overlap", type=float, default=3.0)
    parser.add_argument("--rumble-sampling-mode", choices=["adaptive", "legacy", "full"], default="adaptive")
    parser.add_argument("--rumble-vad-model", default=r"C:\ASR\crispasr-vulkan\models\ggml-silero-v6.2.0.bin")
    parser.add_argument("--rumble-low-risk-stratum-seconds", type=float, default=300.0)
    parser.add_argument("--rumble-low-risk-window-seconds", type=float, default=25.0)
    parser.add_argument("--translation-target", default="zh-hans")
    parser.add_argument("--translation-retries", type=int, default=3)
    parser.add_argument("--translation-context-cues", type=int, default=2)
    parser.add_argument("--translation-timeout", type=float, default=180.0)
    parser.add_argument("--llama-context-size", type=int, default=8192)
    parser.add_argument("--llama-gpu-layers", type=int, default=99)
    parser.add_argument("--ffmpeg", default=None)
    parser.add_argument("--ffprobe", default=None)
    parser.add_argument("--no-rumble", action="store_true")
    parser.add_argument("--no-translation", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--open-report", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(__file__).resolve().parent
    media = Path(args.media).expanduser().resolve()
    qa_script = Path(args.qa_script).expanduser().resolve() if args.qa_script else root / "audio_srt_qa.py"
    llama = Path(args.llama_exe).expanduser()
    model = Path(args.model).expanduser()
    crispasr_home = Path(args.crispasr_home).expanduser().resolve()
    haas_script = Path(args.haas_script).expanduser().resolve() if args.haas_script else root / "haas_batch_transcribe_v3_1.py"
    haas_model = Path(args.haas_model).expanduser().resolve() if args.haas_model else crispasr_home / "models" / "haas-ja-v1.0-q8_0.gguf"
    haas_postprocessor = Path(args.haas_postprocessor).expanduser().resolve() if args.haas_postprocessor else root / "haas_json_to_srt_v2_1.py"
    haas_output_dir = Path(args.haas_output_dir).expanduser().resolve() if args.haas_output_dir else crispasr_home / "output" / f"{media.stem}-batch-full"

    if not qa_script.is_file():
        print(f"ERROR: 找不到 QA 脚本：{qa_script}", file=sys.stderr)
        return 2
    if not media.is_file():
        print(f"ERROR: 找不到输入媒体：{media}", file=sys.stderr)
        return 2

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["ASR_RUNTIME_MARKERS"] = "1"

    qa_command = [
        sys.executable, "-u", str(qa_script),
        "--media", str(media),
        "--transcribe-haas",
        "--haas-script", str(haas_script),
        "--haas-crispasr-exe", str(crispasr_home / "crispasr.exe"),
        "--haas-model", str(haas_model),
        "--haas-postprocessor", str(haas_postprocessor),
        "--haas-output-dir", str(haas_output_dir),
        "--haas-threads", str(max(1, args.threads)),
        "--haas-language", "ja",
        "--haas-chunk-seconds", str(args.haas_chunk_seconds),
        "--haas-overlap-seconds", str(args.haas_overlap_seconds),
        "--audio-stream-index", str(args.audio_stream_index),
        "--language", "ja",
        "--sample-count", str(args.sample_count),
        "--max-clips", str(args.max_clips),
        "--rumble-gpu-backend", args.gpu_backend,
        "--rumble-threads", str(max(1, args.threads)),
        "--rumble-sampling-mode", args.rumble_sampling_mode,
        "--rumble-vad-model", str(Path(args.rumble_vad_model).expanduser().resolve()),
        "--rumble-low-risk-stratum-seconds", str(args.rumble_low_risk_stratum_seconds),
        "--rumble-low-risk-window-seconds", str(args.rumble_low_risk_window_seconds),
        "--rumble-full-coverage-seconds", str(args.rumble_seconds),
        "--rumble-full-coverage-overlap", str(args.rumble_overlap),
        "--rumble-max-clips", "0",
        "--llama-exe", str(llama),
        "--translation-model", str(model),
        "--translation-target", "zh-hans",
        "--translation-context-cues", str(args.translation_context_cues),
        "--llama-context-size", str(args.llama_context_size),
        "--llama-gpu-layers", str(args.llama_gpu_layers),
    ]
    if args.ffmpeg:
        qa_command.extend(["--ffmpeg", str(Path(args.ffmpeg).expanduser().resolve())])
    if args.ffprobe:
        qa_command.extend(["--ffprobe", str(Path(args.ffprobe).expanduser().resolve())])
    # Recognition is fixed before translation. QA writes only source-language diagnostics.
    qa_command.append("--no-translation")
    if not args.no_rumble:
        qa_command.append("--verify-asr")
    else:
        qa_command.append("--no-verify-asr")
    if not args.open_report:
        qa_command.append("--no-open-report")

    print("=" * 72)
    print("Japanese full workflow | Haas -> adaptive Rumble -> source SRT lock -> one-pass PLaMo")
    print("Pipeline: Haas-ja -> VAD/word-time risk sampling -> final Japanese SRT -> Chinese/bilingual outputs")
    print(f"Media: {media}")
    print(f"QA script: {qa_script}")
    print(f"Unified translation engine: {root / 'asr_multilingual_bilingual.py' if not (args.skip_repair or args.no_translation) else 'disabled'}")
    print("Bilingual order: Chinese first, Japanese second")
    print("=" * 72)

    workflow_started = time.perf_counter()
    qa_rc = 0
    run_dir_value: Path | None = None
    qa_runtime_markers: dict[str, float] = {}
    qa_elapsed = 0.0
    prior_srt = _completed_hass_srt(media, crispasr_home, haas_output_dir) if not args.no_resume else None
    prior_qa = _completed_qa_run(prior_srt) if prior_srt else None
    prior_incomplete_qa = _latest_incomplete_qa_run(prior_srt) if prior_srt and prior_qa is None else None
    if prior_srt is not None:
        # Do not make QA re-enter Haas when a completed batch transcript already exists.
        while "--transcribe-haas" in qa_command:
            qa_command.remove("--transcribe-haas")
        qa_command.extend(["--srt", str(prior_srt)])
        # Reuse the consolidated absolute word-time JSON from the completed Haas batch.
        haas_manifest_path = haas_output_dir / "manifest.json"
        if haas_manifest_path.is_file():
            try:
                haas_manifest = json.loads(haas_manifest_path.read_text(encoding="utf-8-sig"))
                word_json = Path(str(haas_manifest.get("final_word_json", "")))
                if word_json.is_file():
                    qa_command.extend(["--word-json", str(word_json.resolve())])
            except Exception as exc:
                print(f"WARNING: 无法读取 Haas 词级时间戳路径，改用字幕时间戳覆盖检查：{exc}", flush=True)
    if prior_incomplete_qa is not None:
        qa_command.extend(["--resume-run-dir", str(prior_incomplete_qa)])
        print(f"\n[resume] Reusing unfinished Japanese QA run: {prior_incomplete_qa}", flush=True)
    if prior_qa is not None:
        run_dir_value = prior_qa
        print(f"\n[resume] Reusing completed Japanese Haas transcript: {prior_srt}", flush=True)
        print(f"[resume] Reusing completed Japanese QA run: {prior_qa}", flush=True)
    else:
        if args.no_resume:
            # Ask Haas to replace prior chunk outputs when the user explicitly disables resume.
            qa_command.append("--haas-force")
        qa_rc, run_dir_value, qa_runtime_markers, qa_elapsed = run_streamed(
            qa_command, root, env, capture_run_dir=True
        )
        if qa_rc != 0:
            print(f"\nQA/ASR stage failed with exit code {qa_rc}; translation repair was not started.", file=sys.stderr)
            return qa_rc
        if run_dir_value is None:
            print("\nERROR: QA returned success but did not print its run directory (expected line: 输出：...).", file=sys.stderr)
            return 5
    run_dir = run_dir_value.resolve()
    if not run_dir.is_dir():
        print(f"\nERROR: Captured QA run directory does not exist: {run_dir}", file=sys.stderr)
        return 5

    print(f"\n本次 QA 运行目录：{run_dir}", flush=True)
    rumble_startup_seconds, rumble_inference_seconds = read_rumble_timing(run_dir)
    persisted_timing = read_persisted_runtime_timing(run_dir)
    if rumble_startup_seconds is None:
        rumble_startup_seconds = persisted_timing.get("RUMBLE_STARTUP_SECONDS")
    if rumble_inference_seconds is None:
        rumble_inference_seconds = persisted_timing.get("RUMBLE_INFERENCE_SECONDS")
    if not qa_runtime_markers:
        qa_runtime_markers.update(persisted_timing)
    haas_elapsed = read_hass_elapsed_seconds(haas_output_dir)
    if haas_elapsed is not None:
        qa_runtime_markers.setdefault("HAAS_STAGE_SECONDS", haas_elapsed)
    if persisted_timing.get("PLAMO_PHASE_SECONDS") is not None:
        qa_runtime_markers.setdefault("PLAMO_PHASE_SECONDS", persisted_timing["PLAMO_PHASE_SECONDS"])
    if persisted_timing.get("QA_STAGE_SECONDS") is not None and qa_elapsed <= 0:
        qa_elapsed = persisted_timing["QA_STAGE_SECONDS"]
    if args.skip_repair or args.no_translation:
        print("已按参数跳过日文最终翻译；识别定稿 SRT 已保留。")
        total_elapsed = time.perf_counter() - workflow_started
        print_runtime_summary(
            total_elapsed, qa_elapsed, qa_runtime_markers,
            rumble_startup_seconds, rumble_inference_seconds,
            repair_seconds=None, repair_skipped=True,
            summary_path=run_dir / "workflow_runtime_summary.txt",
        )
        return 0

    source_srt = None
    safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", media.stem).rstrip(" .") or "media"
    for candidate in (
        run_dir / f"{safe_stem}.srt",
        run_dir / "final.srt",
        run_dir / "final_auto.srt",
        run_dir / "candidate.srt",
    ):
        if candidate.is_file() and candidate.stat().st_size > 20:
            source_srt = candidate
            break
    if source_srt is None:
        candidates = [p for p in run_dir.glob("*.srt") if p.is_file() and p.stat().st_size > 20
                      and not any(token in p.name.casefold() for token in ("bilingual", "translation", "_zh", "_auto", "candidate"))]
        if candidates:
            source_srt = max(candidates, key=lambda p: p.stat().st_mtime_ns)
    if source_srt is None:
        print("ERROR: QA 未生成可用的最终日文原文 SRT；不启动翻译。", file=sys.stderr)
        return 4

    translation_started = time.perf_counter()
    try:
        translation_result = run_repaired_japanese_translation(
            media_path=media,
            source_srt=source_srt,
            output_root=run_dir / "deliverables",
            llama_exe=llama,
            translation_model=model,
            target_lang=args.translation_target,
            context_cues=max(0, args.translation_context_cues),
            llama_context_size=max(2048, args.llama_context_size),
            llama_gpu_layers=max(0, args.llama_gpu_layers),
            startup_timeout=max(30.0, args.translation_timeout),
            request_timeout=max(10.0, args.translation_timeout),
            max_retries=max(1, args.translation_retries),
            translation_enabled=True,
        )
        repair_rc = 0 if translation_result.get("status") == "completed" else 1
    except Exception as exc:
        print(f"\nERROR: 日文定稿后一次性翻译失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        translation_result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        repair_rc = 2
    repair_elapsed = time.perf_counter() - translation_started
    total_elapsed = time.perf_counter() - workflow_started

    print("\n" + "=" * 72)
    print("Japanese integrated workflow summary")
    print(f"QA run folder: {run_dir}")
    print(f"Final Japanese source SRT: {source_srt}")
    print(f"Chinese SRT: {translation_result.get('chinese_srt', '')}")
    print(f"Chinese-first bilingual SRT: {translation_result.get('bilingual_srt', '')}")
    print(f"Translation report: {translation_result.get('translation_report', '')}")
    print("=" * 72)
    print_runtime_summary(
        total_elapsed, qa_elapsed, qa_runtime_markers,
        rumble_startup_seconds, rumble_inference_seconds, repair_elapsed,
        summary_path=run_dir / "workflow_runtime_summary.txt",
    )

    if repair_rc == 0:
        print("整合工作流完成：日文识别定稿后仅运行一次正式翻译。")
        return 0
    if repair_rc == 1:
        print("INCOMPLETE: 日文中文翻译尚未全部完成；已保留成功检查点和失败原因。请使用同一命令续跑。", file=sys.stderr)
        return 5
    print("ERROR: ASR/QA 已完成，但日文最终翻译阶段异常退出；原文 SRT 和翻译检查点均已保留。", file=sys.stderr)
    return 4



if __name__ == "__main__":
    raise SystemExit(main())
