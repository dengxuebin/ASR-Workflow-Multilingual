#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Korean ASR Workflow V2.0 (QA resume + translation schema + Korean vocalization hotfix V1.0.5).

Whisper Large-v3 Turbo (Korean) -> optional normalized/channel rescue candidates
-> Audio-SRT QA 1.6 + full Rumble cross-check + PLaMo -> retranslate QA-final
Korean SRT -> Chinese-only and Chinese-first/Korean-second bilingual SRT.

The workflow is local-only. It deliberately does not use English-specific
V2.3-V2.10 phrase-history repair modules or Japanese Haas models for Korean.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from asr_multilingual_bilingual import run_repaired_korean_translation, parse_srt
from process_stream import CarriageReturnNormalizer, iter_process_output_chunks

DEFAULT_CRISPASR_HOME = Path(r"C:\ASR\crispasr-vulkan")
DEFAULT_LLAMA_HOME = Path(r"C:\ASR\llama-vulkan-x64")
DEFAULT_WHISPER_MODEL = Path(r"C:\ASR\crispasr-vulkan\models\ggml-large-v3-turbo-q5_0.bin")
RUMBLE_SAMPLER_VERSION = "2.0.1"


def say(message: str) -> None:
    print(message, flush=True)


def _format_elapsed(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    whole = int(seconds)
    millis = int(round((seconds - whole) * 10))
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}小时{minutes:02d}分{secs:02d}.{millis}秒"
    if minutes:
        return f"{minutes}分{secs:02d}.{millis}秒"
    return f"{seconds:.1f}秒"


def _write_runtime_record(path: Path, label: str, elapsed_seconds: float, *,
                          status: str = "completed", exit_code: int | None = 0,
                          started_at: str | None = None, ended_at: str | None = None) -> None:
    """Persist one stage timer next to its log so resumed runs can report history."""
    record = {
        "elapsed_seconds": round(max(0.0, float(elapsed_seconds)), 3),
        "status": status,
        "exit_code": exit_code,
        "started_at": started_at or "",
        "ended_at": ended_at or datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    history: list[dict[str, Any]] = []
    if path.is_file():
        try:
            previous = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(previous, dict) and isinstance(previous.get("history"), list):
                history = [item for item in previous["history"] if isinstance(item, dict)]
            elif isinstance(previous, dict) and "elapsed_seconds" in previous:
                # Migrate a single-record sidecar from an earlier hotfix build.
                history = [{key: previous.get(key) for key in (
                    "elapsed_seconds", "status", "exit_code", "started_at", "ended_at")} ]
        except Exception:
            history = []
    history.append(record)
    payload = {
        "label": label,
        "attempts": len(history),
        "elapsed_seconds": round(sum(float(item.get("elapsed_seconds", 0.0) or 0.0) for item in history), 3),
        "last_elapsed_seconds": record["elapsed_seconds"],
        "status": status,
        "exit_code": exit_code,
        "history": history,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")
    tmp.replace(path)


def _write_runtime_summary(output_root: Path, *, invocation_elapsed: float,
                           no_translation: bool = False) -> Path:
    """Write/print a final runtime summary; reused legacy stages are not guessed."""
    expected = [
        ("音频抽取 / FFmpeg", output_root / "ffmpeg_extract.log.runtime.json"),
        ("韩语 Whisper Large-v3 Turbo", output_root / "whisper_initial_asr.log.runtime.json"),
        ("Audio-SRT QA + Rumble（QA 阶段不翻译）", output_root / "qa_workflow.log.runtime.json"),
        ("韩语→简体中文翻译与双语字幕生成", output_root / "translation_stage.runtime.json"),
    ]
    lines = [
        "韩语 ASR 工作流运行时间统计",
        "=" * 58,
    ]
    measured_total = 0.0
    measured_count = 0
    for label, record_path in expected:
        if label.startswith("韩语→") and no_translation:
            lines.append(f"{label}: 已按设置跳过")
            continue
        if record_path.is_file():
            try:
                payload = json.loads(record_path.read_text(encoding="utf-8-sig"))
                elapsed = float(payload.get("elapsed_seconds", 0.0))
                last_elapsed = float(payload.get("last_elapsed_seconds", elapsed))
                attempts = int(payload.get("attempts", 1))
                status = str(payload.get("status", "completed"))
                suffix = f"；累计{attempts}次" if attempts > 1 else ""
                if attempts > 1:
                    suffix += f"，最近一次 {_format_elapsed(last_elapsed)}"
                lines.append(f"{label}: {_format_elapsed(elapsed)}（累计阶段耗时，{status}{suffix}）")
                measured_total += elapsed
                measured_count += 1
                continue
            except Exception:
                pass
        # Translation reports from the shared engine already contain an exact
        # elapsed value, even when they were created before runtime sidecars existed.
        if label.startswith("韩语→"):
            report_path = output_root / "deliverables" / "korean_translation" / "translation_report.txt"
            if report_path.is_file():
                try:
                    report_text = report_path.read_text(encoding="utf-8-sig", errors="replace")
                    match = re.search(r"总耗时\s*[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*s", report_text, re.IGNORECASE)
                    if match:
                        elapsed = float(match.group(1))
                        lines.append(f"{label}: {_format_elapsed(elapsed)}（翻译报告记录的最近一次耗时）")
                        measured_total += elapsed
                        measured_count += 1
                        continue
                except Exception:
                    pass

        # Old V1.0.5 and earlier logs did not persist machine-readable timings.
        artifact_exists = False
        if "FFmpeg" in label:
            artifact_exists = (output_root / "_work").is_dir()
        elif "Whisper" in label:
            artifact_exists = any(output_root.glob("*_whisper_ko.srt"))
        elif "QA" in label:
            artifact_exists = (output_root / "qa_runs").is_dir()
        elif "翻译" in label:
            artifact_exists = (output_root / "deliverables" / "korean_translation" / "translation_report.txt").is_file()
        if artifact_exists:
            lines.append(f"{label}: 已复用历史结果；旧版本未保存结构化耗时，无法准确回溯")
        else:
            lines.append(f"{label}: 本次未执行 / 无可用计时记录")
    lines.extend([
        "-" * 58,
        f"本次命令总耗时（含恢复检查）: {_format_elapsed(invocation_elapsed)}",
    ])
    if measured_count:
        lines.append(f"本次版本已记录的阶段耗时合计: {_format_elapsed(measured_total)}（{measured_count}个阶段；不含未记录的历史阶段）")
    else:
        lines.append("阶段耗时合计: 暂无可读取的结构化阶段计时")
    lines.append("说明：复用的旧阶段不重新计时；没有历史计时记录时不会用文件时间猜测。")
    text = "\n".join(lines) + "\n"
    report = output_root / "workflow_runtime_summary.txt"
    report.write_text(text, encoding="utf-8-sig")
    say("\n" + text.rstrip())
    say(f"运行时间报告: {report}")
    return report


def run_capture(command: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)


def stream_process(
    command: list[str], *, cwd: Path, env: dict[str, str], log_path: Path, label: str,
    heartbeat_seconds: float = 15.0,
) -> int:
    """Run a child process and forward both newline and carriage-return progress."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    display = subprocess.list2cmdline(command) if os.name == "nt" else " ".join(command)
    say(f"\n[{label}] Command:\n{display}\n[{label}] Log: {log_path}")
    started = time.monotonic()
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        log.write(display + "\n\n")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(command, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=False, bufsize=0,
                                creationflags=creationflags)
        assert proc.stdout is not None
        normalizer = CarriageReturnNormalizer()
        for chunk in iter_process_output_chunks(proc.stdout, heartbeat_seconds=heartbeat_seconds):
            if chunk is None:
                elapsed_now = time.monotonic() - started
                heartbeat = (f"\n[{label}] 仍在运行；已耗时 {_format_elapsed(elapsed_now)}；"
                             "等待识别引擎下一次输出（此提示不是百分比）。\n")
                sys.stdout.write(heartbeat)
                sys.stdout.flush()
                log.write(heartbeat)
                log.flush()
                continue
            visible = normalizer.feed(chunk)
            if visible:
                sys.stdout.write(visible)
                sys.stdout.flush()
                log.write(visible)
                log.flush()
        proc.stdout.close()
        tail = normalizer.finish()
        if tail:
            sys.stdout.write(tail)
            sys.stdout.flush()
            log.write(tail)
            log.flush()
        rc = proc.wait()
        elapsed = time.monotonic() - started
        ended_at = datetime.now().astimezone().isoformat(timespec="seconds")
        log.write(f"\n[exit code: {rc}]\n[elapsed_seconds: {elapsed:.3f}]\n")
    _write_runtime_record(Path(str(log_path) + ".runtime.json"), label, elapsed,
                          status="completed" if rc == 0 else "failed", exit_code=rc,
                          started_at=started_at, ended_at=ended_at)
    say(f"[{label}] Exit code: {rc}; elapsed {elapsed:.1f}s")
    return rc


def _file_identity(path: Path) -> dict[str, Any]:
    try:
        p = path.expanduser().resolve()
        st = p.stat()
        return {"path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        return {"path": str(path), "missing": True}


def _atomic_manifest(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")
    tmp.replace(path)


def probe_media(media: Path, ffprobe: str, audio_stream_index: int) -> dict[str, Any]:
    cmd = [ffprobe, "-v", "error", "-select_streams", "a",
           "-show_entries", "stream=index,codec_name,sample_rate,channels,channel_layout,duration:format=duration",
           "-of", "json", str(media)]
    proc = run_capture(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr[-3000:]}")
    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError("No audio stream found in media")
    if audio_stream_index < 0 or audio_stream_index >= len(streams):
        raise ValueError(f"Audio stream index {audio_stream_index} invalid; found {len(streams)} audio stream(s)")
    stream = streams[audio_stream_index]
    duration_value = stream.get("duration") or (payload.get("format") or {}).get("duration")
    duration = float(duration_value or 0)
    if duration <= 0:
        raise RuntimeError("Cannot determine a positive media duration")
    return {
        "duration_seconds": duration, "codec": stream.get("codec_name"),
        "sample_rate": stream.get("sample_rate"), "channels": int(stream.get("channels") or 0),
        "channel_layout": stream.get("channel_layout"), "audio_stream_count": len(streams),
        "selected_audio_stream_index": audio_stream_index,
    }


def probe_wav_duration(wav: Path, ffprobe: str) -> float:
    proc = run_capture([ffprobe, "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1", str(wav)], timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe cannot read WAV: {proc.stderr[-1500:]}")
    return float(proc.stdout.strip())


def _srt_timestamp_to_ms(value: str) -> int:
    value = value.replace(".", ",")
    hms, millis = value.split(",", 1)
    hours, minutes, seconds = (int(part) for part in hms.split(":"))
    return ((hours * 3600 + minutes * 60 + seconds) * 1000) + int(millis.ljust(3, "0")[:3])


def _srt_ms_to_timestamp(value: int) -> str:
    value = max(0, int(value))
    hours, rem = divmod(value, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def repair_nonpositive_srt_cues(srt: Path, duration: float, *, min_duration_ms: int = 120) -> dict[str, Any]:
    """Conservatively repair Whisper's zero/negative-duration SRT entries.

    The raw CrispASR JSON is deliberately left untouched as forensic evidence.
    Exact consecutive duplicate cues with the same invalid timestamp and text
    are collapsed to one cue (e.g. a burst of identical zero-time `악` tokens).
    Other invalid cues are retained and assigned a short 120 ms display span.
    Valid cues and their timestamps/text are not changed.
    """
    raw = srt.read_text(encoding="utf-8-sig", errors="replace")
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [block.strip() for block in re.split(r"\n\s*\n", normalized) if block.strip()]
    if not blocks:
        return {"repaired": 0, "duplicates_removed": 0, "report": ""}

    timestamp_re = re.compile(
        r"^(\s*)(\d{1,}:\d{2}:\d{2}[,.]\d{1,3})(\s*-->\s*)"
        r"(\d{1,}:\d{2}:\d{2}[,.]\d{1,3})(.*)$"
    )
    output_blocks: list[str] = []
    repaired_items: list[str] = []
    duplicate_items: list[str] = []
    previous_invalid_key: tuple[int, str] | None = None

    for old_no, block in enumerate(blocks, 1):
        lines = block.split("\n")
        time_pos = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_pos is None:
            output_blocks.append(block)
            previous_invalid_key = None
            continue
        match = timestamp_re.match(lines[time_pos])
        if not match:
            output_blocks.append(block)
            previous_invalid_key = None
            continue
        try:
            start_ms = _srt_timestamp_to_ms(match.group(2))
            end_ms = _srt_timestamp_to_ms(match.group(4))
        except (ValueError, TypeError):
            output_blocks.append(block)
            previous_invalid_key = None
            continue

        text = "\n".join(lines[time_pos + 1:]).strip()
        text_key = re.sub(r"\s+", " ", text).casefold()
        invalid = end_ms <= start_ms
        if invalid:
            duplicate_key = (start_ms, text_key)
            if text_key and duplicate_key == previous_invalid_key:
                duplicate_items.append(f"SRT block {old_no}: duplicate invalid cue removed at {_srt_ms_to_timestamp(start_ms)} | {text!r}")
                continue

            fixed_end_ms = start_ms + max(50, int(min_duration_ms))
            # Keep repaired end inside the known media duration when there is
            # enough room; otherwise preserve a positive interval at the edge.
            duration_ms = max(0, int(round(duration * 1000)))
            if duration_ms > start_ms:
                fixed_end_ms = min(fixed_end_ms, duration_ms)
            if fixed_end_ms <= start_ms:
                fixed_end_ms = start_ms + max(50, int(min_duration_ms))
            lines[time_pos] = (
                f"{match.group(1)}{_srt_ms_to_timestamp(start_ms)}"
                f"{match.group(3)}{_srt_ms_to_timestamp(fixed_end_ms)}{match.group(5)}"
            )
            repaired_items.append(
                f"SRT block {old_no}: {_srt_ms_to_timestamp(start_ms)} --> "
                f"{_srt_ms_to_timestamp(fixed_end_ms)} | {text!r}"
            )
            previous_invalid_key = duplicate_key
        else:
            previous_invalid_key = None

        # CrispASR emits numeric cue indices. Re-number after duplicate removal
        # so common SRT readers and subsequent workflow stages see a clean file.
        if time_pos > 0 and lines[time_pos - 1].strip().isdigit():
            lines[time_pos - 1] = str(len(output_blocks) + 1)
        output_blocks.append("\n".join(lines))

    if not repaired_items and not duplicate_items:
        return {"repaired": 0, "duplicates_removed": 0, "report": ""}

    backup = srt.with_suffix(srt.suffix + ".before_timestamp_repair.bak")
    if not backup.exists():
        shutil.copy2(srt, backup)

    tmp = srt.with_name(srt.name + ".timestamp_repair.tmp")
    tmp.write_text("\n\n".join(output_blocks) + "\n", encoding="utf-8-sig", newline="\n")
    tmp.replace(srt)

    report_path = srt.with_name(srt.stem + "_timestamp_repair_report.txt")
    report_lines = [
        "Whisper SRT timestamp repair report",
        f"Source SRT: {srt}",
        f"Original blocks: {len(blocks)}",
        f"Repaired non-positive durations: {len(repaired_items)}",
        f"Collapsed consecutive exact duplicate invalid cues: {len(duplicate_items)}",
        f"Output blocks: {len(output_blocks)}",
        "Policy: keep valid cues unchanged; give other zero/negative-duration cues a 120 ms span; collapse only consecutive duplicates with identical text and identical invalid start time.",
        "The original SRT is preserved as .before_timestamp_repair.bak. CrispASR JSON is not modified.",
        "",
        "REPAIRED CUES:",
        *repaired_items,
        "",
        "DUPLICATES REMOVED:",
        *(duplicate_items or ["(none)" ]),
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8-sig")
    return {"repaired": len(repaired_items), "duplicates_removed": len(duplicate_items), "report": str(report_path), "backup": str(backup)}


def validate_srt_and_json(srt: Path, js: Path, duration: float) -> dict[str, Any]:
    if not srt.is_file() or srt.stat().st_size < 20:
        raise RuntimeError(f"Missing/empty Whisper SRT: {srt}")
    repair_info = repair_nonpositive_srt_cues(srt, duration)
    if repair_info.get("repaired") or repair_info.get("duplicates_removed"):
        say(
            "[SRT timestamp repair] "
            f"repaired={repair_info['repaired']}, "
            f"duplicates_removed={repair_info['duplicates_removed']}"
        )
        say(f"[SRT timestamp repair] report: {repair_info['report']}")
    cues = parse_srt(srt)
    max_end = max(c.end for c in cues)
    if max_end <= 0 or max_end > duration + max(5.0, duration * 0.01):
        raise RuntimeError(f"SRT end time {max_end:.2f}s is outside media duration {duration:.2f}s")
    if not js.is_file() or js.stat().st_size < 10:
        raise RuntimeError(f"Missing/empty Whisper JSON: {js}")
    payload = json.loads(js.read_text(encoding="utf-8-sig"))
    segments = payload.get("transcription") if isinstance(payload, dict) else None
    if not isinstance(segments, list) or not segments:
        raise RuntimeError("Whisper JSON has no non-empty transcription array")
    return {"srt_cue_count": len(cues), "json_segment_count": len(segments),
            "srt_last_end_seconds": max_end, "srt_bytes": srt.stat().st_size,
            "json_bytes": js.stat().st_size,
            "timestamp_repairs": repair_info.get("repaired", 0),
            "duplicate_invalid_cues_removed": repair_info.get("duplicates_removed", 0),
            "timestamp_repair_report": repair_info.get("report", "")}


def _load_valid_asr_checkpoint(srt: Path, js: Path, duration: float) -> dict[str, Any] | None:
    """Return validated ASR metadata, or None when a fresh Whisper pass is needed."""
    try:
        return validate_srt_and_json(srt, js, duration)
    except Exception:
        return None


def _extract_wav(media: Path, index: int, ffmpeg: str, output: Path, env: dict[str, str], log: Path) -> None:
    cmd = [ffmpeg, "-hide_banner", "-y", "-i", str(media), "-map", f"0:a:{index}",
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output)]
    rc = stream_process(cmd, cwd=output.parent, env=env, log_path=log, label="Extract 16 kHz mono audio")
    if rc != 0 or not output.is_file() or output.stat().st_size < 1000:
        raise RuntimeError(f"Audio extraction failed (exit code {rc})")


def _whisper_command(exe: Path, model: Path, wav: Path, base: Path,
                     backend: str, chunk_seconds: int, overlap: float) -> list[str]:
    """Build the validated legacy Whisper CLI command for Korean long-form ASR.

    The installed CrispASR 0.8.55 help supplied by the user does not advertise
    -pr/--print-realtime. Passing -pr makes the CLI print its help and exit 1
    before inference. Keep the previously validated legacy Whisper path (omit
    --backend whisper) and -mc 0, which was used to prevent repeated-context
    loops on long Korean recordings.

    -pp is advertised by the user's 0.8.55 help and enables Whisper progress
    output. This build's --flush-after is documented in its non-Whisper backend
    options, so it is deliberately NOT passed to Whisper. No unsupported or
    non-Whisper-only flags are added. The normal Whisper segment-print callback
    output is forwarded immediately by the shared process_stream reader.

    chunk_seconds/overlap remain in this function signature for compatibility
    with current call sites, but are intentionally not forwarded: this validated
    legacy Whisper invocation uses its native long-form seek/window loop.
    """
    return [str(exe), "-m", str(model), "-f", str(wav),
            "-l", "ko", "--gpu-backend", backend,
            "-t", str(max(1, int(os.environ.get("ASR_THREADS", "8")))),
            "-mc", "0", "-pp", "--split-on-punct",
            "-osrt", "-ojf", "-of", str(base)]


def _korean_ascii_stage_dir(crispasr_home: Path, crispasr_exe: Path, identity_hash: str) -> Path:
    """Return an ASCII-only directory for CrispASR input/output paths.

    The user's result directory may contain CJK characters. Keep CrispASR's
    own -f and -of paths ASCII-only, then copy generated SRT/JSON back to the
    normal result directory through Python's Unicode-aware file APIs.
    """
    parent = crispasr_home if str(crispasr_home).isascii() else Path(crispasr_exe.anchor)
    stage_dir = parent / "_korean_ascii_stage" / f"run_{identity_hash}"
    if not str(stage_dir).isascii():
        raise RuntimeError(f"Cannot create an ASCII-only CrispASR staging path from: {stage_dir}")
    return stage_dir


def _run_whisper_ascii_stage(exe: Path, model: Path, wav: Path, final_base: Path,
                             backend: str, chunk_seconds: int, overlap: float, *,
                             stage_dir: Path, tag: str, cwd: Path, env: dict[str, str],
                             log_path: Path, label: str) -> int:
    """Run Whisper with ASCII-only WAV/output paths; copy results to final_base."""
    if not str(stage_dir).isascii():
        raise RuntimeError(f"CrispASR staging path must be ASCII-only: {stage_dir}")
    if not wav.is_file():
        raise FileNotFoundError(f"Whisper input WAV does not exist: {wav}")
    stage_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", tag).strip("_-") or "pass"
    staged_wav = stage_dir / f"{safe_tag}_input.wav"
    staged_base = stage_dir / f"{safe_tag}_output"

    # Remove stale staged files before each pass. A hard link is nearly
    # instantaneous on the same volume; copy as a safe fallback across volumes.
    staged_wav.unlink(missing_ok=True)
    for suffix in (".srt", ".json"):
        Path(str(staged_base) + suffix).unlink(missing_ok=True)
    try:
        os.link(wav, staged_wav)
        link_mode = "hard link"
    except OSError:
        shutil.copy2(wav, staged_wav)
        link_mode = "copy"

    final_base.parent.mkdir(parents=True, exist_ok=True)
    cmd = _whisper_command(exe, model, staged_wav, staged_base,
                           backend, chunk_seconds, overlap)
    say(f"[{label}] ASCII-safe staging ({link_mode}): {staged_wav}")
    say(f"[{label}] ASCII-safe output base: {staged_base}")
    try:
        rc = stream_process(cmd, cwd=cwd, env=env, log_path=log_path, label=label)
        if rc == 0:
            for suffix in (".srt", ".json"):
                generated = Path(str(staged_base) + suffix)
                destination = Path(str(final_base) + suffix)
                if generated.is_file():
                    shutil.copy2(generated, destination)
        return rc
    finally:
        # A hard link only removes the staging name, not the original WAV.
        # If copying was required this also frees the temporary duplicate.
        staged_wav.unlink(missing_ok=True)


def _normalise_text(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "", flags=re.UNICODE).lower()


def write_rescue_comparison(primary_srt: Path, rescue_pairs: list[tuple[str, Path]], out_path: Path) -> int:
    if not rescue_pairs:
        return 0
    primary = parse_srt(primary_srt)
    rows: list[dict[str, str]] = []
    for label, path in rescue_pairs:
        if not path.is_file():
            continue
        for cue in parse_srt(path):
            best = None
            best_overlap = 0.0
            for base in primary:
                overlap = max(0.0, min(cue.end, base.end) - max(cue.start, base.start))
                if overlap > best_overlap:
                    best_overlap, best = overlap, base
            ratio = SequenceMatcher(None, _normalise_text(cue.text), _normalise_text(best.text) if best else "").ratio()
            relation = "no_time_match" if best is None or best_overlap <= 0 else ("similar" if ratio >= 0.85 else "different")
            rows.append({"source": label, "start": f"{cue.start:.3f}", "end": f"{cue.end:.3f}",
                         "candidate_text": cue.text, "primary_text": best.text if best else "",
                         "overlap_seconds": f"{best_overlap:.3f}", "text_similarity": f"{ratio:.4f}",
                         "relation": relation, "source_srt": str(path)})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["source", "start", "end", "candidate_text", "primary_text", "overlap_seconds", "text_similarity", "relation", "source_srt"]
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _read_qa_start_here(qa_dir: Path) -> str:
    path = qa_dir / "START_HERE.txt"
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""


def _resolve_qa_final_srt(qa_dir: Path | None, expected_stem: str | None = None) -> Path | None:
    """Resolve the QA final candidate across compatible QA output naming schemes.

    Newer QA builds may name the final candidate after the media file instead of
    `final.srt`. START_HERE.txt is the authoritative pointer when available.
    """
    if qa_dir is None or not qa_dir.is_dir():
        return None

    # Legacy Workbench 1.6 contract.
    legacy = qa_dir / "final.srt"
    if legacy.is_file() and legacy.stat().st_size >= 10:
        return legacy

    # Newer contract: START_HERE records the exact final-candidate path.
    start_text = _read_qa_start_here(qa_dir)
    labels = (
        "最终候选 SRT", "最终候选SRT", "最终候选版", "最终候选字幕",
        "Final candidate SRT", "Final SRT",
    )
    for line in start_text.splitlines():
        stripped = line.strip().lstrip("-•* ").strip()
        for label in labels:
            match = re.match(rf"^{re.escape(label)}\s*[:：]\s*(.+?)\s*$", stripped, flags=re.IGNORECASE)
            if not match:
                continue
            raw_path = match.group(1).strip().strip('"').strip("'")
            # Remove common trailing Markdown/code delimiters only.
            raw_path = raw_path.rstrip("` ")
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = (qa_dir / candidate).resolve()
            if candidate.is_file() and candidate.suffix.lower() == ".srt" and candidate.stat().st_size >= 10:
                return candidate

    # Some builds include the exact path in validation.json.
    validation_json = qa_dir / "validation.json"
    if validation_json.is_file():
        try:
            payload = json.loads(validation_json.read_text(encoding="utf-8-sig"))
            raw_path = payload.get("final_srt_path") if isinstance(payload, dict) else None
            if raw_path:
                candidate = Path(str(raw_path))
                if not candidate.is_absolute():
                    candidate = (qa_dir / candidate).resolve()
                if candidate.is_file() and candidate.suffix.lower() == ".srt" and candidate.stat().st_size >= 10:
                    return candidate
        except Exception:
            pass

    # Last-resort deterministic filename used by newer builds: <media-stem>.srt.
    if expected_stem:
        candidate = qa_dir / f"{expected_stem}.srt"
        if candidate.is_file() and candidate.stat().st_size >= 10:
            return candidate
    return None


def _qa_complete(qa_dir: Path | None, expected_stem: str | None = None) -> bool:
    if qa_dir is None or not qa_dir.is_dir():
        return False
    if not (qa_dir / "report.html").is_file() or not (qa_dir / "START_HERE.txt").is_file():
        return False
    candidate = _resolve_qa_final_srt(qa_dir, expected_stem)
    if candidate is None:
        return False
    try:
        cues = parse_srt(candidate)
        if not cues:
            return False
    except Exception:
        return False

    # Validation metadata names differ between QA versions. If the separate
    # validation file is absent, accept an explicit PASS recorded in START_HERE.
    validation_files = (
        qa_dir / "validation.json",
        qa_dir / "validation_summary.txt",
        qa_dir / "validation.txt",
    )
    if any(path.is_file() and path.stat().st_size > 0 for path in validation_files):
        return True
    start_text = _read_qa_start_here(qa_dir).casefold()
    return ("最终 srt 验证：pass" in start_text or "结构验证：pass" in start_text
            or "结构验证通过" in start_text or "final srt validation: pass" in start_text)


def _resume_identity_compatible(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    """Allow first-party workflow/translation hotfixes to resume existing work.

    Media, model binaries, adapter paths, QA/Rumble paths and all processing
    options remain strict. Size/mtime changes are ignored only for the Python
    workflow/helper/adapter files themselves, because replacing one of these
    files must not create a new run and discard already validated checkpoints.
    """
    import copy
    old = copy.deepcopy(previous)
    new = copy.deepcopy(current)
    for payload in (old, new):
        # Keep each script's path strict, but not its size/mtime. A QA code
        # upgrade can still request a QA-only refresh through qa_sampling_version.
        for field in ("workflow_script", "bilingual_helper", "qa_script", "translation_adapter"):
            script = payload.get(field)
            if isinstance(script, dict):
                script.pop("size", None)
                script.pop("mtime_ns", None)
    return old == new


def _find_compatible_output_root(
    output_parent: Path,
    identity: dict[str, Any],
    expected_stem: str | None = None,
    media_duration: float | None = None,
) -> Path | None:
    """Prefer the most complete compatible run, not merely the newest folder.

    A failed hotfix attempt may already have created a newer, empty run folder.
    Prefer a prior folder containing a valid initial Whisper SRT/JSON, completed
    QA result, and translation checkpoint so a translation-only retry does not
    repeat the expensive ASR stage.
    """
    if not output_parent.is_dir():
        return None
    matches: list[tuple[tuple[int, int, int, int], Path]] = []
    for folder in output_parent.glob("run_*"):
        manifest_path = folder / "korean_workflow_manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            previous = payload.get("identity") if isinstance(payload, dict) else None
            if not isinstance(previous, dict) or not _resume_identity_compatible(previous, identity):
                continue

            asr_valid = 0
            if expected_stem and media_duration is not None:
                srt_path = folder / f"{expected_stem}_whisper_ko.srt"
                json_path = folder / f"{expected_stem}_whisper_ko.json"
                asr_valid = int(_load_valid_asr_checkpoint(srt_path, json_path, media_duration) is not None)

            qa_valid = 0
            qa_candidates: list[Path] = []
            for key in ("qa_run_dir", "last_qa_run_dir"):
                raw = payload.get(key)
                if raw:
                    qa_candidates.append(Path(raw))
            qa_root = folder / "qa_runs"
            if qa_root.is_dir():
                qa_candidates.extend(p for p in qa_root.iterdir() if p.is_dir() and p.name.startswith("run_"))
            qa_valid = int(any(_qa_complete(candidate, expected_stem) for candidate in qa_candidates))

            translation_dir = folder / "deliverables" / "korean_translation"
            translation_checkpoint = int(
                (translation_dir / "translation_progress.csv").is_file()
                or (translation_dir / "translation_manifest.json").is_file()
            )
            score = (asr_valid, qa_valid, translation_checkpoint, folder.stat().st_mtime_ns)
            matches.append((score, folder))
        except Exception:
            continue
    return max(matches, key=lambda item: item[0])[1] if matches else None


def _latest_qa_run(qa_root: Path) -> Path | None:
    if not qa_root.is_dir():
        return None
    runs = [p for p in qa_root.iterdir() if p.is_dir() and p.name.startswith("run_")]
    return max(runs, key=lambda p: p.stat().st_mtime_ns) if runs else None


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Korean full local workflow: Whisper -> QA/Rumble -> repaired Korean/Chinese/bilingual outputs")
    ap.add_argument("--media", required=True, help="Input audio/video file")
    ap.add_argument("--crispasr-home", default=str(DEFAULT_CRISPASR_HOME))
    ap.add_argument("--crispasr-exe", default=None)
    ap.add_argument("--whisper-model", default=str(DEFAULT_WHISPER_MODEL))
    ap.add_argument("--llama-exe", default=str(DEFAULT_LLAMA_HOME / "llama.exe"))
    ap.add_argument("--rumble-model", default=str(DEFAULT_CRISPASR_HOME / "models" / "rumble-2-flash-q4_k.gguf"))
    ap.add_argument("--translation-model", default=str(DEFAULT_CRISPASR_HOME / "models" / "plamo-3-translate-0.8b-Q4_K_M.gguf"))
    ap.add_argument("--qa-script", default=str(here / "audio_srt_qa.py"))
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--ffprobe", default=None)
    ap.add_argument("--gpu-backend", choices=["auto", "vulkan", "cpu"], default="vulkan")
    ap.add_argument("--audio-stream-index", type=int, default=0, help="Zero-based index among audio streams")
    ap.add_argument("--chunk-seconds", type=int, default=30)
    ap.add_argument("--chunk-overlap", type=float, default=3.0)
    ap.add_argument("--sample-count", type=int, default=20)
    ap.add_argument("--max-clips", type=int, default=100)
    ap.add_argument("--rumble-full-coverage-seconds", type=float, default=60.0)
    ap.add_argument("--rumble-full-coverage-overlap", type=float, default=3.0)
    ap.add_argument("--rumble-sampling-mode", choices=["adaptive", "legacy", "full"], default="adaptive")
    ap.add_argument("--rumble-vad-model", default=str(DEFAULT_CRISPASR_HOME / "models" / "ggml-silero-v6.2.0.bin"))
    ap.add_argument("--rumble-low-risk-stratum-seconds", type=float, default=300.0)
    ap.add_argument("--rumble-low-risk-window-seconds", type=float, default=25.0)
    ap.add_argument("--translation-target", default="zh-hans")
    ap.add_argument("--no-rumble", action="store_true")
    ap.add_argument("--no-translation", action="store_true")
    ap.add_argument("--llama-context-size", type=int, default=8192)
    ap.add_argument("--llama-gpu-layers", type=int, default=99)
    ap.add_argument("--translation-context-cues", type=int, default=2)
    ap.add_argument("--translation-request-timeout", type=float, default=180.0)
    ap.add_argument("--translation-max-retries", type=int, default=3)
    ap.add_argument("--normalized-rescue", action="store_true",
                    help="Extra full-media Whisper pass after dynamic loudness normalization; candidate only, never auto-merges")
    ap.add_argument("--channel-rescue", action="store_true",
                    help="Extra Whisper pass on each of the first two channels when the selected stream is stereo/multichannel")
    ap.add_argument("--keep-intermediate-audio", action="store_true")
    ap.add_argument("--no-resume", action="store_true", help="Start a new run directory instead of reusing this task's checkpoints")
    ap.add_argument("--force-qa", action="store_true", help="Reuse the validated Korean Whisper SRT/JSON but force a fresh QA/Rumble pass")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def _korean_final_output_paths(result: dict[str, Any]) -> dict[str, str]:
    """Normalize multilingual-engine result keys for the Korean manifest.

    The shared engine returns `source_srt` and `repaired_srt`; older Korean
    code used `korean_srt`. Preserve the Korean manifest schema while accepting
    all supported engine result variants.
    """
    korean_srt = result.get("korean_srt") or result.get("source_srt") or result.get("repaired_srt")
    if not korean_srt:
        available = ", ".join(sorted(str(key) for key in result.keys()))
        raise RuntimeError(
            "Korean translation engine returned no Korean source SRT path; "
            f"available result keys: {available}"
        )
    return {
        "korean_srt": str(korean_srt),
        "chinese_srt": str(result.get("chinese_srt", "")),
        "bilingual_srt": str(result.get("bilingual_srt", "")),
        "translation_report": str(result.get("translation_report", "")),
    }


def _print_translation_diagnostics(result: dict[str, Any]) -> None:
    counts = result.get("translation_status_counts") or {}
    runtime = result.get("runtime") or {}
    total = int(result.get("cue_count", 0) or 0)
    completed = int(result.get("translated_cues", 0) or 0)
    missing = int(result.get("missing_translation_cues", 0) or 0)
    say("韩语→简体中文翻译结果：{}；完成/跳过 {}/{}；仍待翻译/失败 {}。".format(
        result.get("status", "unknown"), completed, total, missing))
    if counts:
        say("翻译状态分布：" + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    say("翻译服务诊断：PLaMo 已启动={}；模型请求尝试={}；启动前待请求={}；启动耗时={:.2f}s。".format(
        runtime.get("server_started", False), runtime.get("translation_requests", 0),
        runtime.get("pending_before_start", 0), float(runtime.get("server_start_seconds", 0.0) or 0.0)))
    service_error = str(runtime.get("service_error", "") or "").strip()
    if service_error:
        say("翻译服务错误：" + service_error[:1500])
    reasons = runtime.get("failure_reason_counts") or {}
    if reasons:
        say("失败原因分组：")
        for reason, count in list(reasons.items())[:8]:
            say(f"  {count} 条：{reason}")
    examples = runtime.get("failure_examples") or []
    if examples:
        say("失败字幕示例（最多 5 条）：")
        for row in examples[:5]:
            say("  cue {cue_index} [{start}-{end}] {status}: {error}".format(**{
                "cue_index": row.get("cue_index", ""), "start": row.get("start", ""),
                "end": row.get("end", ""), "status": row.get("status", ""),
                "error": str(row.get("error", ""))[:350],
            }))
    for label, key in (("翻译报告", "translation_report"), ("逐条检查点", "translation_checkpoint"),
                       ("语境缓存", "translation_cache")):
        if result.get(key):
            say(f"{label}：{result[key]}")


def main() -> int:
    invocation_started = time.monotonic()
    args = parse_args()
    media = Path(args.media).expanduser().resolve()
    if not media.is_file():
        say(f"ERROR: Media file does not exist: {media}")
        return 2
    crispasr_home = Path(args.crispasr_home).expanduser().resolve()
    crispasr_exe = Path(args.crispasr_exe).expanduser().resolve() if args.crispasr_exe else crispasr_home / "crispasr.exe"
    whisper_model = Path(args.whisper_model).expanduser().resolve()
    rumble_model = Path(args.rumble_model).expanduser().resolve()
    translation_model = Path(args.translation_model).expanduser().resolve()
    llama_exe = Path(args.llama_exe).expanduser().resolve()
    qa_script = Path(args.qa_script).expanduser().resolve()
    ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
    ffprobe = args.ffprobe or shutil.which("ffprobe")

    workbench_dir = Path(__file__).resolve().parent
    required = [("CrispASR", crispasr_exe), ("Whisper Large-v3 Turbo model", whisper_model), ("Audio-SRT QA script", qa_script)]
    if not args.no_rumble:
        required.extend([("Rumble model", rumble_model), ("Rumble adapter rumble_local.py", workbench_dir / "rumble_local.py")])
    if not args.no_translation:
        required.extend([("llama.cpp", llama_exe), ("PLaMo translation model", translation_model),
                         ("PLaMo adapter plamo_local.py", workbench_dir / "plamo_local.py")])
    missing = [f"{label}: {path}" for label, path in required if not path.is_file()]
    if missing:
        say("ERROR: Required files are missing:\n" + "\n".join("  - " + x for x in missing))
        return 2
    if not ffmpeg or not ffprobe:
        say("ERROR: ffmpeg/ffprobe not found on PATH; install FFmpeg or pass --ffmpeg/--ffprobe.")
        return 2
    if not 5 <= args.chunk_seconds <= 120:
        say("ERROR: --chunk-seconds must be 5..120")
        return 2
    if args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_seconds:
        say("ERROR: --chunk-overlap must be >=0 and shorter than chunk size")
        return 2
    if args.rumble_full_coverage_seconds <= 0 or args.rumble_full_coverage_overlap < 0 or args.rumble_full_coverage_overlap >= args.rumble_full_coverage_seconds:
        say("ERROR: invalid Rumble full-coverage chunk/overlap settings")
        return 2

    try:
        qa_source = qa_script.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        say(f"ERROR: Cannot read QA script: {exc}")
        return 2
    qa_markers = ["--rumble-sampling-mode", "--translation-target", "--no-open-report", '"ko"']
    missing_markers = [m for m in qa_markers if m not in qa_source]
    if missing_markers:
        say("ERROR: audio_srt_qa.py does not look like the compatible Workbench 1.6 build.")
        say("Missing markers: " + ", ".join(missing_markers))
        return 2

    try:
        media_info = probe_media(media, ffprobe, args.audio_stream_index)
    except Exception as exc:
        say(f"ERROR probing media: {type(exc).__name__}: {exc}")
        return 2

    safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", media.stem).strip(" ._-") or "media"
    media_stat = media.stat()
    identity = {
        "media": {"path": str(media), "size": media_stat.st_size, "mtime_ns": media_stat.st_mtime_ns},
        "crispasr": _file_identity(crispasr_exe), "whisper_model": _file_identity(whisper_model),
        "workflow_script": _file_identity(Path(__file__)),
        "bilingual_helper": _file_identity(Path(__file__).resolve().parent / "asr_multilingual_bilingual.py"),
        "qa_script": _file_identity(qa_script), "rumble_model": None if args.no_rumble else _file_identity(rumble_model),
        "translation_adapter": None if args.no_translation else _file_identity(Path(__file__).resolve().parent / "plamo_local.py"),
        "translation_model": None if args.no_translation else _file_identity(translation_model),
        "llama_exe": None if args.no_translation else _file_identity(llama_exe),
        "audio_stream_index": args.audio_stream_index, "gpu_backend": args.gpu_backend,
        "chunk_seconds": args.chunk_seconds, "chunk_overlap": args.chunk_overlap,
        "sample_count": args.sample_count, "max_clips": args.max_clips,
        "rumble_full_coverage_seconds": args.rumble_full_coverage_seconds,
        "rumble_full_coverage_overlap": args.rumble_full_coverage_overlap,
        "no_rumble": args.no_rumble, "no_translation": args.no_translation,
        "normalized_rescue": args.normalized_rescue, "channel_rescue": args.channel_rescue,
        "translation_context_cues": args.translation_context_cues,
        "llama_context_size": args.llama_context_size,
        "llama_gpu_layers": args.llama_gpu_layers,
    }
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    output_parent = crispasr_home / "output" / f"{safe_stem}-korean"
    output_root = output_parent / f"run_{identity_hash}"
    if args.no_resume:
        output_root = output_parent / f"run_{identity_hash}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    else:
        # Search even when the identity-derived folder already exists: a previous
        # failed resume may have created a newer empty folder. Prefer the prior
        # run with validated ASR/QA/checkpoints over that incomplete folder.
        compatible_root = _find_compatible_output_root(
            output_parent, identity, safe_stem, media_info["duration_seconds"]
        )
        if compatible_root is not None and compatible_root != output_root:
            output_root = compatible_root
            say(f"[resume] Reusing most-complete compatible prior run: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    ascii_stage_dir = _korean_ascii_stage_dir(crispasr_home, crispasr_exe, identity_hash)
    manifest_path = output_root / "korean_workflow_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file() and not args.no_resume:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception:
            manifest = {}
        if manifest.get("identity") and manifest["identity"] != identity:
            if _resume_identity_compatible(manifest["identity"], identity):
                say("[resume] Workflow script changed, but media/models/settings are identical; keeping existing checkpoints.")
            else:
                say("ERROR: Existing checkpoint identity does not match current inputs. Use --no-resume for a clean new run.")
                return 2
    manifest.update({"workflow": "Korean ASR Workflow V2.0", "identity": identity,
                     "media": str(media), "media_info": media_info,
                     "output_directory": str(output_root), "crispasr_ascii_stage_directory": str(ascii_stage_dir),
                     "last_started_at": datetime.now().astimezone().isoformat(timespec="seconds")})
    _atomic_manifest(manifest_path, manifest)

    if args.dry_run:
        wav_preview = ascii_stage_dir / "primary_input.wav"
        base_preview = ascii_stage_dir / "primary_output"
        say("Preflight passed (dry-run; no ASR/QA/translation started).")
        say(f"Media: {media}\nDuration: {media_info['duration_seconds']:.2f}s\nAudio channels: {media_info['channels']}")
        say(f"Output: {output_root}")
        say("Whisper command:")
        say(subprocess.list2cmdline(_whisper_command(crispasr_exe, whisper_model, wav_preview, base_preview,
                                                       args.gpu_backend, args.chunk_seconds, args.chunk_overlap)))
        say("QA language: ko; Rumble full coverage: " + ("ON" if not args.no_rumble else "OFF"))
        say("PLaMo Korean -> Simplified Chinese: " + ("ON" if not args.no_translation else "OFF"))
        return 0

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["CRISPASR_GAP_FILL"] = "1"
    work_dir = output_root / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    wav_path = work_dir / f"{safe_stem}_16k_mono.wav"
    primary_base = output_root / f"{safe_stem}_whisper_ko"
    primary_srt = Path(str(primary_base) + ".srt")
    primary_json = Path(str(primary_base) + ".json")

    try:
        # Stage 1: validate the transcript checkpoint FIRST. A completed ASR run
        # must resume without re-extracting a multi-hour WAV that was already
        # deleted after successful transcription.
        asr_quality = _load_valid_asr_checkpoint(primary_srt, primary_json, media_info["duration_seconds"])
        if asr_quality is not None:
            say(f"[resume] Reusing validated Korean Whisper transcript: {primary_srt}")

        if asr_quality is None:
            # Only extract/reuse the large intermediate WAV when Whisper actually
            # needs to run or be retried.
            wav_ok = False
            if wav_path.is_file() and wav_path.stat().st_size > 1000:
                try:
                    wav_duration = probe_wav_duration(wav_path, ffprobe)
                    wav_ok = abs(wav_duration - media_info["duration_seconds"]) <= max(3.0, media_info["duration_seconds"] * 0.01)
                except Exception:
                    wav_ok = False
            if wav_ok:
                say(f"[resume] Reusing extracted WAV: {wav_path}")
            else:
                manifest["status"] = "extracting_audio"
                _atomic_manifest(manifest_path, manifest)
                _extract_wav(media, args.audio_stream_index, ffmpeg, wav_path, env, output_root / "ffmpeg_extract.log")
                wav_duration = probe_wav_duration(wav_path, ffprobe)
                manifest["audio_extraction"] = {"status": "completed", "wav": str(wav_path), "duration_seconds": wav_duration, "bytes": wav_path.stat().st_size}
                _atomic_manifest(manifest_path, manifest)

            manifest["status"] = "whisper_transcribing"
            _atomic_manifest(manifest_path, manifest)
            rc = _run_whisper_ascii_stage(
                crispasr_exe, whisper_model, wav_path, primary_base,
                args.gpu_backend, args.chunk_seconds, args.chunk_overlap,
                stage_dir=ascii_stage_dir, tag="primary", cwd=crispasr_home, env=env,
                log_path=output_root / "whisper_initial_asr.log",
                label="Whisper Large-v3 Turbo Korean ASR")
            if rc != 0:
                raise RuntimeError(f"Whisper initial ASR failed with exit code {rc}")
            asr_quality = validate_srt_and_json(primary_srt, primary_json, media_info["duration_seconds"])
        manifest["initial_asr"] = {"status": "completed", "srt": str(primary_srt), "json": str(primary_json), "quality": asr_quality}
        manifest["status"] = "initial_asr_complete"
        _atomic_manifest(manifest_path, manifest)

        if not args.keep_intermediate_audio and wav_path.exists():
            try:
                wav_path.unlink(missing_ok=True)
                say("Temporary primary WAV deleted after validated ASR to save disk space.")
            except OSError as exc:
                say(f"NOTE: Could not delete temporary WAV: {exc}")

        # Optional whole-media rescans on normalized input / independent channels.
        rescue_pairs: list[tuple[str, Path]] = []
        rescue_status: dict[str, Any] = {}
        if args.normalized_rescue:
            norm_wav = work_dir / f"{safe_stem}_16k_mono_dynaudnorm.wav"
            norm_base = output_root / f"{safe_stem}_whisper_ko_normalized"
            norm_srt, norm_json = Path(str(norm_base) + ".srt"), Path(str(norm_base) + ".json")
            norm_ok = False
            try:
                validate_srt_and_json(norm_srt, norm_json, media_info["duration_seconds"])
                norm_ok = True
            except Exception:
                pass
            if not norm_ok:
                norm_cmd = [ffmpeg, "-hide_banner", "-y", "-i", str(media), "-map", f"0:a:{args.audio_stream_index}",
                            "-vn", "-af", "dynaudnorm=f=150:g=15:p=0.95:m=12", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(norm_wav)]
                norm_rc = stream_process(norm_cmd, cwd=work_dir, env=env, log_path=output_root / "ffmpeg_normalized_rescue.log", label="Normalize weak/dynamic audio")
                if norm_rc == 0 and norm_wav.is_file() and norm_wav.stat().st_size > 1000:
                    rc = _run_whisper_ascii_stage(
                        crispasr_exe, whisper_model, norm_wav, norm_base,
                        args.gpu_backend, args.chunk_seconds, args.chunk_overlap,
                        stage_dir=ascii_stage_dir, tag="normalized", cwd=crispasr_home, env=env,
                        log_path=output_root / "whisper_normalized_rescue.log",
                        label="Whisper normalized-audio rescue")
                    if rc == 0:
                        try:
                            validate_srt_and_json(norm_srt, norm_json, media_info["duration_seconds"])
                            norm_ok = True
                        except Exception as exc:
                            rescue_status["normalized_validation_error"] = str(exc)
            if norm_ok:
                rescue_pairs.append(("whisper_dynaudnorm", norm_srt))
                rescue_status["normalized"] = "completed"
            else:
                rescue_status["normalized"] = "failed_or_invalid"
            if not args.keep_intermediate_audio:
                norm_wav.unlink(missing_ok=True)

        if args.channel_rescue:
            if media_info["channels"] >= 2:
                channel_labels = [(0, "channel_1"), (1, "channel_2")]
                for channel_num, label in channel_labels:
                    ch_wav = work_dir / f"{safe_stem}_{label}.wav"
                    ch_base = output_root / f"{safe_stem}_whisper_ko_{label}"
                    ch_srt, ch_json = Path(str(ch_base) + ".srt"), Path(str(ch_base) + ".json")
                    ch_ok = False
                    try:
                        validate_srt_and_json(ch_srt, ch_json, media_info["duration_seconds"])
                        ch_ok = True
                    except Exception:
                        pass
                    if not ch_ok:
                        extract = [ffmpeg, "-hide_banner", "-y", "-i", str(media), "-map", f"0:a:{args.audio_stream_index}",
                                   "-vn", "-af", f"pan=mono|c0=c{channel_num}", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(ch_wav)]
                        erc = stream_process(extract, cwd=work_dir, env=env, log_path=output_root / f"ffmpeg_{label}.log", label=f"Extract {label}")
                        if erc == 0 and ch_wav.is_file() and ch_wav.stat().st_size > 1000:
                            crc = _run_whisper_ascii_stage(
                                crispasr_exe, whisper_model, ch_wav, ch_base,
                                args.gpu_backend, args.chunk_seconds, args.chunk_overlap,
                                stage_dir=ascii_stage_dir, tag=label, cwd=crispasr_home, env=env,
                                log_path=output_root / f"whisper_{label}.log",
                                label=f"Whisper {label} rescue")
                            if crc == 0:
                                try:
                                    validate_srt_and_json(ch_srt, ch_json, media_info["duration_seconds"])
                                    ch_ok = True
                                except Exception as exc:
                                    rescue_status[f"{label}_validation_error"] = str(exc)
                    if ch_ok:
                        rescue_pairs.append((f"whisper_{label}", ch_srt))
                        rescue_status[label] = "completed"
                    else:
                        rescue_status[label] = "failed_or_invalid"
                    if not args.keep_intermediate_audio:
                        ch_wav.unlink(missing_ok=True)
            else:
                rescue_status["channels"] = "skipped_source_mono"
                say("NOTE: channel rescue requested, but selected audio has fewer than 2 channels.")

        if rescue_pairs:
            manifest["rescue_candidates"] = [{"label": label, "srt": str(path)} for label, path in rescue_pairs]
            manifest["rescue_candidate_rows"] = write_rescue_comparison(primary_srt, rescue_pairs, output_root / "KOREAN_RESCUE_CANDIDATES.csv")
        manifest["rescue_status"] = rescue_status
        _atomic_manifest(manifest_path, manifest)

        # Stage 3: QA/Rumble/PLaMo. Reuse the last completed QA folder; if an interrupted
        # QA folder is incomplete, start a fresh QA pass while preserving the old folder.
        qa_root = output_root / "qa_runs"
        qa_dir = None
        saved_candidates = []
        for key in ("qa_run_dir", "last_qa_run_dir"):
            raw_dir = manifest.get(key)
            if raw_dir:
                saved_candidates.append(Path(raw_dir))
        stored_sampler_version = str(manifest.get("qa_sampling_version", ""))
        has_completed_qa = any(_qa_complete(candidate, safe_stem) for candidate in saved_candidates) or _qa_complete(_latest_qa_run(qa_root), safe_stem)
        sampler_upgrade_needed = bool(has_completed_qa and stored_sampler_version != RUMBLE_SAMPLER_VERSION)
        force_qa_refresh = bool(args.force_qa or sampler_upgrade_needed)
        if force_qa_refresh:
            if args.force_qa:
                say("[QA 强制更新] 按 --force-qa 要求重新运行抽样/QA/Rumble；已验证的 Whisper SRT/JSON 将复用，不会重新识别。")
            elif stored_sampler_version:
                say(f"[QA 算法更新] 检测到旧抽样版本 {stored_sampler_version}；将只重跑 QA/Rumble，不重跑已验证的 Whisper。")
            else:
                say("[QA 算法更新] 发现未记录抽样器版本的旧 QA 结果；将只重跑 QA/Rumble，不重跑已验证的 Whisper。")
        else:
            for saved_dir in saved_candidates:
                if _qa_complete(saved_dir, safe_stem):
                    qa_dir = saved_dir
                    break
            if qa_dir is None:
                latest_existing = _latest_qa_run(qa_root)
                if _qa_complete(latest_existing, safe_stem):
                    qa_dir = latest_existing
                    say(f"[resume] Recovered completed QA output folder: {qa_dir}")
        if qa_dir is None:
            before = set(p.resolve() for p in qa_root.iterdir() if p.is_dir()) if qa_root.is_dir() else set()
            qa_cmd = [sys.executable, str(qa_script), "--media", str(media), "--srt", str(primary_srt),
                      "--audio-stream-index", str(args.audio_stream_index), "--language", "ko",
                      "--sample-count", str(args.sample_count), "--max-clips", str(args.max_clips),
                      "--crispasr-exe", str(crispasr_exe),
                      "--rumble-model", str(rumble_model), "--llama-exe", str(llama_exe),
                      "--translation-model", str(translation_model), "--llama-context-size", str(args.llama_context_size),
                      "--llama-gpu-layers", str(args.llama_gpu_layers), "--translation-target", args.translation_target,
                      "--translation-context-cues", str(args.translation_context_cues),
                      "--rumble-sampling-mode", args.rumble_sampling_mode,
                      "--rumble-vad-model", str(Path(args.rumble_vad_model).expanduser().resolve()),
                      "--rumble-low-risk-stratum-seconds", str(args.rumble_low_risk_stratum_seconds),
                      "--rumble-low-risk-window-seconds", str(args.rumble_low_risk_window_seconds),
                      "--word-json", str(primary_json),
                      "--outdir", str(qa_root)]
            if ffmpeg:
                qa_cmd.extend(["--ffmpeg", str(ffmpeg)])
            if ffprobe:
                qa_cmd.extend(["--ffprobe", str(ffprobe)])
            if os.environ.get("ASR_OPEN_REPORT", "0") != "1":
                qa_cmd.append("--no-open-report")
            qa_cmd.extend(["--rumble-threads", str(max(1, int(os.environ.get("ASR_RUMBLE_THREADS", os.environ.get("ASR_THREADS", "8")))))])
            qa_cmd.append("--no-translation")
            env["ASR_QA_TRANSLATION_SKIP_REASON"] = (
                "韩语总工作流分阶段执行：QA 阶段只做源字幕检查与 Rumble 交叉识别；"
                "简体中文翻译在 QA 最终韩语候选确定后由总流程统一执行，避免翻译两次。"
            )
            say("QA 阶段说明：此处有意跳过内置 PLaMo 翻译；最终韩语字幕定稿后，主工作流会单独生成中文和双语字幕。")
            if args.no_rumble:
                qa_cmd.append("--no-verify-asr")
            else:
                qa_cmd.append("--verify-asr")
            manifest["status"] = "qa_running"
            manifest["qa_command"] = qa_cmd
            _atomic_manifest(manifest_path, manifest)
            rc = stream_process(qa_cmd, cwd=qa_script.parent, env=env,
                                log_path=output_root / "qa_workflow.log", label="Audio-SRT QA / Rumble（本阶段跳过翻译）")
            new_runs = [p for p in qa_root.iterdir() if p.is_dir() and p.resolve() not in before] if qa_root.is_dir() else []
            latest = max(new_runs, key=lambda p: p.stat().st_mtime_ns) if new_runs else None
            if rc != 0:
                manifest["status"] = "qa_failed"
                manifest["last_qa_exit_code"] = rc
                manifest["last_qa_run_dir"] = str(latest) if latest else ""
                _atomic_manifest(manifest_path, manifest)
                raise RuntimeError(f"Audio-SRT QA exited with code {rc}; see {output_root / 'qa_workflow.log'}")
            if not _qa_complete(latest, safe_stem):
                manifest["status"] = "qa_outputs_incomplete"
                manifest["last_qa_run_dir"] = str(latest) if latest else ""
                _atomic_manifest(manifest_path, manifest)
                raise RuntimeError(
                    "QA returned success, but no valid final-candidate SRT could be resolved from "
                    "final.srt / START_HERE.txt / validation metadata; report and START_HERE are also required"
                )
            qa_dir = latest
            manifest["qa_run_dir"] = str(qa_dir)
            manifest["qa_status"] = "completed"
            manifest["qa_sampling_version"] = RUMBLE_SAMPLER_VERSION
            _atomic_manifest(manifest_path, manifest)
        else:
            say(f"[resume] Reusing completed QA run: {qa_dir}")

        # Stage 4: use the exact QA candidate recorded in START_HERE; QA versions
        # may use either final.srt or a media-stem filename.
        qa_final_srt = _resolve_qa_final_srt(qa_dir, safe_stem)
        if qa_final_srt is None:
            raise RuntimeError(f"QA final candidate SRT could not be resolved in: {qa_dir}")
        parse_srt(qa_final_srt)  # fail closed on malformed blocks
        manifest["qa_final_srt"] = str(qa_final_srt)
        manifest["qa_run_dir"] = str(qa_dir)
        manifest["qa_status"] = "completed"
        manifest["qa_sampling_version"] = RUMBLE_SAMPLER_VERSION
        _atomic_manifest(manifest_path, manifest)
        if args.no_translation:
            ko_out = output_root / f"{safe_stem}_ko_repaired.srt"
            if qa_final_srt.resolve() != ko_out.resolve():
                shutil.copy2(qa_final_srt, ko_out)
            manifest["final_outputs"] = {"korean_srt": str(ko_out), "chinese_srt": "", "bilingual_srt": ""}
            manifest["final_translation_status"] = "disabled_by_user"
        else:
            translation_started = time.monotonic()
            translation_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
            result = run_repaired_korean_translation(
                media_path=media, source_srt=qa_final_srt, output_root=output_root / "deliverables",
                llama_exe=llama_exe, translation_model=translation_model,
                target_lang=args.translation_target, context_cues=args.translation_context_cues,
                llama_context_size=args.llama_context_size, llama_gpu_layers=args.llama_gpu_layers,
                request_timeout=args.translation_request_timeout, max_retries=args.translation_max_retries,
            )
            translation_elapsed = time.monotonic() - translation_started
            _write_runtime_record(output_root / "translation_stage.runtime.json",
                                  "Korean to Simplified Chinese translation", translation_elapsed,
                                  status=str(result.get("status", "completed")),
                                  exit_code=0 if result.get("status") == "completed" else 1,
                                  started_at=translation_started_at)
            # Accept the shared engine's `source_srt` / `repaired_srt` keys
            # as well as the older Korean-specific `korean_srt` alias.
            manifest["final_outputs"] = _korean_final_output_paths(result)
            manifest["final_translation_status"] = result["status"]
            manifest["translation_result"] = result
            _print_translation_diagnostics(result)
            if result["status"] != "completed":
                manifest["status"] = "translation_partial"
                _atomic_manifest(manifest_path, manifest)
                say("WARNING：自动分析和补译轮次结束后仍有译文未通过检查；已保存逐条检查点、失败原因及显式占位符。")
                say("Whisper、QA、Rumble 和可用译文均已保留；相同命令可继续只补缺失字幕，不会重跑已完成阶段。")

        if manifest.get("final_translation_status") == "partial":
            manifest["status"] = "translation_partial"
        else:
            manifest["status"] = "completed"
        manifest["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        manifest["qa_report"] = str(qa_dir / "report.html")
        manifest["qa_start_here"] = str(qa_dir / "START_HERE.txt")
        _atomic_manifest(manifest_path, manifest)

        runtime_report = _write_runtime_summary(
            output_root, invocation_elapsed=time.monotonic() - invocation_started,
            no_translation=args.no_translation)
        manifest["runtime_report"] = str(runtime_report)
        manifest["last_successful_invocation_elapsed_seconds"] = round(time.monotonic() - invocation_started, 3)
        _atomic_manifest(manifest_path, manifest)

        say("\n============================================================")
        say("KOREAN ASR WORKFLOW V2.0 COMPLETED" if manifest.get("final_translation_status") != "partial" else "KOREAN ASR WORKFLOW V2.0 COMPLETED WITH TRANSLATION GAPS")
        say(f"Output folder: {output_root}")
        say(f"Initial Korean Whisper SRT: {primary_srt}")
        say(f"QA final Korean source: {qa_final_srt}")
        for key, value in manifest.get("final_outputs", {}).items():
            if value:
                say(f"{key}: {value}")
        say(f"QA HTML report (not auto-opened): {qa_dir / 'report.html'}")
        say(f"QA START_HERE: {qa_dir / 'START_HERE.txt'}")
        if rescue_pairs:
            say(f"Rescue candidate comparison (not auto-merged): {output_root / 'KOREAN_RESCUE_CANDIDATES.csv'}")
        say("Note: Rumble differences are evidence for review, not guaranteed truth; Whisper/QA output is not manually word-verified.")
        say("============================================================")
        if manifest.get("final_translation_status") == "partial":
            say("INCOMPLETE: 韩语中文翻译尚未全部完成；相同命令可续跑，成功检查点会保留。")
            return 5
        return 0
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["last_error"] = f"{type(exc).__name__}: {exc}"
        manifest["last_error_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        _atomic_manifest(manifest_path, manifest)
        (output_root / "ERROR.txt").write_text(manifest["last_error"] + "\n", encoding="utf-8-sig")
        say(f"ERROR: {manifest['last_error']}")
        say(f"Manifest: {manifest_path}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
