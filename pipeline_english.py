#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""English ASR Workflow 2.13.0: adaptive Rumble sampling, evidence-gated repair, and one-pass final translation.

The original VAD-enabled Parakeet transcript remains the primary baseline.
The VAD-enabled Parakeet pass is the only default whole-media ASR pass.
All additional rescue passes (no-VAD, telephone-band/dynamic normalization,
left/right channels, Whisper, and focused hard-case rescans) are opt-in.
Workflow, QA, Rumble and PLaMo checkpoints are persisted for safe resumption.
Candidate text is never silently merged into the primary SRT.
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
from difflib import SequenceMatcher
from datetime import datetime
from pathlib import Path
from process_stream import CarriageReturnNormalizer, iter_process_output_chunks
from crispasr_live_output import parakeet_live_output_args, parakeet_live_output_status
from typing import Any

import asr_learning
import asr_v23_auto_memory
from asr_v23_repair import (
    find_prior_run_transcripts, load_focus_ranges, make_focus_batch, map_focus_srt,
    extract_primary_overlap_subset, multi_model_auto_repair, regression_guard_merge, rumble_csv_to_srt,
)
from asr_v24_candidate_guard import build_candidate_evidence
from asr_v26_pipeline_diagnostics import run_pipeline_diagnostics
from asr_v27_short_phrase_guard import audit_historical_short_phrases
from asr_v28_alignment_guard import audit_v28_alignment_and_recovery
from asr_v29_subtitle_integrity import run_v29_subtitle_integrity
from asr_v210_finalize_repair import run_v210_finalize_repair
from asr_v212_repaired_bilingual import run_repaired_bilingual_translation

DEFAULT_CRISPASR_HOME = Path(r"C:\ASR\crispasr-vulkan")
DEFAULT_LLAMA_HOME = Path(r"C:\ASR\llama-vulkan-x64")
DEFAULT_WHISPER_MODEL = Path(r"C:\ASR\crispasr-vulkan\models\ggml-large-v3-turbo-q5_0.bin")
TIME_RE = re.compile(
    r"(?m)^\s*(\d{2,}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*"
    r"(\d{2,}:\d{2}:\d{2}[,.]\d{1,3})(?:\s+.*)?$"
)

# Active manifest references let each child-process duration be checkpointed
# immediately, so completed ASR passes remain measurable after auto-resume.
_ACTIVE_TIMING_MANIFEST: dict[str, Any] | None = None
_ACTIVE_TIMING_MANIFEST_PATH: Path | None = None


def say(message: str) -> None:
    print(message, flush=True)


def timestamp_seconds(value: str) -> float:
    value = value.replace(".", ",")
    hms, ms = value.split(",", 1)
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 3600 + m * 60 + s + int(ms.ljust(3, "0")[:3]) / 1000.0


def run_capture(command: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def stream_process(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    label: str,
) -> int:
    """Run a child process while showing and saving combined output."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    display = subprocess.list2cmdline(command) if os.name == "nt" else " ".join(command)
    say(f"\n[{label}] Command:")
    say(display)
    say(f"[{label}] Log: {log_path}")
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        log.write(display + "\n\n")
        proc = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=False,
            bufsize=0,
        )
        assert proc.stdout is not None
        normalizer = CarriageReturnNormalizer()
        for chunk in iter_process_output_chunks(proc.stdout, heartbeat_seconds=15.0):
            if chunk is None:
                heartbeat = (f"\n[{label}] 仍在运行；已耗时 {time.monotonic() - started:.1f}s；"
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
        log.write(f"\n[exit code: {rc}]\n")
    elapsed = max(0.0, time.monotonic() - started)
    say(f"[{label}] Exit code: {rc}; elapsed {elapsed:.1f}s")
    if _ACTIVE_TIMING_MANIFEST is not None and _ACTIVE_TIMING_MANIFEST_PATH is not None:
        event = {
            "label": label,
            "elapsed_seconds": round(elapsed, 3),
            "exit_code": int(rc),
            "log_path": str(log_path),
            "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        _ACTIVE_TIMING_MANIFEST.setdefault("process_timings", []).append(event)
        write_manifest(_ACTIVE_TIMING_MANIFEST_PATH, _ACTIVE_TIMING_MANIFEST)
    return rc


def probe_media(media: Path, ffprobe: str, audio_stream_index: int = 0) -> dict[str, Any]:
    """Inspect all audio streams, then return the selected audio stream metadata.

    audio_stream_index is the zero-based index among audio streams, not the
    absolute stream index in the container.
    """
    cmd = [
        ffprobe,
        "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=index,codec_name,sample_rate,channels,channel_layout,duration:format=duration",
        "-of", "json",
        str(media),
    ]
    result = run_capture(cmd, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe could not inspect the media:\n{result.stderr[-3000:]}")
    try:
        data = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON: {exc}") from exc
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError("No audio stream was found in the input media.")
    if audio_stream_index < 0 or audio_stream_index >= len(streams):
        raise RuntimeError(
            f"Audio stream index {audio_stream_index} is invalid; this file has {len(streams)} audio stream(s)."
        )
    stream = streams[audio_stream_index]
    duration_value = stream.get("duration") or (data.get("format") or {}).get("duration")
    try:
        duration = float(duration_value)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise RuntimeError("Could not determine a positive audio duration from ffprobe.")
    return {
        "duration_seconds": duration,
        "codec": stream.get("codec_name"),
        "sample_rate": stream.get("sample_rate"),
        "channels": int(stream.get("channels") or 0),
        "channel_layout": stream.get("channel_layout"),
        "audio_stream_count": len(streams),
        "selected_audio_stream_index": audio_stream_index,
        "audio_streams": [
            {
                "index": i,
                "container_stream_index": item.get("index"),
                "codec": item.get("codec_name"),
                "sample_rate": item.get("sample_rate"),
                "channels": item.get("channels"),
                "channel_layout": item.get("channel_layout"),
            }
            for i, item in enumerate(streams)
        ],
    }


def probe_wav_duration(wav: Path, ffprobe: str) -> float:
    cmd = [
        ffprobe,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(wav),
    ]
    result = run_capture(cmd, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe could not verify the extracted WAV:\n{result.stderr[-2000:]}")
    try:
        return float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"Could not parse extracted WAV duration: {result.stdout!r}") from exc


def validate_srt_and_json(srt_path: Path, json_path: Path, media_duration: float) -> dict[str, Any]:
    if not srt_path.is_file():
        raise RuntimeError(f"Parakeet did not create the expected SRT: {srt_path}")
    if srt_path.stat().st_size < 20:
        raise RuntimeError(f"Parakeet SRT is empty or unexpectedly small: {srt_path}")
    srt_text = srt_path.read_text(encoding="utf-8-sig", errors="replace")
    matches = list(TIME_RE.finditer(srt_text))
    if not matches:
        raise RuntimeError("Parakeet SRT has no valid timestamp lines; refusing to start QA.")
    max_end = max(timestamp_seconds(match.group(2)) for match in matches)
    if max_end <= 0:
        raise RuntimeError("Parakeet SRT contains no positive end timestamp.")
    if max_end > media_duration + max(5.0, media_duration * 0.01):
        raise RuntimeError(
            f"Parakeet SRT ends at {max_end:.2f}s, beyond the media duration "
            f"({media_duration:.2f}s); refusing to start QA."
        )

    if not json_path.is_file() or json_path.stat().st_size < 10:
        raise RuntimeError(f"Parakeet did not create a usable full JSON file: {json_path}")
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Parakeet JSON is invalid: {exc}") from exc
    transcription = payload.get("transcription") if isinstance(payload, dict) else None
    if not isinstance(transcription, list) or not transcription:
        raise RuntimeError("Parakeet JSON has no non-empty 'transcription' array.")

    return {
        "srt_cue_count": len(matches),
        "srt_last_end_seconds": max_end,
        "json_segment_count": len(transcription),
        "srt_bytes": srt_path.stat().st_size,
        "json_bytes": json_path.stat().st_size,
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Atomically persist the workflow checkpoint manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)



def build_parakeet_command(
    crispasr_exe: Path,
    model: Path,
    audio_path: Path,
    output_base: Path,
    gpu_backend: str,
    vad_model: Path,
    use_vad: bool,
) -> list[str]:
    command = [
        str(crispasr_exe),
        "--backend", "parakeet",
        "-m", str(model),
        "-f", str(audio_path),
        "-l", "en",
        "--gpu-backend", gpu_backend,
        "-t", str(max(1, int(os.environ.get("ASR_THREADS", "8")))),
    ]
    if use_vad:
        command.extend(["--vad", "--vad-model", str(vad_model)])
        # Parakeet is not Whisper: -pr is not its live-subtitle switch.
        # On builds that advertise it, flush each completed VAD segment as SRT.
        command.extend(parakeet_live_output_args(crispasr_exe, use_vad=True))
    command.extend(["-pp", "--split-on-punct", "--require-word-timestamps", "-osrt", "-ojf", "-of", str(output_base)])
    return command


def build_whisper_command(
    crispasr_exe: Path,
    model: Path,
    audio_path: Path,
    output_base: Path,
    gpu_backend: str,
    chunk_seconds: int,
    chunk_overlap: float,
) -> list[str]:
    # CrispASR 0.8.55 legacy Whisper path: deliberately omit --backend whisper,
    # -pr and external chunk flags; these are not part of the validated CLI path.
    # -mc 0 is fixed to avoid repeated-context loops on long recordings.
    return [
        str(crispasr_exe),
        "-m", str(model),
        "-f", str(audio_path),
        "-l", "en",
        "--gpu-backend", gpu_backend,
        "-t", str(max(1, int(os.environ.get("ASR_THREADS", "8")))),
        "-mc", "0", "-pp", "--split-on-punct", "-osrt", "-ojf", "-of", str(output_base),
    ]


def parse_srt_cues(path: Path) -> list[dict[str, Any]]:
    """Parse basic SRT blocks without depending on a third-party package."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip())
    cues: list[dict[str, Any]] = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        time_line_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_line_index is None:
            continue
        match = re.search(
            r"(\d{2,}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{2,}:\d{2}:\d{2}[,.]\d{1,3})",
            lines[time_line_index],
        )
        if not match:
            continue
        cue_text = " ".join(lines[time_line_index + 1:]).strip()
        if not cue_text:
            continue
        cues.append({
            "index": len(cues) + 1,
            "start": timestamp_seconds(match.group(1)),
            "end": timestamp_seconds(match.group(2)),
            "text": cue_text,
        })
    return cues


def normalize_text_for_compare(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+(?:['’][a-z0-9]+)?", text.lower()))


def interval_gap(a: dict[str, Any], b: dict[str, Any]) -> float:
    if a["end"] < b["start"]:
        return b["start"] - a["end"]
    if b["end"] < a["start"]:
        return a["start"] - b["end"]
    return 0.0


def compare_rescue_srt(
    primary_srt: Path,
    candidate_srt: Path,
    variant_name: str,
    output_rows: list[dict[str, str]],
) -> dict[str, int]:
    """Compare candidate cues against the primary transcript by time and text.

    This is a review aid, not a truth detector. Timing alignment can differ
    between ASR engines, so all non-matching rows remain human-review candidates.
    """
    primary = parse_srt_cues(primary_srt)
    candidate = parse_srt_cues(candidate_srt)
    counts = {"matched": 0, "text_difference": 0, "possible_missed": 0}
    for cue in candidate:
        nearest = None
        nearest_gap = float("inf")
        nearest_similarity = 0.0
        for base in primary:
            gap = interval_gap(cue, base)
            # Prefer cues within +/- 2 seconds; otherwise retain nearest cue for context.
            similarity = SequenceMatcher(
                None,
                normalize_text_for_compare(cue["text"]),
                normalize_text_for_compare(base["text"]),
                autojunk=False,
            ).ratio()
            score = gap - min(similarity, 1.0) * 0.05
            if score < nearest_gap:
                nearest_gap = score
                nearest = base
                nearest_similarity = similarity
        actual_gap = interval_gap(cue, nearest) if nearest else float("inf")
        if nearest is None or actual_gap > 1.25:
            classification = "POSSIBLE_MISSED_IN_PRIMARY"
            counts["possible_missed"] += 1
            action = "Listen to this interval; add only if speech is audible"
        elif nearest_similarity < 0.55:
            classification = "TEXT_DIFFERENCE_REVIEW"
            counts["text_difference"] += 1
            action = "Compare wording against the audio; do not auto-replace"
        else:
            classification = "MATCHED_OR_SEGMENTATION_VARIANT"
            counts["matched"] += 1
            action = "No immediate action; check only if this interval is known to be wrong"
        output_rows.append({
            "variant": variant_name,
            "candidate_cue": str(cue["index"]),
            "candidate_start": f"{cue['start']:.3f}",
            "candidate_end": f"{cue['end']:.3f}",
            "candidate_text": cue["text"],
            "primary_nearest_cue": str(nearest["index"]) if nearest else "",
            "primary_start": f"{nearest['start']:.3f}" if nearest else "",
            "primary_end": f"{nearest['end']:.3f}" if nearest else "",
            "primary_text": nearest["text"] if nearest else "",
            "time_gap_seconds": f"{actual_gap:.3f}" if nearest else "",
            "text_similarity": f"{nearest_similarity:.3f}" if nearest else "0.000",
            "classification": classification,
            "recommended_action": action,
        })
    return counts


def write_rescue_comparison(
    output_root: Path,
    primary_srt: Path,
    candidate_files: list[tuple[str, Path]],
) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    summaries: dict[str, Any] = {}
    for variant, path in candidate_files:
        if not path.is_file():
            continue
        counts = compare_rescue_srt(primary_srt, path, variant, rows)
        summaries[variant] = {"candidate_srt": str(path), **counts}
    csv_path = output_root / "asr_rescue_comparison.csv"
    fields = [
        "variant", "candidate_cue", "candidate_start", "candidate_end", "candidate_text",
        "primary_nearest_cue", "primary_start", "primary_end", "primary_text",
        "time_gap_seconds", "text_similarity", "classification", "recommended_action",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary_path = output_root / "asr_rescue_summary.txt"
    summary_lines = [
        "English ASR 2.2 - 补漏识别对照摘要",
        "=" * 64,
        f"主字幕（VAD）：{primary_srt}",
        f"差异清单：{csv_path}",
        "说明：自动时间/文本比较只用于定位疑似漏听和分歧，不代表候选文本一定正确。",
        "请播放对应音频核实后再修改 final.srt。",
        "",
    ]
    for variant, stats in summaries.items():
        summary_lines.extend([
            f"[{variant}]",
            f"候选字幕：{stats['candidate_srt']}",
            f"疑似主字幕漏听：{stats['possible_missed']}",
            f"同一时段文本分歧：{stats['text_difference']}",
            f"大致匹配/仅分段不同：{stats['matched']}",
            "",
        ])
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8-sig")
    return {"csv": str(csv_path), "summary": str(summary_path), "variants": summaries, "rows": len(rows)}


def _gapfill_norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+(?:['’][a-z0-9]+)?", str(text or "").casefold()))


def _time_intersection(a: dict[str, Any], b: dict[str, Any]) -> float:
    return max(0.0, min(float(a["end"]), float(b["end"])) - max(float(a["start"]), float(b["start"])))


def _overlap_of_shorter(a: dict[str, Any], b: dict[str, Any]) -> float:
    inter = _time_intersection(a, b)
    shorter = min(float(a["end"]) - float(a["start"]), float(b["end"]) - float(b["start"]))
    return inter / max(0.001, shorter)


def _time_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    inter = _time_intersection(a, b)
    union = max(float(a["end"]), float(b["end"])) - min(float(a["start"]), float(b["start"]))
    return inter / max(0.001, union)


def _format_srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def auto_gapfill_from_two_models(
    primary_srt: Path,
    parakeet_no_vad_srt: Path,
    whisper_srt: Path,
    output_srt: Path,
    report_csv: Path,
    summary_txt: Path,
    min_gap_seconds: float = 0.25,
) -> dict[str, Any]:
    """Safely insert missing SRT cues only when two distinct ASR models agree.

    Parakeet no-VAD and Whisper cues must agree in text and timing. A candidate is
    inserted only when the primary timeline has a genuine uncovered gap. A cue
    already occupied by the primary transcript is never overwritten by this
    gap-insertion stage. The report keeps non-auto cases for machine review.
    """
    primary = parse_srt_cues(primary_srt)
    parakeet = parse_srt_cues(parakeet_no_vad_srt)
    whisper = parse_srt_cues(whisper_srt)
    used_whisper: set[int] = set()
    pairs: list[dict[str, Any]] = []
    report_rows: list[dict[str, str]] = []

    for p_idx, pc in enumerate(parakeet):
        best = None
        best_score = -1.0
        best_sim = 0.0
        best_overlap = 0.0
        for w_idx, wc in enumerate(whisper):
            if w_idx in used_whisper:
                continue
            overlap = _overlap_of_shorter(pc, wc)
            start_delta = abs(float(pc["start"]) - float(wc["start"]))
            end_delta = abs(float(pc["end"]) - float(wc["end"]))
            # Timing tolerance allows ordinary model segmentation differences, but
            # rejects unrelated cues from adjacent sentences.
            if overlap < 0.35 and (start_delta > 1.0 or end_delta > 1.4):
                continue
            pn, wn = _gapfill_norm(pc["text"]), _gapfill_norm(wc["text"])
            sim = SequenceMatcher(None, pn, wn, autojunk=False).ratio() if pn and wn else 0.0
            score = 0.65 * sim + 0.35 * overlap
            if score > best_score:
                best, best_score, best_sim, best_overlap = w_idx, score, sim, overlap
        if best is None:
            report_rows.append({
                "action": "NO_WHISPER_TIME_MATCH", "start": f'{pc["start"]:.3f}', "end": f'{pc["end"]:.3f}',
                "text_similarity": "", "time_overlap_shorter": "", "parakeet_no_vad_text": pc["text"],
                "whisper_text": "", "primary_cue": "", "primary_text": "", "result_text": "",
                "reason": "Parakeet 无 VAD 候选没有找到足够接近的 Whisper 时间段；仅记录，不自动补入。",
            })
            continue

        wc = whisper[best]
        used_whisper.add(best)
        pnorm, wnorm = _gapfill_norm(pc["text"]), _gapfill_norm(wc["text"])
        exact = bool(pnorm and wnorm and pnorm == wnorm)
        # Require near-verbatim agreement. Very short utterances must match exactly.
        token_count = max(len(pnorm.split()), len(wnorm.split()))
        threshold = 1.0 if token_count <= 2 else 0.92
        agreed = exact or best_sim >= threshold
        start = (float(pc["start"]) + float(wc["start"])) / 2
        end = (float(pc["end"]) + float(wc["end"])) / 2
        if end <= start:
            end = max(float(pc["end"]), float(wc["end"]))
        candidate = {"start": start, "end": end, "text": wc["text"].strip()}

        # Find a unique primary cue with strong temporal correspondence. This path
        # only repairs grossly divergent cues; normal wording differences are review-only.
        primary_matches = []
        for base in primary:
            ov_p = _overlap_of_shorter(pc, base)
            ov_w = _overlap_of_shorter(wc, base)
            iou = _time_iou(candidate, base)
            if min(ov_p, ov_w) >= 0.72 and iou >= 0.50:
                primary_matches.append((min(ov_p, ov_w) + iou, base, min(ov_p, ov_w), iou))
        primary_matches.sort(key=lambda x: x[0], reverse=True)

        action = "REVIEW_MODEL_TEXT_DISAGREEMENT"
        reason = "Parakeet 无 VAD 与 Whisper 在文本上未达到严格一致阈值；不自动修改。"
        primary_cue_id = ""
        primary_text = ""
        result_text = ""

        if agreed and primary_matches:
            if len(primary_matches) > 1 and primary_matches[0][0] - primary_matches[1][0] < 0.12:
                action = "REVIEW_AMBIGUOUS_PRIMARY_ALIGNMENT"
                reason = "候选同时覆盖多条主字幕，无法唯一确定要修改的字幕。"
            else:
                base = primary_matches[0][1]
                primary_cue_id = str(base["index"])
                primary_text = base["text"]
                base_norm = _gapfill_norm(base["text"])
                cand_norm = _gapfill_norm(candidate["text"])
                base_sim = SequenceMatcher(None, base_norm, cand_norm, autojunk=False).ratio() if base_norm and cand_norm else 0.0
                corrupt = "\ufffd" in base["text"] or not base_norm
                if corrupt or (base_sim < 0.45 and _time_iou(candidate, base) >= 0.65):
                    action = "AUTO_REPLACE_TWO_MODEL_CONSENSUS"
                    reason = "Parakeet 无 VAD 与 Whisper 文本近乎一致，时间均唯一对应同一条主字幕，且主字幕为空/乱码或与候选严重冲突；自动替换並记录。"
                    result_text = wc["text"].strip()
                    base["text"] = result_text
                elif base_sim >= 0.85:
                    action = "KEEP_PRIMARY_ALREADY_AGREES"
                    reason = "主字幕与两模型候选基本一致，无需修改。"
                else:
                    action = "REVIEW_EXISTING_CUE_DIFFERENCE"
                    reason = "两模型候选对齐到已有主字幕，但与主字幕存在中度差异；不自动替换，保留为复核项。"
        elif agreed:
            # Insert only into a genuinely empty time interval. This avoids duplicate
            # subtitles where models merely split/merge the same sentence differently.
            min_gap = min((interval_gap(candidate, base) for base in primary), default=float("inf"))
            overlaps = [base for base in primary if _time_intersection(candidate, base) > 0.05]
            if overlaps:
                action = "REVIEW_CANDIDATE_OVERLAPS_PRIMARY"
                reason = "候选与现有主字幕存在时间重叠；可能是切分差异或字幕内容不一致，不自动添加。"
            elif min_gap < min_gap_seconds:
                action = "REVIEW_CANDIDATE_TOO_CLOSE_TO_PRIMARY"
                reason = f"最近主字幕距离仅 {min_gap:.3f}s，可能造成字幕挤压或错误插入；不自动添加。"
            elif end - start < 0.12 or end - start > 20.0:
                action = "REVIEW_IMPLAUSIBLE_DURATION"
                reason = "候选时间长度超出自动补录的安全范围。"
            else:
                action = "AUTO_INSERT_TWO_MODEL_CONSENSUS"
                reason = "Parakeet 无 VAD 与 Whisper 的文本近乎一致、时间互相吻合，且主字幕时间轴存在未覆盖空白；自动补入。"
                result_text = wc["text"].strip()
                pairs.append({"start": start, "end": end, "text": result_text, "source": "Parakeet no-VAD + Whisper"})
        elif not agreed:
            action = "REVIEW_MODEL_TEXT_DISAGREEMENT"
            reason = f"候选文本相似度 {best_sim:.3f} 未达到阈值 {threshold:.2f}；不自动修改。"

        report_rows.append({
            "action": action, "start": f"{start:.3f}", "end": f"{end:.3f}",
            "text_similarity": f"{best_sim:.3f}", "time_overlap_shorter": f"{best_overlap:.3f}",
            "parakeet_no_vad_text": pc["text"], "whisper_text": wc["text"],
            "primary_cue": primary_cue_id, "primary_text": primary_text, "result_text": result_text,
            "reason": reason,
        })

    # Report Whisper-only tails too; they are not auto-inserted because a single model
    # is insufficient evidence for correcting the primary transcript.
    for w_idx, wc in enumerate(whisper):
        if w_idx not in used_whisper:
            report_rows.append({
                "action": "WHISPER_ONLY_REVIEW", "start": f'{wc["start"]:.3f}', "end": f'{wc["end"]:.3f}',
                "text_similarity": "", "time_overlap_shorter": "", "parakeet_no_vad_text": "",
                "whisper_text": wc["text"], "primary_cue": "", "primary_text": "", "result_text": "",
                "reason": "Whisper 有独立候选但没有匹配到 Parakeet 无 VAD；单模型证据不足，不自动补入。",
            })

    # Remove duplicate/overlapping additions (if a model generated repeated chunks).
    accepted: list[dict[str, Any]] = []
    for item in sorted(pairs, key=lambda x: (x["start"], x["end"])):
        if any(_time_intersection(item, prior) > 0.10 for prior in accepted):
            report_rows.append({
                "action": "REVIEW_DUPLICATE_GAP_CANDIDATE", "start": f'{item["start"]:.3f}', "end": f'{item["end"]:.3f}',
                "text_similarity": "1.000", "time_overlap_shorter": "1.000", "parakeet_no_vad_text": item["text"],
                "whisper_text": item["text"], "primary_cue": "", "primary_text": "", "result_text": "",
                "reason": "候选与已接收补录候选时间重叠，防止重复插入。",
            })
        else:
            accepted.append(item)

    final_entries = [{"start": float(c["start"]), "end": float(c["end"]), "text": str(c["text"])} for c in primary]
    final_entries.extend(accepted)
    final_entries.sort(key=lambda x: (x["start"], x["end"]))
    output_srt.write_text(
        "\n\n".join(
            f"{i}\n{_format_srt_time(item['start'])} --> {_format_srt_time(item['end'])}\n{item['text']}"
            for i, item in enumerate(final_entries, 1)
        ) + "\n",
        encoding="utf-8-sig",
    )

    report_fields = ["action", "start", "end", "text_similarity", "time_overlap_shorter",
                     "parakeet_no_vad_text", "whisper_text", "primary_cue", "primary_text", "result_text", "reason"]
    with report_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=report_fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(report_rows)

    counts: dict[str, int] = {}
    for row in report_rows:
        counts[row["action"]] = counts.get(row["action"], 0) + 1
    review_count = sum(1 for row in report_rows
                       if not row["action"].startswith("AUTO_")
                       and row["action"] != "KEEP_PRIMARY_ALREADY_AGREES")
    summary = {
        "primary_cues": len(primary), "parakeet_no_vad_cues": len(parakeet), "whisper_cues": len(whisper),
        "auto_inserted": len(accepted), "auto_replaced": counts.get("AUTO_REPLACE_TWO_MODEL_CONSENSUS", 0),
        "review_rows": review_count,
        "actions": counts, "output_srt": str(output_srt), "report_csv": str(report_csv),
    }
    lines = [
        "English ASR V2.1 自动补漏摘要", "=" * 64,
        f"主字幕原始条数：{len(primary)}", f"Parakeet 无 VAD 候选：{len(parakeet)} 条",
        f"Whisper 独立候选：{len(whisper)} 条", f"自动补入空白区间：{len(accepted)} 条",
        f"双模型一致后自动纠正原字幕：{summary['auto_replaced']} 条",
        f"待自动复核项：{summary['review_rows']} 条", f"输出字幕：{output_srt}", f"自动判读明细：{report_csv}",
        "自动规则：只有 Parakeet 无 VAD 与 Whisper 在时间和文本上高度一致，且原时间轴确有空白时才自动补入；" 
        "普通识别分歧、时间重叠、单模型候选均不自动覆盖。", "",
    ]
    summary_txt.write_text("\n".join(lines), encoding="utf-8-sig")
    return summary



def file_identity(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {"path": ""}
    p = Path(path).expanduser()
    try:
        p = p.resolve()
        st = p.stat()
        return {"path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        return {"path": str(p), "missing": True}


def build_resume_config(args: argparse.Namespace, media: Path, crispasr_exe: Path, model: Path,
                        vad_model: Path, whisper_model: Path, rumble_model: Path,
                        translation_model: Path, llama_exe: Path, qa_script: Path,
                        ffmpeg: str, ffprobe: str) -> dict[str, Any]:
    return {
        "media": file_identity(media),
        "crispasr_exe": file_identity(crispasr_exe),
        "parakeet_model": file_identity(model),
        "vad_model": file_identity(vad_model),
        "whisper_model": file_identity(whisper_model) if args.whisper_rescue else None,
        "rumble_model": file_identity(rumble_model),
        "translation_model": None if args.no_translation else file_identity(translation_model),
        "llama_exe": None if args.no_translation else file_identity(llama_exe),
        "workflow_script": file_identity(Path(__file__)),
        "qa_script": file_identity(qa_script),
        "rumble_adapter": file_identity(qa_script.parent / "rumble_local.py"),
        "plamo_adapter": file_identity(qa_script.parent / "plamo_local.py"),
        "consensus_review": file_identity(qa_script.parent / "consensus_review.py"),
        "learning_helper": file_identity(Path(__file__).resolve().parent / "asr_learning.py"),
        "workflow_helper_modules": {
            name: file_identity(Path(__file__).resolve().parent / f"{name}.py")
            for name in (
                "asr_v23_auto_memory", "asr_v23_repair", "asr_v24_candidate_guard",
                "asr_v26_pipeline_diagnostics", "asr_v27_short_phrase_guard",
                "asr_v28_alignment_guard", "asr_v29_subtitle_integrity",
                "asr_v210_finalize_repair", "asr_v212_repaired_bilingual", "rumble_smart_sampling",
            )
        },
        "ffmpeg": file_identity(ffmpeg),
        "ffprobe": file_identity(ffprobe),
        "audio_stream_index": args.audio_stream_index,
        "gpu_backend": args.gpu_backend,
        "stream_threshold": args.stream_threshold,
        "no_vad_rescue": args.no_vad_rescue,
        "phone_enhance_rescue": args.phone_enhance_rescue,
        "channel_rescue": args.channel_rescue,
        "whisper_rescue": args.whisper_rescue,
        "focus_rescue": args.focus_rescue,
        "focus_ranges_csv": file_identity(args.focus_ranges_csv) if args.focus_rescue else None,
        "whisper_chunk_seconds": args.whisper_chunk_seconds if args.whisper_rescue else None,
        "whisper_chunk_overlap": args.whisper_chunk_overlap if args.whisper_rescue else None,
        "disable_auto_gapfill": args.disable_auto_gapfill,
        "no_rumble_auto_repair": args.no_rumble_auto_repair,
        "sample_count": args.sample_count,
        "max_clips": args.max_clips,
        "rumble_full_coverage_seconds": args.rumble_full_coverage_seconds,
        "rumble_full_coverage_overlap": args.rumble_full_coverage_overlap,
        "rumble_sampling_mode": args.rumble_sampling_mode,
        "rumble_vad_model": file_identity(Path(args.rumble_vad_model)) if args.rumble_vad_model else None,
        "rumble_low_risk_stratum_seconds": args.rumble_low_risk_stratum_seconds,
        "rumble_low_risk_window_seconds": args.rumble_low_risk_window_seconds,
        "no_translation": args.no_translation,
        "keep_intermediate_audio": args.keep_intermediate_audio,
    }


def resume_signature(config: dict[str, Any]) -> str:
    raw = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _legacy_v212_resume_config_matches(old_config: dict[str, Any], current_config: dict[str, Any]) -> bool:
    """Allow V2.12.1 in-progress runs to migrate when only workflow code changed.

    The original processing inputs, models, QA/ASR adapters and V2.3-V2.10 helpers
    must still match. Only the main workflow file identity and the newly-added
    V2.12.2 bilingual helper are excluded from the legacy comparison.
    """
    if not isinstance(old_config, dict) or not isinstance(current_config, dict):
        return False
    old = json.loads(json.dumps(old_config))
    current = json.loads(json.dumps(current_config))
    old.pop("workflow_script", None)
    current.pop("workflow_script", None)
    # A PLaMo adapter code-only compatibility fix must not invalidate completed
    # Parakeet/QA checkpoints. Keep the adapter path strict; ignore only size/mtime.
    for payload in (old, current):
        adapter = payload.get("plamo_adapter")
        if isinstance(adapter, dict):
            adapter.pop("size", None)
            adapter.pop("mtime_ns", None)
    old_helpers = old.get("workflow_helper_modules")
    current_helpers = current.get("workflow_helper_modules")
    if isinstance(old_helpers, dict):
        old_helpers.pop("asr_v212_repaired_bilingual", None)
    if isinstance(current_helpers, dict):
        current_helpers.pop("asr_v212_repaired_bilingual", None)
    return old == current


def find_incomplete_run(parent: Path, signature: str,
                        current_config: dict[str, Any] | None = None) -> tuple[Path, dict[str, Any]] | None:
    if not parent.is_dir():
        return None
    candidates = sorted(parent.glob("run_*"), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True)
    for candidate in candidates:
        manifest_path = candidate / "english_workflow_manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if (data.get("workflow_version") != "2.12"
                or data.get("status") in {"completed", "dry_run_complete"}):
            continue
        if data.get("resume_signature") == signature:
            return candidate, data
        if current_config and _legacy_v212_resume_config_matches(data.get("resume_config", {}), current_config):
            data["legacy_v212_resume_migration"] = "V2.12.1 -> V2.12.2; validated all processing inputs except workflow-script identity and the new final translation helper"
            return candidate, data
    return None


def qa_resume_is_complete(qa_dir: Path) -> tuple[bool, Path | None]:
    marker = qa_dir / "qa_resume_manifest.json"
    if not marker.is_file():
        return False, None
    try:
        data = json.loads(marker.read_text(encoding="utf-8-sig"))
    except Exception:
        return False, None
    if data.get("status") != "completed":
        return False, None
    final_value = str(data.get("final_srt_path") or "").strip()
    final_path = Path(final_value) if final_value else None
    if final_path and not final_path.is_file():
        return False, None
    return True, final_path


def set_step(manifest: dict[str, Any], manifest_path: Path, name: str,
             status: str, **details: Any) -> None:
    steps = manifest.setdefault("steps", {})
    entry = dict(steps.get(name, {})) if isinstance(steps.get(name), dict) else {}
    entry.update({"status": status, "updated_at": datetime.now().astimezone().isoformat(timespec="seconds")})
    entry.update(details)
    steps[name] = entry
    write_manifest(manifest_path, manifest)




def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _seconds(value: Any) -> float:
    try:
        return max(0.0, float(value or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}小时{minutes:02d}分{secs:02d}秒"
    if minutes:
        return f"{minutes}分{secs:02d}秒"
    return f"{secs}秒"


def collect_runtime_summary(output_root: Path, manifest: dict[str, Any],
                            current_invocation_seconds: float) -> dict[str, Any]:
    """Aggregate primary/rescue process timings and the QA model timers."""
    process_rows = manifest.get("process_timings", [])
    if not isinstance(process_rows, list):
        process_rows = []

    totals = {
        "audio_preparation": 0.0,
        "parakeet_primary": 0.0,
        "parakeet_no_vad": 0.0,
        "parakeet_phone": 0.0,
        "parakeet_channel": 0.0,
        "parakeet_focus": 0.0,
        "whisper": 0.0,
        "qa_process": 0.0,
    }
    for row in process_rows:
        if not isinstance(row, dict):
            continue
        label = str(row.get("label", "" )).lower()
        elapsed = _seconds(row.get("elapsed_seconds"))
        if label == "audio extraction" or "audio preparation" in label or label.startswith("extract "):
            totals["audio_preparation"] += elapsed
        elif "workbench qa" in label or label.startswith("final qa"):
            totals["qa_process"] += elapsed
        elif label == "parakeet v3 asr":
            totals["parakeet_primary"] += elapsed
        elif "parakeet vad-off rescue" in label:
            totals["parakeet_no_vad"] += elapsed
        elif "parakeet telephone-band rescue" in label:
            totals["parakeet_phone"] += elapsed
        elif "parakeet" in label and "channel rescue" in label:
            totals["parakeet_channel"] += elapsed
        elif "parakeet focused" in label:
            totals["parakeet_focus"] += elapsed
        elif "whisper" in label:
            totals["whisper"] += elapsed

    qa_dirs = sorted(output_root.glob("qa_runs*/run_v212_resume"))
    rumble_start = 0.0
    rumble_inference = 0.0
    rumble_clips = 0
    plamo_start = 0.0
    plamo_inference = 0.0
    plamo_stage_wall = 0.0
    plamo_requests = 0
    plamo_enabled = False
    plamo_statuses: list[str] = []
    repaired_translation_stage_wall = 0.0
    repaired_translation_requests = 0
    repaired_translation_missing_cues = 0
    for qa_dir in qa_dirs:
        data = _read_json_dict(qa_dir / "runtime_timing.json")
        rumble = data.get("rumble", {}) if isinstance(data.get("rumble"), dict) else {}
        plamo = data.get("plamo", {}) if isinstance(data.get("plamo"), dict) else {}
        rumble_start += _seconds(rumble.get("model_start_seconds_total"))
        rumble_inference += _seconds(rumble.get("request_inference_seconds_total"))
        rumble_clips += int(rumble.get("clips_completed") or 0)
        if plamo:
            plamo_enabled = plamo_enabled or bool(plamo.get("enabled"))
            plamo_start += _seconds(plamo.get("server_start_seconds_total"))
            plamo_inference += _seconds(plamo.get("request_inference_seconds_total"))
            plamo_stage_wall += _seconds(plamo.get("stage_wall_seconds_total"))
            plamo_requests += int(plamo.get("actual_requests_total") or 0)
            if plamo.get("status"):
                plamo_statuses.append(str(plamo["status"]))

    # V2.12.2 translation-only PLaMo pass over the repaired English SRT.
    repaired_translation_dir = output_root / "repaired_translation"
    repaired_plamo = _read_json_dict(repaired_translation_dir / "plamo_runtime_timing.json")
    repaired_stage = _read_json_dict(repaired_translation_dir / "repaired_translation_timing.json")
    repaired_translation_stage_wall = _seconds(repaired_stage.get("stage_wall_seconds_total"))
    repaired_translation_requests = int(repaired_plamo.get("actual_requests_total") or 0)
    plamo_start += _seconds(repaired_plamo.get("server_start_seconds_total"))
    plamo_inference += _seconds(repaired_plamo.get("request_inference_seconds_total"))
    plamo_requests += repaired_translation_requests
    plamo_stage_wall += repaired_translation_stage_wall
    if repaired_plamo or repaired_stage:
        plamo_enabled = True
    repaired_summary = manifest.get("v212_repaired_bilingual_outputs", {})
    if isinstance(repaired_summary, dict):
        try:
            repaired_translation_missing_cues = int(repaired_summary.get("missing_translation_cues") or 0)
        except (TypeError, ValueError):
            repaired_translation_missing_cues = 0
        if repaired_summary.get("status"):
            plamo_statuses.append(f"repaired_translation:{repaired_summary.get('status')}")

    parakeet_total = sum(totals[k] for k in (
        "parakeet_primary", "parakeet_no_vad", "parakeet_phone",
        "parakeet_channel", "parakeet_focus"))
    rumble_total = rumble_start + rumble_inference
    plamo_total = plamo_start + plamo_inference
    first_started = str(manifest.get("started_at", ""))
    completed_value = str(manifest.get("completed_at", ""))
    wall_total = None
    if first_started and completed_value:
        try:
            wall_total = max(0.0, (datetime.fromisoformat(completed_value) -
                                  datetime.fromisoformat(first_started)).total_seconds())
        except Exception:
            wall_total = None

    return {
        "process_totals_seconds": {k: round(v, 3) for k, v in totals.items()},
        "parakeet_total_seconds": round(parakeet_total, 3),
        "rumble_model_start_seconds": round(rumble_start, 3),
        "rumble_request_inference_seconds": round(rumble_inference, 3),
        "rumble_total_seconds": round(rumble_total, 3),
        "rumble_completed_clips": rumble_clips,
        "plamo_model_start_seconds": round(plamo_start, 3),
        "plamo_request_inference_seconds": round(plamo_inference, 3),
        "plamo_total_model_seconds": round(plamo_total, 3),
        "plamo_stage_wall_seconds": round(plamo_stage_wall, 3),
        "plamo_actual_requests": plamo_requests,
        "plamo_enabled": plamo_enabled,
        "plamo_statuses": plamo_statuses,
        "repaired_translation_stage_wall_seconds": round(repaired_translation_stage_wall, 3),
        "repaired_translation_actual_requests": repaired_translation_requests,
        "repaired_translation_missing_cues": repaired_translation_missing_cues,
        "current_invocation_seconds": round(current_invocation_seconds, 3),
        "first_start_to_completion_seconds": round(wall_total, 3) if wall_total is not None else None,
        "qa_run_directories": [str(p) for p in qa_dirs],
    }


def print_runtime_summary(summary: dict[str, Any], resumed: bool = False) -> None:
    process = summary.get("process_totals_seconds", {})
    fmt = _format_duration
    say("\n" + "=" * 72)
    say("模型使用时间与整条工作流耗时汇总")
    say("-" * 72)
    say(f"Parakeet V3 主识别（VAD ON）：{fmt(_seconds(process.get('parakeet_primary')))}")
    for key, label in (("parakeet_no_vad", "Parakeet VAD-OFF 补救"),
                       ("parakeet_phone", "电话频段增强 Parakeet 补救"),
                       ("parakeet_channel", "左右声道 Parakeet 补救"),
                       ("parakeet_focus", "重点时间窗 Parakeet 补救"),
                       ("whisper", "Whisper 独立/重点窗补救")):
        value = _seconds(process.get(key))
        say(f"{label}：{fmt(value) if value > 0 else '未执行'}")
    say(f"Parakeet 全部识别调用合计：{fmt(_seconds(summary.get('parakeet_total_seconds')))}")
    say("")
    rumble_start = _seconds(summary.get("rumble_model_start_seconds"))
    rumble_infer = _seconds(summary.get("rumble_request_inference_seconds"))
    if rumble_start > 0 or rumble_infer > 0 or int(summary.get("rumble_completed_clips") or 0) > 0:
        say(f"Rumble-2-Flash 模型启动累计：{fmt(rumble_start)}")
        say(f"Rumble 成功片段请求推理累计：{fmt(rumble_infer)}")
        say(f"Rumble 模型使用计时小计：{fmt(_seconds(summary.get('rumble_total_seconds')))}")
        say(f"Rumble 已完成片段数：{int(summary.get('rumble_completed_clips') or 0)}")
    else:
        say("Rumble-2-Flash：未执行或没有可用计时记录")
    say("")
    if summary.get("plamo_enabled") and (
        _seconds(summary.get("plamo_model_start_seconds")) > 0 or
        _seconds(summary.get("plamo_request_inference_seconds")) > 0 or
        _seconds(summary.get("repaired_translation_stage_wall_seconds")) > 0
    ):
        say(f"PLaMo 模型启动累计：{fmt(_seconds(summary.get('plamo_model_start_seconds')))}")
        say(f"PLaMo 实际生成请求累计：{fmt(_seconds(summary.get('plamo_request_inference_seconds')))}")
        say(f"PLaMo 实际模型使用计时小计：{fmt(_seconds(summary.get('plamo_total_model_seconds')))}")
        say(f"PLaMo 翻译阶段墙钟时间（含服务启动、翻译流程及关闭）：{fmt(_seconds(summary.get('plamo_stage_wall_seconds')))}")
        say(f"PLaMo 实际模型请求数（未命中缓存）：{int(summary.get('plamo_actual_requests') or 0)}")
        say(f"修复版字幕重新翻译墙钟时间：{fmt(_seconds(summary.get('repaired_translation_stage_wall_seconds')))}；实际请求数：{int(summary.get('repaired_translation_actual_requests') or 0)}；未生成译文字幕：{int(summary.get('repaired_translation_missing_cues') or 0)}")
    elif summary.get("plamo_enabled"):
        say("PLaMo：已启用，但本轮没有可用的模型启动/请求计时；请查看 translation_status.txt")
    else:
        say("PLaMo：未执行或本轮关闭")
    say("")
    say(f"音频预处理/提取子进程累计：{fmt(_seconds(process.get('audio_preparation')))}")
    say(f"QA 子进程累计耗时（包含 Rumble/PLaMo 阶段，不能与模型小计直接相加）：{fmt(_seconds(process.get('qa_process')))}")
    say(f"本次工作流总墙钟时间：{fmt(_seconds(summary.get('current_invocation_seconds')))}")
    if summary.get("first_start_to_completion_seconds") is not None and resumed:
        say(f"首次启动至本次完成的自然历时（包含暂停/断点间隔）：{fmt(_seconds(summary.get('first_start_to_completion_seconds')))}")
    say("说明：Parakeet/Whisper 为整个识别进程耗时；Rumble/PLaMo 请求耗时包含接口与服务开销，不等于纯 GPU 核心计算时间。QA 子进程时间包住模型阶段，勿将所有小计简单相加。")
    say("=" * 72)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Run English ASR Workflow 2.13.0 with adaptive Rumble sampling, evidence-gated repair, automatic resume, and repaired bilingual outputs."
    )
    p.add_argument("--media", required=True, help="Input audio or video file")
    p.add_argument("--crispasr-home", default=str(DEFAULT_CRISPASR_HOME))
    p.add_argument("--crispasr-exe", default=None)
    p.add_argument("--parakeet-model", default=None)
    p.add_argument("--vad-model", default=None)
    p.add_argument("--llama-exe", default=str(DEFAULT_LLAMA_HOME / "llama.exe"))
    p.add_argument("--rumble-model", default=None)
    p.add_argument("--translation-model", default=None)
    p.add_argument("--qa-script", default=str(here / "audio_srt_qa.py"))
    p.add_argument("--ffmpeg", default=None)
    p.add_argument("--ffprobe", default=None)
    p.add_argument("--gpu-backend", choices=["auto", "vulkan", "cpu"], default="vulkan")
    p.add_argument("--audio-stream-index", type=int, default=0,
                   help="Zero-based audio stream index in the media container; default 0")
    no_vad_group = p.add_mutually_exclusive_group()
    no_vad_group.add_argument("--vad-off-rescue", dest="no_vad_rescue", action="store_true",
                              help="Opt in to an additional full-media Parakeet pass with VAD disabled")
    no_vad_group.add_argument("--disable-no-vad-rescue", dest="no_vad_rescue", action="store_false",
                              help="Compatibility alias: keep the default (no VAD-OFF pass)")
    channel_group = p.add_mutually_exclusive_group()
    channel_group.add_argument("--channel-rescue", dest="channel_rescue", action="store_true",
                               help="Opt in to separate left/right Parakeet passes for stereo audio")
    channel_group.add_argument("--no-channel-rescue", dest="channel_rescue", action="store_false",
                               help="Disable left/right channel rescue (default)")
    whisper_group = p.add_mutually_exclusive_group()
    whisper_group.add_argument("--whisper-rescue", dest="whisper_rescue", action="store_true",
                               help="Opt in to an independent full-media Whisper Large-v3 Turbo pass")
    whisper_group.add_argument("--no-whisper-rescue", dest="whisper_rescue", action="store_false",
                               help="Disable Whisper rescue (default)")
    phone_group = p.add_mutually_exclusive_group()
    phone_group.add_argument("--phone-enhance-rescue", dest="phone_enhance_rescue", action="store_true",
                             help="Opt in to full-media telephone-band filtering + dynamic-normalization Parakeet rescue")
    phone_group.add_argument("--no-phone-enhance-rescue", dest="phone_enhance_rescue", action="store_false",
                             help="Disable telephone-band / dynamic-normalization rescue (default)")
    p.add_argument("--focus-rescue", dest="focus_rescue", action="store_true",
                   help="Opt in to the V2.8 hard-case window rescans (raw/filtered/normalized/slow/channel variants)")
    p.add_argument("--focus-ranges-csv", default=str(here / "V210_FOCUS_RANGES.csv"),
                   help="Known difficult audio windows used only when --focus-rescue is enabled")
    p.add_argument("--no-rumble-auto-repair", action="store_true",
                   help="Do not use Rumble timestamped segments as a third-model repair candidate")
    p.set_defaults(no_vad_rescue=False, channel_rescue=False, whisper_rescue=False,
                   phone_enhance_rescue=False, focus_rescue=False)
    p.add_argument("--whisper-model", default=str(DEFAULT_WHISPER_MODEL))
    p.add_argument("--whisper-chunk-seconds", type=int, default=30)
    p.add_argument("--whisper-chunk-overlap", type=float, default=3.0)
    p.add_argument("--disable-auto-gapfill", action="store_true",
                   help="Do not merge high-confidence missing cues supported by both Parakeet no-VAD and Whisper")
    p.add_argument("--stream-threshold", type=int, default=120,
                   help="Parakeet V3 full-attention long-form cap in seconds; default 120 to limit peak memory")
    p.add_argument("--sample-count", type=int, default=20)
    p.add_argument("--max-clips", type=int, default=100)
    p.add_argument("--rumble-full-coverage-seconds", type=float, default=60.0)
    p.add_argument("--rumble-full-coverage-overlap", type=float, default=3.0)
    p.add_argument("--rumble-sampling-mode", choices=["adaptive", "legacy", "full"], default="adaptive",
                   help="Rumble default adaptive risk sampling; use full for old exhaustive pass")
    p.add_argument("--rumble-vad-model", default=r"C:\ASR\crispasr-vulkan\models\ggml-silero-v6.2.0.bin")
    p.add_argument("--rumble-low-risk-stratum-seconds", type=float, default=300.0)
    p.add_argument("--rumble-low-risk-window-seconds", type=float, default=25.0)
    p.add_argument("--no-rumble", action="store_true", help="Disable Rumble verification")
    p.add_argument("--translation-target", default="zh-hans")
    p.add_argument("--translation-context-cues", type=int, default=2)
    p.add_argument("--translation-timeout", type=float, default=180.0)
    p.add_argument("--translation-retries", type=int, default=3)
    p.add_argument("--llama-context-size", type=int, default=8192)
    p.add_argument("--llama-gpu-layers", type=int, default=99)
    p.add_argument("--no-translation", action="store_true")
    p.add_argument("--repaired-translation-only", action="store_true",
                   help="Translate an existing evidence-gated repaired English SRT; do not run ASR or QA")
    p.add_argument("--repaired-srt", default=None,
                   help="Existing repaired English SRT required by --repaired-translation-only")
    p.add_argument("--repaired-translation-outdir", default=None,
                   help="Output directory for repaired Chinese/bilingual SRTs; defaults beside --repaired-srt")
    p.add_argument("--keep-intermediate-audio", action="store_true",
                   help="Keep extracted WAVs for diagnosis; they can be large for long recordings")
    p.add_argument("--dry-run", action="store_true", help="Validate paths and print planned commands without running them")
    p.add_argument("--no-resume", action="store_true",
                   help="Start a fresh run instead of automatically resuming the latest incomplete V2.12 run")
    return p.parse_args()


def main() -> int:
    global _ACTIVE_TIMING_MANIFEST, _ACTIVE_TIMING_MANIFEST_PATH
    workflow_session_started = time.monotonic()
    invocation_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    args = parse_args()
    media = Path(args.media).expanduser().resolve()
    if not media.is_file():
        say(f"ERROR: Media file does not exist: {media}")
        return 2

    crispasr_home = Path(args.crispasr_home).expanduser().resolve()
    crispasr_exe = Path(args.crispasr_exe).expanduser().resolve() if args.crispasr_exe else crispasr_home / "crispasr.exe"
    model = Path(args.parakeet_model).expanduser().resolve() if args.parakeet_model else crispasr_home / "models" / "parakeet-tdt-0.6b-v3-q8_0.gguf"
    whisper_model = Path(args.whisper_model).expanduser().resolve()
    vad_model = Path(args.vad_model).expanduser().resolve() if args.vad_model else crispasr_home / "models" / "ggml-silero-v6.2.0.bin"
    rumble_model = Path(args.rumble_model).expanduser().resolve() if args.rumble_model else crispasr_home / "models" / "rumble-2-flash-q4_k.gguf"
    translation_model = Path(args.translation_model).expanduser().resolve() if args.translation_model else crispasr_home / "models" / "plamo-3-translate-0.8b-Q4_K_M.gguf"
    llama_exe = Path(args.llama_exe).expanduser().resolve()

    if args.repaired_translation_only:
        if not args.repaired_srt:
            say("ERROR: --repaired-translation-only requires --repaired-srt <path>.")
            return 2
        repaired_input = Path(args.repaired_srt).expanduser().resolve()
        if not repaired_input.is_file() or repaired_input.stat().st_size < 20:
            say(f"ERROR: Repaired English SRT does not exist or is empty: {repaired_input}")
            return 2
        if not args.no_translation:
            missing_translation_files = [p for p in (llama_exe, translation_model) if not p.is_file()]
            if missing_translation_files:
                for missing_path in missing_translation_files:
                    say(f"ERROR: Required PLaMo translation file is missing: {missing_path}")
                return 2
        repaired_output_root = (Path(args.repaired_translation_outdir).expanduser().resolve()
                                if args.repaired_translation_outdir else repaired_input.parent)
        seed_dirs: list[Path] = [repaired_input.parent]
        for base in (repaired_input.parent, repaired_input.parent.parent, repaired_input.parent.parent.parent):
            if base.is_dir():
                seed_dirs.extend(p for p in base.glob("qa_runs*/run_v212_resume") if p.is_dir())
                seed_dirs.extend(p for p in base.glob("run_*") if p.is_dir())
        deduped: list[Path] = []
        seen: set[str] = set()
        for folder in seed_dirs:
            key = str(folder.resolve())
            if key not in seen:
                seen.add(key)
                deduped.append(folder)
        try:
            result = run_repaired_bilingual_translation(
                media_path=media,
                repaired_srt=repaired_input,
                output_root=repaired_output_root,
                llama_exe=llama_exe,
                translation_model=translation_model,
                target_lang="zh-hans",
                context_cues=max(0, args.translation_context_cues),
                llama_context_size=max(2048, args.llama_context_size),
                llama_gpu_layers=max(0, args.llama_gpu_layers),
                seed_dirs=deduped,
                translation_enabled=not args.no_translation,
                request_timeout=max(10.0, args.translation_timeout),
                max_retries=max(1, args.translation_retries),
            )
            say("V2.13.0 修复字幕翻译专用模式完成：")
            say(f"英文修复版：{result.get('repaired_srt', '')}")
            if result.get("status") == "completed":
                say(f"中文修复版：{result.get('chinese_srt', '')}")
                say(f"中英双语修复版（中文在上）：{result.get('bilingual_srt', '')}")
                say(f"翻译检查报告：{result.get('translation_report', '')}")
                return 0
            if result.get("status") == "translation_disabled_by_user":
                say("本次通过 --no-translation 关闭了中文/双语翻译。")
                return 0
            say(f"INCOMPLETE: 中文翻译仍有条目未通过质量检查；检查点已保存。重复同一命令可继续补译。报告：{result.get('translation_report', '')}")
            return 5
        except Exception as exc:
            say(f"修复版字幕翻译失败：{type(exc).__name__}: {exc}")
            say("检查点已尽可能保留；请检查模型与翻译日志后重复同一条命令。")
            return 4

    qa_script = Path(args.qa_script).expanduser().resolve()
    ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
    ffprobe = args.ffprobe or shutil.which("ffprobe")

    required = [
        ("CrispASR executable", crispasr_exe),
        ("Parakeet V3 model", model),
        ("Silero VAD model", vad_model),
        ("Rumble-2-Flash model", rumble_model),
        ("PLaMo translation model", translation_model),
        ("llama.cpp executable", llama_exe),
        ("Workbench QA script", qa_script),
        ("Repaired bilingual translation helper", Path(__file__).resolve().parent / "asr_v212_repaired_bilingual.py"),
    ]
    if args.whisper_rescue:
        required.append(("Whisper Large-v3 Turbo rescue model", whisper_model))
    missing = [f"{label}: {path}" for label, path in required if not path.is_file()]
    if missing:
        say("ERROR: Required file(s) are missing:")
        for item in missing:
            say(f"  - {item}")
        return 2
    if not ffmpeg:
        say("ERROR: ffmpeg was not found on PATH. Install FFmpeg or pass --ffmpeg.")
        return 2
    if not ffprobe:
        say("ERROR: ffprobe was not found on PATH. Install FFmpeg or pass --ffprobe.")
        return 2
    if args.stream_threshold < 30:
        say("ERROR: --stream-threshold must be at least 30 seconds.")
        return 2
    if args.whisper_chunk_seconds < 5 or args.whisper_chunk_seconds > 120:
        say("ERROR: --whisper-chunk-seconds must be between 5 and 120 seconds.")
        return 2
    if args.whisper_chunk_overlap < 0 or args.whisper_chunk_overlap >= args.whisper_chunk_seconds:
        say("ERROR: --whisper-chunk-overlap must be >= 0 and shorter than chunk size.")
        return 2

    try:
        media_info = probe_media(media, ffprobe, args.audio_stream_index)
    except Exception as exc:
        say(f"ERROR while probing media: {type(exc).__name__}: {exc}")
        return 2

    stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    # Windows native ASR binaries may still fail on traditional MAX_PATH paths.
    original_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", media.stem).strip("._-") or "media"
    stem_hash = hashlib.sha1(media.stem.encode("utf-8", errors="replace")).hexdigest()[:8]
    safe_stem = f"{original_stem[:36].rstrip('._-') or 'media'}_{stem_hash}"
    run_parent = crispasr_home / "output" / f"{safe_stem}-parakeet-en"
    resume_config = build_resume_config(args, media, crispasr_exe, model, vad_model, whisper_model,
                                        rumble_model, translation_model, llama_exe, qa_script, ffmpeg, ffprobe)
    resume_key = resume_signature(resume_config)
    resumed = None if args.no_resume else find_incomplete_run(run_parent, resume_key, resume_config)
    previous_manifest: dict[str, Any] = {}
    if resumed:
        output_root, previous_manifest = resumed
        say(f"V2.12 自动续跑：发现未完成任务，继续使用目录：{output_root}")
        say(f"上次状态：{previous_manifest.get('status', 'unknown')}")
    else:
        output_root = run_parent / stamp
        if args.no_resume:
            say("V2.12 自动续跑已通过 --no-resume 关闭；本次创建全新任务目录。")
        else:
            say("V2.12 未找到配置完全匹配的未完成任务；创建新任务目录。")
    stable_run_id = output_root.name
    work_dir = output_root / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    wav_path = work_dir / f"{safe_stem}_16k_mono.wav"
    output_base = output_root / f"{safe_stem}_parakeet_en_vad"
    srt_path = Path(str(output_base) + ".srt")
    json_path = Path(str(output_base) + ".json")
    no_vad_base = output_root / f"{safe_stem}_parakeet_en_no_vad"
    no_vad_srt = Path(str(no_vad_base) + ".srt")
    no_vad_json = Path(str(no_vad_base) + ".json")
    whisper_base = output_root / f"{safe_stem}_whisper_en"
    whisper_srt = Path(str(whisper_base) + ".srt")
    whisper_json = Path(str(whisper_base) + ".json")
    manifest_path = output_root / "english_workflow_manifest.json"
    generated_paths = {
        "output_root": output_root,
        "intermediate_wav": wav_path,
        "parakeet_srt": srt_path,
        "parakeet_json": json_path,
    }
    longest_generated_path = max(len(str(p)) for p in generated_paths.values())
    say(f"Filesystem-safe output label: {safe_stem}")
    say(f"Longest generated path: {longest_generated_path} characters (short-path guard target: under 240)")
    if longest_generated_path >= 240:
        say("WARNING: Generated output path is still unusually long; consider a shorter --crispasr-home path.")

    if resumed:
        manifest: dict[str, Any] = previous_manifest
        manifest.update({
            "workflow": "English ASR Workflow 2.13.0 / adaptive Rumble + one-pass final translation + resumable stages + opt-in rescue",
            "workflow_version": "2.12",
            "status": "resuming",
            "last_resumed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "resume_count": int(manifest.get("resume_count", 0)) + 1,
            "resume_signature": resume_key,
            "resume_config": resume_config,
            "media": str(media),
            "original_media_filename": media.name,
            "filesystem_safe_stem": safe_stem,
            "media_info": media_info,
            "crispasr_exe": str(crispasr_exe),
            "parakeet_model": str(model),
            "vad_model": str(vad_model),
            "audio_stream_index": args.audio_stream_index,
            "no_vad_rescue_enabled": args.no_vad_rescue,
            "channel_rescue_enabled": args.channel_rescue,
            "focus_rescue_enabled": args.focus_rescue,
            "phone_enhance_rescue_enabled": args.phone_enhance_rescue,
            "whisper_rescue_enabled": args.whisper_rescue,
            "focus_ranges_csv": str(Path(args.focus_ranges_csv).expanduser().resolve()),
            "whisper_model": str(whisper_model) if args.whisper_rescue else None,
            "gpu_backend": args.gpu_backend,
            "parakeet_stream_threshold_seconds": args.stream_threshold,
            "initial_srt": str(srt_path),
            "initial_json": str(json_path),
            "output_directory": str(output_root),
        })
        manifest.setdefault("steps", {})
    else:
        manifest = {
            "workflow": "English ASR Workflow 2.13.0 / adaptive Rumble + one-pass final translation + resumable stages + opt-in rescue",
            "workflow_version": "2.12",
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "status": "preflight",
            "resume_count": 0,
            "resume_signature": resume_key,
            "resume_config": resume_config,
            "media": str(media),
            "original_media_filename": media.name,
            "filesystem_safe_stem": safe_stem,
            "media_info": media_info,
            "crispasr_exe": str(crispasr_exe),
            "parakeet_model": str(model),
            "vad_model": str(vad_model),
            "audio_stream_index": args.audio_stream_index,
            "no_vad_rescue_enabled": args.no_vad_rescue,
            "channel_rescue_enabled": args.channel_rescue,
            "focus_rescue_enabled": args.focus_rescue,
            "phone_enhance_rescue_enabled": args.phone_enhance_rescue,
            "whisper_rescue_enabled": args.whisper_rescue,
            "focus_ranges_csv": str(Path(args.focus_ranges_csv).expanduser().resolve()),
            "whisper_model": str(whisper_model) if args.whisper_rescue else None,
            "gpu_backend": args.gpu_backend,
            "parakeet_stream_threshold_seconds": args.stream_threshold,
            "initial_srt": str(srt_path),
            "initial_json": str(json_path),
            "output_directory": str(output_root),
            "steps": {},
            "process_timings": [],
            "timing_invocations": [],
        }
    manifest.setdefault("process_timings", [])
    manifest.setdefault("timing_invocations", [])
    _ACTIVE_TIMING_MANIFEST = manifest
    _ACTIVE_TIMING_MANIFEST_PATH = manifest_path
    write_manifest(manifest_path, manifest)

    parakeet_flush_status = parakeet_live_output_status(crispasr_exe)
    if parakeet_flush_status == "supported":
        say("[Parakeet 实时字幕] 已启用 --flush-after 1：VAD 语音片段完成后立即输出 SRT。")
    else:
        say("[Parakeet 实时字幕] 当前 crispasr.exe --help 未声明 --flush-after；本次不会传入未知参数。")
        say("[Parakeet 实时字幕] 若 CMD 仍只在识别结束后出现字幕，需要换用包含 --flush-after 的 CrispASR 构建；-pp 仅是进度提示，不等于字幕流。")

    wav_duration = None
    if args.dry_run:
        say("Preflight checks passed.")
        say(f"Media: {media}")
        say(f"Duration: {media_info['duration_seconds']:.2f} s")
        say(f"Output directory: {output_root}")
        say(f"Selected audio stream: {args.audio_stream_index} of {media_info['audio_stream_count']}")
        say(f"Source channels: {media_info['channels']} ({media_info.get('channel_layout') or 'layout unknown'})")
        say("Would extract the selected audio stream to 16 kHz mono PCM WAV if no valid primary transcript exists.")
        say(f"Parakeet VAD-OFF rescue: {args.no_vad_rescue}")
        say(f"Focused hard-case rescans: {args.focus_rescue}")
        say(f"Telephone-band / dynamic-normalization rescue: {args.phone_enhance_rescue}")
        say(f"Separate left/right channel rescue: {args.channel_rescue}")
        say(f"Independent Whisper rescue: {args.whisper_rescue}")
        say(f"Automatic resume: {not args.no_resume}")
        say(f"Rumble consensus repair after QA: {not args.no_rumble_auto_repair}")
        vad_cmd = build_parakeet_command(crispasr_exe, model, wav_path, output_base,
                                         args.gpu_backend, vad_model, use_vad=True)
        say("Parakeet primary command (VAD ON):")
        say(subprocess.list2cmdline(vad_cmd) if os.name == "nt" else " ".join(vad_cmd))
        if args.no_vad_rescue:
            no_vad_cmd = build_parakeet_command(crispasr_exe, model, wav_path, no_vad_base,
                                                args.gpu_backend, vad_model, use_vad=False)
            say("Parakeet rescue command (VAD OFF):")
            say(subprocess.list2cmdline(no_vad_cmd) if os.name == "nt" else " ".join(no_vad_cmd))
        if args.channel_rescue:
            say("Channel rescue: enabled; separate left/right Parakeet passes will run when source has 2+ channels.")
        if args.whisper_rescue:
            whisper_cmd = build_whisper_command(crispasr_exe, whisper_model, wav_path,
                                                output_root / f"{safe_stem}_whisper_en", args.gpu_backend,
                                                args.whisper_chunk_seconds, args.whisper_chunk_overlap)
            say("Whisper rescue command (enabled):")
            say(subprocess.list2cmdline(whisper_cmd) if os.name == "nt" else " ".join(whisper_cmd))
        say(f"After ASR comparison, Workbench QA will run with Rumble sampling mode: {args.rumble_sampling_mode}.")
        manifest["status"] = "dry_run_complete"
        manifest["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        write_manifest(manifest_path, manifest)
        return 0

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["CRISPASR_PARAKEET_STREAM_THRESHOLD"] = str(args.stream_threshold)
    env["CRISPASR_PARAKEET_LONGFORM"] = "1"
    env["CRISPASR_PARAKEET_INTERNAL_CHUNKING"] = "1"
    env["CRISPASR_GAP_FILL"] = "1"

    say("============================================================")
    say("STAGE 1 - Parakeet V3 primary English transcription (VAD ON)")
    say("============================================================")
    say(f"Input: {media}")
    say(f"Duration: {media_info['duration_seconds']:.2f} s")
    say(f"Audio streams: {media_info['audio_stream_count']}; selected stream: {args.audio_stream_index}")
    say(f"Selected stream channels: {media_info['channels']} ({media_info.get('channel_layout') or 'layout unknown'})")
    if media_info['audio_stream_count'] > 1:
        say("NOTE: Multiple audio streams found. Only the selected stream is processed; use --audio-stream-index to choose another.")
    if media_info['channels'] >= 2 and args.channel_rescue:
        say("Stereo/multichannel audio detected: separate left/right rescue is enabled by explicit request.")
    say("The VAD transcript is the primary baseline. Additional rescue passes are disabled unless explicitly requested.")
    say(f"Output: {output_root}")

    # If the initial Parakeet SRT/JSON survived a previous interruption and validates,
    # do not extract the whole WAV or repeat the model pass.
    quality: dict[str, Any] | None = None
    primary_valid = False
    if srt_path.is_file() and json_path.is_file():
        try:
            quality = validate_srt_and_json(srt_path, json_path, media_info["duration_seconds"])
            primary_valid = True
            say("V2.12 checkpoint: existing Parakeet VAD SRT/JSON passed validation; primary ASR will be skipped.")
            set_step(manifest, manifest_path, "parakeet_primary", "completed", reused=True, quality=quality)
        except Exception as existing_exc:
            say(f"Existing Parakeet output is incomplete/invalid and will be regenerated: {existing_exc}")

    def _optional_asr_valid(opt_srt: Path, opt_json: Path) -> bool:
        try:
            validate_srt_and_json(opt_srt, opt_json, media_info["duration_seconds"])
            return True
        except Exception:
            return False

    no_vad_already_valid = _optional_asr_valid(no_vad_srt, no_vad_json) if args.no_vad_rescue else False
    whisper_already_valid = _optional_asr_valid(whisper_srt, whisper_json) if args.whisper_rescue else False
    phone_base = output_root / f"{safe_stem}_parakeet_telephone_band"
    phone_srt = Path(str(phone_base) + ".srt")
    phone_json = Path(str(phone_base) + ".json")
    phone_already_valid = _optional_asr_valid(phone_srt, phone_json) if args.phone_enhance_rescue else False
    needs_main_wav = (
        (not primary_valid)
        or (args.no_vad_rescue and not no_vad_already_valid)
        or (args.whisper_rescue and not whisper_already_valid)
    )

    if needs_main_wav:
        wav_valid = False
        if wav_path.is_file() and wav_path.stat().st_size > 1000:
            try:
                wav_duration = probe_wav_duration(wav_path, ffprobe)
                duration_tolerance = max(3.0, media_info["duration_seconds"] * 0.01)
                wav_valid = wav_duration > 0 and abs(wav_duration - media_info["duration_seconds"]) <= duration_tolerance
                if wav_valid:
                    say(f"V2.12 checkpoint: reuse extracted WAV ({wav_path.stat().st_size:,} bytes; {wav_duration:.2f}s).")
                else:
                    say(f"Existing WAV checkpoint is incomplete ({wav_duration:.2f}s vs source {media_info['duration_seconds']:.2f}s); re-extracting it.")
            except Exception:
                wav_valid = False
        if not wav_valid:
            extract_cmd = [
                ffmpeg, "-hide_banner", "-y", "-i", str(media), "-map", f"0:a:{args.audio_stream_index}", "-vn",
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path),
            ]
            manifest["status"] = "extracting_audio"
            set_step(manifest, manifest_path, "audio_extraction", "running", output=str(wav_path))
            rc = stream_process(
                extract_cmd, cwd=output_root, env=env,
                log_path=output_root / "ffmpeg_extract.log", label="Audio extraction",
            )
            if rc != 0 or not wav_path.is_file() or wav_path.stat().st_size < 1000:
                manifest["status"] = "audio_extraction_failed"
                manifest["ffmpeg_exit_code"] = rc
                set_step(manifest, manifest_path, "audio_extraction", "failed", exit_code=rc)
                say("ERROR: Audio extraction failed; QA/Rumble has not been started.")
                return rc or 2
            try:
                wav_duration = probe_wav_duration(wav_path, ffprobe)
            except Exception as exc:
                manifest["status"] = "wav_validation_failed"
                manifest["error"] = str(exc)
                set_step(manifest, manifest_path, "audio_extraction", "failed", error=str(exc))
                say(f"ERROR: Extracted WAV validation failed: {exc}")
                return 2
            duration_delta = abs(wav_duration - media_info["duration_seconds"])
            if duration_delta > max(3.0, media_info["duration_seconds"] * 0.01):
                say(
                    f"WARNING: Extracted WAV duration ({wav_duration:.2f}s) differs from "
                    f"the source audio duration ({media_info['duration_seconds']:.2f}s) by {duration_delta:.2f}s."
                )
            manifest["extracted_wav_duration_seconds"] = wav_duration
            manifest["extracted_wav_bytes"] = wav_path.stat().st_size
            set_step(manifest, manifest_path, "audio_extraction", "completed",
                     duration_seconds=wav_duration, bytes=wav_path.stat().st_size)
        else:
            set_step(manifest, manifest_path, "audio_extraction", "completed", reused=True,
                     duration_seconds=wav_duration, bytes=wav_path.stat().st_size)
    else:
        say("V2.12 checkpoint: no primary WAV is needed; the validated transcript is sufficient for the remaining QA stages.")
        set_step(manifest, manifest_path, "audio_extraction", "skipped", reason="valid Parakeet output already exists and no selected rescue pass needs the WAV")

    if not primary_valid:
        asr_cmd = build_parakeet_command(
            crispasr_exe, model, wav_path, output_base,
            args.gpu_backend, vad_model, use_vad=True,
        )
        manifest["status"] = "parakeet_transcribing"
        manifest["parakeet_command"] = asr_cmd
        set_step(manifest, manifest_path, "parakeet_primary", "running", command=asr_cmd)
        rc = stream_process(
            asr_cmd, cwd=crispasr_home, env=env,
            log_path=output_root / "parakeet_initial_asr.log", label="Parakeet V3 ASR",
        )
        manifest["parakeet_exit_code"] = rc
        if rc != 0:
            manifest["status"] = "parakeet_failed"
            set_step(manifest, manifest_path, "parakeet_primary", "failed", exit_code=rc)
            say("ERROR: Parakeet initial transcription failed; QA/Rumble has NOT been started.")
            say(f"Keep the extracted WAV for diagnosis: {wav_path}")
            return rc
        try:
            quality = validate_srt_and_json(srt_path, json_path, media_info["duration_seconds"])
        except Exception as exc:
            manifest["status"] = "parakeet_output_validation_failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            set_step(manifest, manifest_path, "parakeet_primary", "failed", error=str(exc))
            say(f"ERROR: Parakeet output validation failed: {exc}")
            say("QA/Rumble has NOT been started. The original files and logs were retained.")
            return 2
        primary_valid = True
        manifest["initial_asr_completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        set_step(manifest, manifest_path, "parakeet_primary", "completed", reused=False, quality=quality)
    else:
        # A previous run reached a validated primary output; retain its quality metrics.
        if quality is None:
            quality = manifest.get("initial_asr_quality") or {}

    if not quality:
        quality = validate_srt_and_json(srt_path, json_path, media_info["duration_seconds"])
    manifest["initial_asr_quality"] = quality
    manifest["status"] = "initial_asr_complete"
    manifest["initial_asr_completed_at"] = manifest.get("initial_asr_completed_at") or datetime.now().astimezone().isoformat(timespec="seconds")
    write_manifest(manifest_path, manifest)
    say("\nSTAGE 1 COMPLETE - Parakeet SRT/JSON generated and validated.")
    say(f"Primary English SRT (VAD ON): {srt_path}")
    say(f"SRT cues: {quality['srt_cue_count']}; JSON segments: {quality['json_segment_count']}")

    # Rescue pass 1: same audio, same Parakeet model, but with VAD disabled.
    # This reveals speech that the VAD stage may have discarded.
    rescue_candidates: list[tuple[str, Path]] = []
    rescue_status: dict[str, Any] = {"no_vad": "disabled_by_default", "channels": {},
                                     "phone_enhanced": "disabled_by_default",
                                     "whisper": "disabled_by_default",
                                     "focus_batch": {"status": "disabled_by_default", "ranges": [], "passes": {}}}
    # Focused hard-case rescans run on BOTH the unfiltered source audio and a
    # separate telephone-band view. The raw source is the reference candidate;
    # filtering must never be the only focused pass because it can remove weak
    # consonants or breathy speech.
    try:
        focus_ranges = (load_focus_ranges(Path(args.focus_ranges_csv).expanduser().resolve(), media.name, media_info["duration_seconds"])
                        if args.focus_rescue else [])
        if focus_ranges:
            say("\nSTAGE 1B0 - V2.8 adaptive focused telephone / short-word re-listening")
            say(f"Found {len(focus_ranges)} merged hard-case windows for {media.name}; raw audio remains the reference, with normalized, phone-filtered and pitch-preserving slow candidates tested separately.")
            focus_status = {"ranges": focus_ranges, "passes": {}, "policy": "all paths remain independent candidates; none overwrites the raw source"}
            focus_passes: list[tuple[str, bool, int | None, float, bool]] = [
                ("raw", False, None, 1.00, False),
                ("phone_filtered", True, None, 1.00, False),
                ("raw_normalized", False, None, 1.00, True),
                ("raw_slow_90", False, None, 0.90, False),
                ("raw_slow_85", False, None, 0.85, False),
            ]
            if int(media_info.get("channels", 1)) >= 2:
                # Keep independent raw-channel candidates: downmixing can mask a quiet caller.
                focus_passes.extend([
                    ("left_raw", False, 0, 1.00, False),
                    ("right_raw", False, 1, 1.00, False),
                ])
            for focus_mode, phone_processing, channel_index, playback_rate, normalization_only in focus_passes:
                mode_dir = work_dir / f"focus_batch_{focus_mode}"
                focus_batch, focus_mapping, focus_error = make_focus_batch(
                    media, args.audio_stream_index, focus_ranges, ffmpeg, mode_dir,
                    phone_processing=phone_processing, channel_index=channel_index,
                    normalization_only=normalization_only, playback_rate=playback_rate,
                )
                if not focus_batch or not focus_mapping:
                    focus_status["passes"][focus_mode] = {"status": "extract_failed", "error": focus_error}
                    say(f"WARNING: Focus {focus_mode} audio preparation failed: {focus_error}")
                    continue

                pass_status: dict[str, Any] = {"status": "running", "batch_wav": str(focus_batch),
                                               "phone_processing": phone_processing,
                                               "normalization_only": normalization_only,
                                               "playback_rate": playback_rate,
                                               "channel_index": channel_index,
                                               "range_padding_seconds": [x.get("padding_seconds", 1.5) for x in focus_ranges],
                                               "mapped_source_ranges": focus_mapping}
                focus_p_base = output_root / f"{safe_stem}_parakeet_focus_{focus_mode}"
                focus_p_local = Path(str(focus_p_base) + ".srt")
                focus_p_mapped = output_root / f"{safe_stem}_parakeet_focus_{focus_mode}_mapped.srt"
                focus_p_rc = 0
                if focus_p_mapped.is_file() and focus_p_mapped.stat().st_size > 20 and parse_srt_cues(focus_p_mapped):
                    focus_p_count = len(parse_srt_cues(focus_p_mapped))
                    say(f"V2.12 checkpoint: reuse focused Parakeet {focus_mode} result ({focus_p_count} mapped cues).")
                else:
                    focus_p_cmd = build_parakeet_command(
                        crispasr_exe, model, focus_batch, focus_p_base,
                        args.gpu_backend, vad_model, use_vad=False,
                    )
                    focus_p_rc = stream_process(
                        focus_p_cmd, cwd=crispasr_home, env=env,
                        log_path=output_root / f"parakeet_focus_{focus_mode}.log",
                        label=f"Parakeet focused {focus_mode} telephone-window rescue",
                    )
                    focus_p_count = map_focus_srt(focus_p_local, focus_mapping, focus_p_mapped) if focus_p_rc == 0 and focus_p_local.is_file() else 0
                if focus_p_count:
                    rescue_candidates.append((f"parakeet_focus_{focus_mode}", focus_p_mapped))
                pass_status.update({
                    "parakeet_exit_code": focus_p_rc,
                    "parakeet_mapped_cues": focus_p_count,
                    "parakeet_local_srt": str(focus_p_local),
                    "parakeet_mapped_srt": str(focus_p_mapped),
                    "parakeet_local_cues": len(parse_srt_cues(focus_p_local)) if focus_p_local.is_file() else 0,
                })

                if args.whisper_rescue:
                    focus_w_base = output_root / f"{safe_stem}_whisper_focus_{focus_mode}"
                    focus_w_local = Path(str(focus_w_base) + ".srt")
                    focus_w_mapped = output_root / f"{safe_stem}_whisper_focus_{focus_mode}_mapped.srt"
                    focus_w_rc = 0
                    if focus_w_mapped.is_file() and focus_w_mapped.stat().st_size > 20 and parse_srt_cues(focus_w_mapped):
                        focus_w_count = len(parse_srt_cues(focus_w_mapped))
                        say(f"V2.12 checkpoint: reuse focused Whisper {focus_mode} result ({focus_w_count} mapped cues).")
                    else:
                        focus_w_cmd = build_whisper_command(
                            crispasr_exe, whisper_model, focus_batch, focus_w_base,
                            args.gpu_backend, 20, 2.0,
                        )
                        focus_w_rc = stream_process(
                            focus_w_cmd, cwd=crispasr_home, env=env,
                            log_path=output_root / f"whisper_focus_{focus_mode}.log",
                            label=f"Whisper focused {focus_mode} telephone-window rescue",
                        )
                        focus_w_count = map_focus_srt(focus_w_local, focus_mapping, focus_w_mapped) if focus_w_rc == 0 and focus_w_local.is_file() else 0
                    if focus_w_count:
                        rescue_candidates.append((f"whisper_focus_{focus_mode}", focus_w_mapped))
                    pass_status.update({
                        "whisper_exit_code": focus_w_rc,
                        "whisper_mapped_cues": focus_w_count,
                        "whisper_local_srt": str(focus_w_local),
                        "whisper_mapped_srt": str(focus_w_mapped),
                        "whisper_local_cues": len(parse_srt_cues(focus_w_local)) if focus_w_local.is_file() else 0,
                    })

                pass_status["status"] = "completed" if pass_status.get("parakeet_exit_code") == 0 else "partial"
                focus_status["passes"][focus_mode] = pass_status
                # Persist after every focused window mode; a restart can reuse its mapped SRT.
                (output_root / "V28_FOCUS_RESCAN_STATUS.json").write_text(
                    json.dumps(focus_status, ensure_ascii=False, indent=2), encoding="utf-8")
                manifest.setdefault("rescue_status", {})["focus_batch"] = focus_status
                set_step(manifest, manifest_path, f"rescue_focus_{focus_mode}", "completed" if pass_status["status"] == "completed" else "partial",
                         mapped_srt=str(focus_p_mapped), mapped_cues=focus_p_count)
                say(f"Focused {focus_mode} rescan: Parakeet cues {pass_status.get('parakeet_mapped_cues', 0)}; Whisper cues {pass_status.get('whisper_mapped_cues', 0)}.")
                if not args.keep_intermediate_audio:
                    focus_batch.unlink(missing_ok=True)
                    shutil.rmtree(mode_dir, ignore_errors=True)

            rescue_status["focus_batch"] = focus_status
            focus_status_path = output_root / "V28_FOCUS_RESCAN_STATUS.json"
            focus_status_path.write_text(json.dumps(focus_status, ensure_ascii=False, indent=2), encoding="utf-8")
            focus_summary_path = output_root / "V28_FOCUS_PATH_SUMMARY.txt"
            summary_lines = ["English ASR V2.8 - focused path summary", "=" * 64,
                             "Different audio paths are independent hypotheses, not accuracy rankings.",
                             "Raw audio is retained as the reference; normalized/filtered/slow paths never replace it.", ""]
            for focus in focus_ranges:
                summary_lines.append("Window {:.3f}-{:.3f}s | padding {:.2f}s | tags: {}".format(
                    focus["start"], focus["end"], focus.get("padding_seconds", 1.5), focus.get("tag", "focus")))
                for source_window in focus.get("source_ranges", []):
                    summary_lines.append("  source test: {:.3f}-{:.3f}s | {}".format(
                        source_window.get("start", 0), source_window.get("end", 0), source_window.get("tag", "focus")))
            summary_lines.append("")
            for mode, result in focus_status.get("passes", {}).items():
                summary_lines.append("{}: status={} | speed={} | Parakeet cues={} | Whisper cues={}".format(
                    mode, result.get("status", "?"), result.get("playback_rate", 1.0),
                    result.get("parakeet_mapped_cues", 0), result.get("whisper_mapped_cues", 0)))
            focus_summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8-sig")
            say(f"Focus rescan status: {focus_status_path}")
            say(f"V2.8 focus path summary: {focus_summary_path}")
        elif not args.focus_rescue:
            say("Focused hard-case rescans are disabled by default; add --focus-rescue to enable them.")
        else:
            say("No preconfigured hard-case windows match this filename; no focused rescans will run.")
    except Exception as focus_exc:
        rescue_status["focus_batch"] = {"status": "failed", "error": f"{type(focus_exc).__name__}: {focus_exc}"}
        say(f"WARNING: Focused re-scan could not run; continuing with full-media ASR: {focus_exc}")

    if args.no_vad_rescue:
        try:
            no_vad_quality = validate_srt_and_json(no_vad_srt, no_vad_json, media_info["duration_seconds"])
            rescue_candidates.append(("parakeet_no_vad", no_vad_srt))
            rescue_status["no_vad"] = {"status": "completed", "quality": no_vad_quality, "reused": True}
            set_step(manifest, manifest_path, "rescue_no_vad", "completed", reused=True)
            say(f"V2.12 checkpoint: reuse completed VAD-OFF transcript: {no_vad_srt}")
        except Exception:
            say("\n============================================================")
            say("STAGE 1B - Parakeet rescue transcription (VAD OFF)")
            say("============================================================")
            no_vad_cmd = build_parakeet_command(
                crispasr_exe, model, wav_path, no_vad_base,
                args.gpu_backend, vad_model, use_vad=False,
            )
            manifest["no_vad_rescue_command"] = no_vad_cmd
            manifest["status"] = "parakeet_no_vad_rescue_running"
            set_step(manifest, manifest_path, "rescue_no_vad", "running", command=no_vad_cmd)
            rescue_rc = stream_process(
                no_vad_cmd, cwd=crispasr_home, env=env,
                log_path=output_root / "parakeet_no_vad_rescue.log", label="Parakeet VAD-OFF rescue",
            )
            if rescue_rc == 0:
                try:
                    no_vad_quality = validate_srt_and_json(no_vad_srt, no_vad_json, media_info["duration_seconds"])
                    rescue_candidates.append(("parakeet_no_vad", no_vad_srt))
                    rescue_status["no_vad"] = {"status": "completed", "quality": no_vad_quality}
                    set_step(manifest, manifest_path, "rescue_no_vad", "completed", reused=False, quality=no_vad_quality)
                    say(f"VAD-OFF transcript created: {no_vad_srt}")
                except Exception as exc:
                    rescue_status["no_vad"] = {"status": "invalid_output", "error": str(exc)}
                    set_step(manifest, manifest_path, "rescue_no_vad", "failed", error=str(exc))
                    say(f"WARNING: VAD-OFF rescue output was not valid; continuing with primary transcript. {exc}")
            else:
                rescue_status["no_vad"] = {"status": "failed", "exit_code": rescue_rc}
                set_step(manifest, manifest_path, "rescue_no_vad", "failed", exit_code=rescue_rc)
                say("WARNING: VAD-OFF rescue failed; continuing with primary transcript and Rumble QA.")
    else:
        say("Parakeet VAD-OFF rescue skipped (default).")
        set_step(manifest, manifest_path, "rescue_no_vad", "skipped", reason="not explicitly requested")

    # Telephone-band / gentle loudness-normalized alternative. This is only a
    # candidate transcript; it never replaces the original audio baseline alone.
    if args.phone_enhance_rescue:
        try:
            phone_quality = validate_srt_and_json(phone_srt, phone_json, media_info["duration_seconds"])
            rescue_candidates.append(("parakeet_phone_band", phone_srt))
            rescue_status["phone_enhanced"] = {"status": "completed", "quality": phone_quality, "reused": True}
            set_step(manifest, manifest_path, "rescue_phone_enhance", "completed", reused=True, quality=phone_quality)
            say(f"V2.12 checkpoint: reuse completed telephone-band transcript: {phone_srt}")
        except Exception:
            say("\\n============================================================")
            say("STAGE 1C0 - Telephone-band and dynamic-normalization rescue")
            say("============================================================")
            phone_wav = work_dir / f"{safe_stem}_telephone_band_16k.wav"
            phone_wav_valid = False
            if phone_wav.is_file() and phone_wav.stat().st_size >= 1000:
                try:
                    phone_duration = probe_wav_duration(phone_wav, ffprobe)
                    phone_wav_valid = phone_duration > 0 and abs(phone_duration - media_info["duration_seconds"]) <= max(3.0, media_info["duration_seconds"] * 0.01)
                except Exception:
                    phone_wav_valid = False
            if phone_wav_valid:
                phone_rc = 0
                say(f"V2.12 checkpoint: reuse telephone-band WAV ({phone_wav.stat().st_size:,} bytes).")
            else:
                phone_extract_cmd = [ffmpeg, "-hide_banner", "-y", "-i", str(media), "-map", f"0:a:{args.audio_stream_index}",
                                     "-vn", "-af", "highpass=f=180,lowpass=f=4200,dynaudnorm=f=100:g=10:p=0.9",
                                     "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(phone_wav)]
                set_step(manifest, manifest_path, "rescue_phone_enhance", "running")
                phone_rc = stream_process(phone_extract_cmd, cwd=output_root, env=env,
                                          log_path=output_root / "ffmpeg_telephone_band.log",
                                          label="Telephone-band audio preparation")
                if phone_rc != 0 or not phone_wav.is_file() or phone_wav.stat().st_size < 1000:
                    say("WARNING: dynaudnorm/filter extraction failed; retrying with conservative band-pass only.")
                    phone_extract_cmd[phone_extract_cmd.index("-af") + 1] = "highpass=f=180,lowpass=f=4200"
                    phone_rc = stream_process(phone_extract_cmd, cwd=output_root, env=env,
                                              log_path=output_root / "ffmpeg_telephone_band_fallback.log",
                                              label="Telephone-band fallback audio preparation")
            if phone_rc == 0 and phone_wav.is_file() and phone_wav.stat().st_size >= 1000:
                phone_cmd = build_parakeet_command(crispasr_exe, model, phone_wav, phone_base,
                                                   args.gpu_backend, vad_model, use_vad=False)
                phone_asr_rc = stream_process(phone_cmd, cwd=crispasr_home, env=env,
                                              log_path=output_root / "parakeet_telephone_band.log",
                                              label="Parakeet telephone-band rescue")
                if phone_asr_rc == 0:
                    try:
                        phone_quality = validate_srt_and_json(phone_srt, phone_json, media_info["duration_seconds"])
                        rescue_candidates.append(("parakeet_phone_band", phone_srt))
                        rescue_status["phone_enhanced"] = {"status": "completed", "quality": phone_quality}
                        set_step(manifest, manifest_path, "rescue_phone_enhance", "completed", reused=False, quality=phone_quality)
                    except Exception as phone_exc:
                        rescue_status["phone_enhanced"] = {"status": "invalid_output", "error": str(phone_exc)}
                        set_step(manifest, manifest_path, "rescue_phone_enhance", "failed", error=str(phone_exc))
                else:
                    rescue_status["phone_enhanced"] = {"status": "asr_failed", "exit_code": phone_asr_rc}
                    set_step(manifest, manifest_path, "rescue_phone_enhance", "failed", exit_code=phone_asr_rc)
                if not args.keep_intermediate_audio:
                    phone_wav.unlink(missing_ok=True)
            else:
                rescue_status["phone_enhanced"] = {"status": "audio_extraction_failed", "exit_code": phone_rc}
                set_step(manifest, manifest_path, "rescue_phone_enhance", "failed", exit_code=phone_rc)
    else:
        say("Telephone-band / dynamic-normalization rescue skipped (default).")
        set_step(manifest, manifest_path, "rescue_phone_enhance", "skipped", reason="not explicitly requested")

    # Automatically inspect stereo phone recordings: separate left/right channel candidates.
    if args.channel_rescue and media_info["channels"] >= 2:
        say("\n============================================================")
        say("STAGE 1C - Separate channel rescue (VAD OFF)")
        say("============================================================")
        for channel_number, channel_label in ((0, "left"), (1, "right")):
            channel_wav = work_dir / f"{safe_stem}_{channel_label}_16k.wav"
            channel_base = output_root / f"{safe_stem}_parakeet_en_{channel_label}"
            channel_srt = Path(str(channel_base) + ".srt")
            channel_json = Path(str(channel_base) + ".json")
            try:
                channel_quality = validate_srt_and_json(channel_srt, channel_json, media_info["duration_seconds"])
                rescue_candidates.append((f"parakeet_{channel_label}_channel", channel_srt))
                rescue_status["channels"][channel_label] = {"status": "completed", "quality": channel_quality, "reused": True}
                set_step(manifest, manifest_path, f"rescue_channel_{channel_label}", "completed", reused=True, quality=channel_quality)
                say(f"V2.12 checkpoint: reuse completed {channel_label}-channel ASR output.")
                continue
            except Exception:
                pass
            set_step(manifest, manifest_path, f"rescue_channel_{channel_label}", "running")
            channel_wav_valid = False
            if channel_wav.is_file() and channel_wav.stat().st_size >= 1000:
                try:
                    channel_duration = probe_wav_duration(channel_wav, ffprobe)
                    channel_wav_valid = channel_duration > 0 and abs(channel_duration - media_info["duration_seconds"]) <= max(3.0, media_info["duration_seconds"] * 0.01)
                except Exception:
                    channel_wav_valid = False
            if channel_wav_valid:
                channel_extract_rc = 0
                say(f"V2.12 checkpoint: reuse extracted {channel_label} channel WAV.")
            else:
                extract_channel_cmd = [
                    ffmpeg, "-hide_banner", "-y", "-i", str(media),
                    "-map", f"0:a:{args.audio_stream_index}",
                    "-af", f"pan=mono|c0=c{channel_number}",
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(channel_wav),
                ]
                channel_extract_rc = stream_process(
                    extract_channel_cmd, cwd=output_root, env=env,
                    log_path=output_root / f"ffmpeg_extract_{channel_label}.log",
                    label=f"Extract {channel_label} channel",
                )
            if channel_extract_rc != 0 or not channel_wav.is_file() or channel_wav.stat().st_size < 1000:
                rescue_status["channels"][channel_label] = {"status": "extract_failed", "exit_code": channel_extract_rc}
                if not args.keep_intermediate_audio:
                    channel_wav.unlink(missing_ok=True)
                continue
            channel_asr_cmd = build_parakeet_command(
                crispasr_exe, model, channel_wav, channel_base,
                args.gpu_backend, vad_model, use_vad=False,
            )
            channel_rc = stream_process(
                channel_asr_cmd, cwd=crispasr_home, env=env,
                log_path=output_root / f"parakeet_{channel_label}_rescue.log",
                label=f"Parakeet {channel_label} channel rescue",
            )
            if channel_rc == 0:
                try:
                    channel_quality = validate_srt_and_json(channel_srt, channel_json, media_info["duration_seconds"])
                    rescue_candidates.append((f"parakeet_{channel_label}_channel", channel_srt))
                    rescue_status["channels"][channel_label] = {"status": "completed", "quality": channel_quality}
                    set_step(manifest, manifest_path, f"rescue_channel_{channel_label}", "completed", reused=False, quality=channel_quality)
                except Exception as exc:
                    rescue_status["channels"][channel_label] = {"status": "invalid_output", "error": str(exc)}
                    set_step(manifest, manifest_path, f"rescue_channel_{channel_label}", "failed", error=str(exc))
            else:
                rescue_status["channels"][channel_label] = {"status": "asr_failed", "exit_code": channel_rc}
                set_step(manifest, manifest_path, f"rescue_channel_{channel_label}", "failed", exit_code=channel_rc)
            if not args.keep_intermediate_audio:
                channel_wav.unlink(missing_ok=True)
    elif args.channel_rescue:
        rescue_status["channels"] = {"status": "skipped_source_is_not_multichannel", "source_channels": media_info["channels"]}
        say("NOTE: --channel-rescue was requested, but the selected source stream has fewer than 2 channels.")
    else:
        say("Separate left/right channel rescue skipped (default).")
        set_step(manifest, manifest_path, "rescue_channel_left", "skipped", reason="not explicitly requested")
        set_step(manifest, manifest_path, "rescue_channel_right", "skipped", reason="not explicitly requested")

    # Optional rescue pass 2: an independent Whisper Large-v3 Turbo model.
    # This is opt-in because it adds another full pass over long recordings.
    if args.whisper_rescue:
        if whisper_already_valid or _optional_asr_valid(whisper_srt, whisper_json):
            whisper_quality = validate_srt_and_json(whisper_srt, whisper_json, media_info["duration_seconds"])
            rescue_candidates.append(("whisper_large_v3_turbo", whisper_srt))
            rescue_status["whisper"] = {"status": "completed", "quality": whisper_quality, "reused": True}
            set_step(manifest, manifest_path, "rescue_whisper", "completed", reused=True, quality=whisper_quality)
            say(f"V2.12 checkpoint: reuse completed Whisper transcript: {whisper_srt}")
        else:
            say("\\n============================================================")
            say("STAGE 1D - Whisper Large-v3 Turbo independent rescue")
            say("============================================================")
            whisper_cmd = build_whisper_command(
                crispasr_exe, whisper_model, wav_path, whisper_base,
                args.gpu_backend, args.whisper_chunk_seconds, args.whisper_chunk_overlap,
            )
            manifest["whisper_rescue_command"] = whisper_cmd
            manifest["status"] = "whisper_rescue_running"
            set_step(manifest, manifest_path, "rescue_whisper", "running", command=whisper_cmd)
            whisper_rc = stream_process(
                whisper_cmd, cwd=crispasr_home, env=env,
                log_path=output_root / "whisper_rescue.log", label="Whisper Large-v3 Turbo rescue",
            )
            if whisper_rc == 0:
                try:
                    whisper_quality = validate_srt_and_json(whisper_srt, whisper_json, media_info["duration_seconds"])
                    rescue_candidates.append(("whisper_large_v3_turbo", whisper_srt))
                    rescue_status["whisper"] = {"status": "completed", "quality": whisper_quality}
                    set_step(manifest, manifest_path, "rescue_whisper", "completed", reused=False, quality=whisper_quality)
                    say(f"Whisper rescue transcript created: {whisper_srt}")
                except Exception as exc:
                    rescue_status["whisper"] = {"status": "invalid_output", "error": str(exc)}
                    set_step(manifest, manifest_path, "rescue_whisper", "failed", error=str(exc))
                    say(f"WARNING: Whisper rescue output was not valid; continuing with existing transcripts. {exc}")
            else:
                rescue_status["whisper"] = {"status": "failed", "exit_code": whisper_rc}
                set_step(manifest, manifest_path, "rescue_whisper", "failed", exit_code=whisper_rc)
                say("WARNING: Whisper rescue failed; continuing with primary transcript and Rumble QA.")
    else:
        say("Whisper rescue skipped (default).")
        set_step(manifest, manifest_path, "rescue_whisper", "skipped", reason="not explicitly requested")

    # Initial pre-QA multi-model repair. Candidates from same Parakeet model
    # (channels / filtering / no-VAD) are grouped as one family and cannot inflate votes.
    qa_srt_path = srt_path
    gapfill_summary: dict[str, Any] = {"status": "skipped", "reason": "disabled"}
    if not args.disable_auto_gapfill and rescue_candidates:
        say("\n============================================================")
        say("STAGE 1E - V2.4 multi-source consensus repair")
        say("============================================================")
        gapfill_srt = output_root / f"{safe_stem}_parakeet_en_gapfilled.srt"
        gapfill_csv = output_root / "auto_gapfill_report.csv"
        gapfill_txt = output_root / "auto_gapfill_summary.txt"
        try:
            gapfill_summary = multi_model_auto_repair(
                srt_path, rescue_candidates, gapfill_srt, gapfill_csv, gapfill_txt
            )
            gapfill_summary["status"] = "completed"
            if gapfill_summary.get("auto_inserted", 0) or gapfill_summary.get("auto_replaced", 0):
                qa_srt_path = gapfill_srt
            say("V2.4 多模型自动修复：补入 {} 条；修正句内漏词/严重错误 {} 条；待检查 {} 条。".format(
                gapfill_summary.get("auto_inserted", 0), gapfill_summary.get("auto_replaced", 0),
                gapfill_summary.get("review_rows", 0)))
            say(f"补漏报告：{gapfill_csv}")
        except Exception as gapfill_exc:
            gapfill_summary = {"status": "failed", "error": f"{type(gapfill_exc).__name__}: {gapfill_exc}"}
            say(f"WARNING: V2.4 pre-QA automatic repair failed; continuing with primary SRT: {gapfill_summary['error']}")
    elif args.disable_auto_gapfill:
        say("Automatic repair disabled by request; original Parakeet transcript will be used.")
    else:
        say("No rescue candidate transcripts are available; original Parakeet transcript will be used.")

    if rescue_candidates:
        comparison = write_rescue_comparison(output_root, srt_path, rescue_candidates)
        manifest["rescue_comparison"] = comparison
        say("\nParakeet rescue comparison created:")
        say(f"  CSV: {comparison['csv']}")
        say(f"  Summary: {comparison['summary']}")
        for variant, stats in comparison["variants"].items():
            say(f"  {variant}: possible missed={stats['possible_missed']}, text differences={stats['text_difference']}, matched={stats['matched']}")
    else:
        say("No additional Parakeet rescue transcript was available for comparison.")

    # Persist raw disagreements in the legacy human-confirmed memory DB for compatibility;
    # V2.4 additionally stores separate, explicitly unverified automatic pseudo-memory.
    learning_db = Path(__file__).resolve().parent / "learning" / "asr_learning.sqlite3"
    learning_summary: dict[str, Any] = {"database": str(learning_db), "candidate_collection": "skipped"}
    comparison_csv = output_root / "asr_rescue_comparison.csv"
    if comparison_csv.is_file():
        try:
            collect_result = asr_learning.collect_candidates(
                learning_db, comparison_csv, stable_run_id, "en", str(media)
            )
            learning_summary["candidate_collection"] = collect_result
            say("本地学习记忆：已保存未确认的模型分歧（不会把它们当成正确答案）。")
            say(f"  新增未确认候选：{collect_result['stored']}；重复：{collect_result['duplicates']}")
        except Exception as learning_exc:
            learning_summary["candidate_collection"] = {"error": f"{type(learning_exc).__name__}: {learning_exc}"}
            say(f"WARNING: 本地学习记忆收集失败，不影响主 ASR 流程：{learning_exc}")
    else:
        say("本轮没有 ASR 分歧 CSV；本地记忆库未收集候选。")

    try:
        memory_sources: list[tuple[str, Path]] = [("parakeet_vad", srt_path)]
        memory_sources.extend(rescue_candidates)
        if qa_srt_path.is_file() and qa_srt_path != srt_path:
            memory_sources.append(("auto_gapfilled", qa_srt_path))
        memory_csv = output_root / "learning_memory_matches.csv"
        memory_txt = output_root / "learning_memory_matches.txt"
        memory_result = asr_learning.write_memory_matches(
            learning_db, memory_sources, "en", memory_csv, memory_txt
        )
        learning_summary["historical_memory_lookup"] = memory_result
        say(f"本地历史纠错记忆检索：命中 {memory_result['matches']} 处；仅提示复核，不自动改字。")
    except Exception as learning_exc:
        learning_summary["historical_memory_lookup"] = {"error": f"{type(learning_exc).__name__}: {learning_exc}"}
        say(f"WARNING: 历史纠错记忆检索失败，不影响主 ASR 流程：{learning_exc}")
    manifest["asr_learning_memory"] = learning_summary

    manifest["rescue_status"] = rescue_status
    write_manifest(manifest_path, manifest)

    if not args.keep_intermediate_audio:
        try:
            wav_path.unlink(missing_ok=True)
            work_dir.rmdir()
            say("Temporary extracted WAV deleted to save disk space.")
        except OSError:
            say(f"NOTE: Could not remove intermediate WAV: {wav_path}")

    say("\n============================================================")
    say("STAGE 2 - Audio-SRT QA / adaptive Rumble sampling (translation deferred)")
    say("============================================================")
    say("This stage starts only after the Parakeet SRT/JSON validation above.")
    say("Rumble mode: {}. PLaMo translation is deferred until the repaired English transcript is locked.".format(args.rumble_sampling_mode))
    qa_dir = output_root / "qa_runs" / "run_v212_resume"
    qa_cmd = [
        sys.executable, "-u", str(qa_script),
        "--media", str(media),
        "--srt", str(qa_srt_path),
        "--audio-stream-index", str(args.audio_stream_index),
        "--language", "en",
        "--sample-count", str(args.sample_count),
        "--max-clips", str(args.max_clips),
        "--rumble-sampling-mode", args.rumble_sampling_mode,
        "--rumble-vad-model", str(args.rumble_vad_model),
        "--rumble-low-risk-stratum-seconds", str(args.rumble_low_risk_stratum_seconds),
        "--rumble-low-risk-window-seconds", str(args.rumble_low_risk_window_seconds),
        "--word-json", str(json_path),
        "--rumble-full-coverage-seconds", str(args.rumble_full_coverage_seconds),
        "--rumble-full-coverage-overlap", str(args.rumble_full_coverage_overlap),
        "--rumble-max-clips", "0",
        "--crispasr-exe", str(crispasr_exe),
        "--rumble-model", str(rumble_model),
        "--llama-exe", str(llama_exe),
        "--translation-model", str(translation_model),
        "--outdir", str(output_root / "qa_runs"),
        "--resume-run-dir", str(qa_dir),
        "--no-open-report",
    ]
    # English transcription/repair must be fixed before translation. QA still writes
    # recognition diagnostics, but PLaMo is invoked only once on the final repaired SRT.
    qa_cmd.append("--no-translation")
    if args.no_rumble:
        qa_cmd.append("--no-verify-asr")
    manifest["status"] = "qa_running"
    manifest["qa_input_srt"] = str(qa_srt_path)
    manifest["auto_gapfill"] = gapfill_summary
    manifest["qa_command"] = qa_cmd
    write_manifest(manifest_path, manifest)
    set_step(manifest, manifest_path, "qa_primary", "running", run_dir=str(qa_dir), input_srt=str(qa_srt_path))
    qa_already_complete, qa_saved_final = qa_resume_is_complete(qa_dir)
    if qa_already_complete:
        qa_rc = 0
        say(f"V2.12 checkpoint: primary QA already completed; skip Rumble/PLaMo re-run: {qa_dir}")
    else:
        qa_rc = stream_process(
            qa_cmd, cwd=qa_script.parent, env=env,
            log_path=output_root / "qa_workflow.log", label="Workbench QA / adaptive Rumble",
        )
    manifest["qa_exit_code"] = qa_rc
    manifest["status"] = "qa_running" if qa_rc == 0 else "qa_failed"
    if qa_rc == 0:
        completed_now, completed_final = qa_resume_is_complete(qa_dir)
        if not completed_now:
            qa_rc = 2
            manifest["qa_exit_code"] = qa_rc
            manifest["status"] = "qa_failed"
            say("ERROR: QA exited successfully but did not write its completion checkpoint; workflow remains resumable and is not marked complete.")
            set_step(manifest, manifest_path, "qa_primary", "failed_missing_completion_marker",
                     run_dir=str(qa_dir), exit_code=qa_rc)
        else:
            qa_saved_final = completed_final or qa_saved_final
            set_step(manifest, manifest_path, "qa_primary", "completed",
                     run_dir=str(qa_dir), final_srt=str(qa_saved_final or ""), exit_code=qa_rc)
    else:
        set_step(manifest, manifest_path, "qa_primary", "failed", run_dir=str(qa_dir), exit_code=qa_rc)

    final_candidates = list(qa_dir.glob("final.srt")) if qa_rc == 0 else []
    if qa_rc == 0 and qa_saved_final and qa_saved_final.is_file():
        latest_final = qa_saved_final
    else:
        latest_final = max(final_candidates, key=lambda x: x.stat().st_mtime) if final_candidates else None
    rumble_repair_summary: dict[str, Any] = {"status": "skipped"}
    rumble_srt_path: Path | None = None
    final_missed_check = output_root / "FINAL_MISSED_AUDIO_CHECK.txt"
    auto_repair_csv = output_root / "V23_AUTO_REPAIR_REPORT.csv"
    v24_evidence_summary: dict[str, Any] = {"status": "not_run"}
    repaired_bilingual_summary: dict[str, Any] = {"status": "skipped", "reason": "qa_not_completed"}
    repaired_translation_rc = 0
    workflow_rc = qa_rc
    if qa_rc == 0 and latest_final:
        rumble_csv = latest_final.parent / "asr_second_opinion.csv"
        if rumble_csv.is_file():
            try:
                rumble_srt_path = output_root / "rumble_timestamped_segments.srt"
                rumble_build = rumble_csv_to_srt(rumble_csv, rumble_srt_path)
                say("Rumble 时间戳候选转换：成功片段 {}；可用时间戳字幕 {} 条；缺少细粒度时间戳的片段 {}。".format(
                    rumble_build['rows_read'], rumble_build['segments_written'], rumble_build['rows_without_segments']))
                if rumble_build['segments_written'] and not args.no_rumble_auto_repair:
                    # Include only Parakeet primary cues in/near the timestamped Rumble
                    # windows. This creates a genuine Parakeet-vs-Rumble comparison
                    # for partial omissions while keeping consensus matching bounded.
                    rumble_primary_focus_srt = output_root / "rumble_overlap_primary_cues.srt"
                    rumble_primary_focus_stats = extract_primary_overlap_subset(
                        qa_srt_path, rumble_srt_path, rumble_primary_focus_srt, padding_seconds=0.65
                    )
                    post_sources = [("parakeet_vad_primary", rumble_primary_focus_srt)] + list(rescue_candidates) + [("rumble_adaptive_timestamped_segments", rumble_srt_path)]
                    manifest["rumble_primary_focus_subset"] = rumble_primary_focus_stats
                    say("Rumble 对照范围：从 Parakeet 主字幕 {} 条中选取邻近 Rumble 候选的 {} 条，供独立模型族比较。".format(
                        rumble_primary_focus_stats["primary_cues_total"], rumble_primary_focus_stats["primary_cues_selected"]))
                    post_srt = output_root / f"{safe_stem}_v23_rumble_consensus.srt"
                    post_txt = output_root / "V23_AUTO_REPAIR_SUMMARY.txt"
                    rumble_repair_summary = multi_model_auto_repair(
                        qa_srt_path, post_sources, post_srt, auto_repair_csv, post_txt
                    )
                    rumble_repair_summary["status"] = "completed"
                    if rumble_repair_summary.get("auto_inserted", 0) or rumble_repair_summary.get("auto_replaced", 0):
                        say("Rumble 三模型/多视角补漏新增修复：补入 {} 条；修正 {} 条。正在重新生成最终 QA/中文翻译（本轮不重复运行 Rumble）。".format(
                            rumble_repair_summary.get("auto_inserted", 0), rumble_repair_summary.get("auto_replaced", 0)))
                        qa2_dir = output_root / "qa_runs_v23_final" / "run_v212_resume"
                        qa_cmd2 = [
                            sys.executable, "-u", str(qa_script), "--media", str(media),
                            "--srt", str(post_srt), "--audio-stream-index", str(args.audio_stream_index),
                            "--language", "en", "--sample-count", str(args.sample_count),
                            "--max-clips", str(args.max_clips), "--no-verify-asr",
                            "--crispasr-exe", str(crispasr_exe), "--rumble-model", str(rumble_model),
                            "--llama-exe", str(llama_exe), "--translation-model", str(translation_model),
                            "--outdir", str(output_root / "qa_runs_v23_final"),
                            "--resume-run-dir", str(qa2_dir), "--no-open-report",
                        ]
                        # Keep repair QA translation-free; the final repaired SRT is translated once below.
                        qa_cmd2.append("--no-translation")
                        qa2_already_complete, qa2_saved_final = qa_resume_is_complete(qa2_dir)
                        if qa2_already_complete:
                            qa2_rc = 0
                            say(f"V2.12 checkpoint: second QA already completed; skip translation rerun: {qa2_dir}")
                        else:
                            qa2_rc = stream_process(
                                qa_cmd2, cwd=qa_script.parent, env=env,
                                log_path=output_root / "qa_workflow_v23_final.log",
                                label="Final English QA after Rumble-supported repair",
                            )
                        if qa2_rc == 0:
                            qa2_complete_now, qa2_final_now = qa_resume_is_complete(qa2_dir)
                            if not qa2_complete_now:
                                qa2_rc = 2
                                say("WARNING: Second QA exited 0 without a completion marker; retaining the first QA final.")
                            else:
                                final2 = [qa2_final_now] if qa2_final_now and qa2_final_now.is_file() else list(qa2_dir.glob("final.srt"))
                                if final2:
                                    latest_final = final2[0]
                                    manifest["final_qa_input_srt"] = str(post_srt)
                                    manifest["final_srt"] = str(latest_final)
                        rumble_repair_summary["final_qa_exit_code"] = qa2_rc
                        set_step(manifest, manifest_path, "qa_after_rumble_repair", "completed" if qa2_rc == 0 else "failed",
                                 run_dir=str(qa2_dir), exit_code=qa2_rc)
                        if qa2_rc != 0:
                            say("WARNING: 二次 QA/翻译失败；保留第一次 QA 的 final.srt，并保留自动修复候选供检查。")
                    else:
                        say("Rumble 参与的第二轮检查没有找到满足安全门槛的新补入/修正。")
                else:
                    rumble_repair_summary = {"status": "no_timed_segments_or_disabled", **rumble_build}
            except Exception as rumble_repair_exc:
                rumble_repair_summary = {"status": "failed", "error": f"{type(rumble_repair_exc).__name__}: {rumble_repair_exc}"}
                say(f"WARNING: Rumble consensus repair failed; retaining first QA final: {rumble_repair_summary['error']}")
        else:
            rumble_repair_summary = {"status": "missing_rumble_csv"}

        # No-regression guard: compare this run against earlier runs of the exact
        # same source media. Captions that older runs found but this run omitted are
        # preserved as historical candidates; conflicting old/new wording is reported.
        prior_srt_paths: list[Path] = []
        regression_summary: dict[str, Any] = {"status": "skipped", "prior_runs_checked": 0,
                                               "preserved_or_restored": 0, "prior_current_conflicts": 0}
        regression_report_csv = output_root / "REGRESSION_GUARD_REPORT.csv"
        regression_summary_txt = output_root / "REGRESSION_GUARD_SUMMARY.txt"
        if latest_final and latest_final.is_file():
            try:
                prior_srt_paths = find_prior_run_transcripts(
                    output_root.parent, output_root, media, float(media_info["duration_seconds"]), limit=8
                )
                if prior_srt_paths:
                    regression_input_srt = output_root / f"{safe_stem}_final_regression_guard_input.srt"
                    regression_summary = regression_guard_merge(
                        latest_final, prior_srt_paths, regression_input_srt,
                        regression_report_csv, regression_summary_txt,
                    )
                    regression_summary["status"] = "completed"
                    say("\n回归保护：检查了 {} 个先前运行；恢复/保留旧版字幕 {} 条；旧新冲突 {} 条。".format(
                        regression_summary.get("prior_runs_checked", 0),
                        regression_summary.get("preserved_or_restored", 0),
                        regression_summary.get("prior_current_conflicts", 0)))
                    if regression_summary.get("preserved_or_restored", 0) > 0:
                        guard_qa_dir = output_root / "qa_runs_regression_guard" / "run_v212_resume"
                        guard_qa_cmd = [
                            sys.executable, "-u", str(qa_script), "--media", str(media),
                            "--srt", str(regression_input_srt), "--audio-stream-index", str(args.audio_stream_index),
                            "--language", "en", "--sample-count", str(args.sample_count),
                            "--max-clips", str(args.max_clips), "--no-verify-asr",
                            "--crispasr-exe", str(crispasr_exe), "--rumble-model", str(rumble_model),
                            "--llama-exe", str(llama_exe), "--translation-model", str(translation_model),
                            "--outdir", str(output_root / "qa_runs_regression_guard"),
                            "--resume-run-dir", str(guard_qa_dir), "--no-open-report",
                        ]
                        # Regression-guard QA only validates English; no intermediate translation.
                        guard_qa_cmd.append("--no-translation")
                        guard_complete, guard_saved_final = qa_resume_is_complete(guard_qa_dir)
                        if guard_complete:
                            guard_qa_rc = 0
                            say(f"V2.12 checkpoint: regression-guard QA already completed; skip translation rerun: {guard_qa_dir}")
                        else:
                            guard_qa_rc = stream_process(
                                guard_qa_cmd, cwd=qa_script.parent, env=env,
                                log_path=output_root / "qa_workflow_regression_guard.log",
                                label="Final English QA after historical regression protection",
                            )
                        if guard_qa_rc == 0:
                            guard_complete_now, guard_final_now = qa_resume_is_complete(guard_qa_dir)
                            if not guard_complete_now:
                                guard_qa_rc = 2
                                say("WARNING: Regression-guard QA exited 0 without a completion marker; retaining the protected SRT.")
                            else:
                                guard_finals = [guard_final_now] if guard_final_now and guard_final_now.is_file() else list(guard_qa_dir.glob("final.srt"))
                                if guard_finals:
                                    latest_final = guard_finals[0]
                                    manifest["regression_guard_final_srt"] = str(latest_final)
                        regression_summary["qa_exit_code"] = guard_qa_rc
                        set_step(manifest, manifest_path, "qa_regression_guard", "completed" if guard_qa_rc == 0 else "failed",
                                 run_dir=str(guard_qa_dir), exit_code=guard_qa_rc)
                        if guard_qa_rc != 0:
                            # Keep the protected English SRT available if translation QA fails.
                            latest_final = regression_input_srt
                            say("WARNING: Regression-guard re-QA failed; using the protected SRT as the final candidate.")
                    manifest["regression_guard"] = regression_summary
                else:
                    regression_summary = {"status": "no_prior_runs", "prior_runs_checked": 0,
                                          "preserved_or_restored": 0, "prior_current_conflicts": 0}
                    say("回归保护：未找到同一源视频的历史运行字幕；本轮作为基线保存。")
                    manifest["regression_guard"] = regression_summary
            except Exception as regression_exc:
                regression_summary = {"status": "failed", "error": f"{type(regression_exc).__name__}: {regression_exc}"}
                manifest["regression_guard"] = regression_summary
                say(f"WARNING: 回归保护执行失败，不影响现有最终字幕：{regression_exc}")

        # V2.4 candidate ledger: retain every distinct hypothesis, including
        # older conflicting captions, without silently changing the selected final SRT.
        v24_evidence_summary = {"status": "skipped"}
        try:
            v24_evidence_summary = build_candidate_evidence(
                output_root=output_root,
                current_srt=srt_path,
                qa_input_srt=qa_srt_path,
                latest_final_srt=latest_final,
                rescue_candidates=rescue_candidates,
                rumble_srt=rumble_srt_path,
                prior_srt_paths=prior_srt_paths,
            )
            say("V2.4 候选证据库已生成：{} 个来源，{} 条替代候选，{} 个待检查时间窗。".format(
                v24_evidence_summary.get("source_count", 0),
                v24_evidence_summary.get("alternate_cues", 0),
                v24_evidence_summary.get("attention_windows", 0)))
            say(f"V2.7 候选证据摘要：{v24_evidence_summary.get('summary_txt')}")
        except Exception as v24_evidence_exc:
            v24_evidence_summary = {"status": "failed", "error": f"{type(v24_evidence_exc).__name__}: {v24_evidence_exc}"}
            say(f"WARNING: V2.4 候选证据整理失败，不影响当前 final.srt：{v24_evidence_exc}")

        # Save automatic consensus memory separately from manually-confirmed corrections.
        try:
            all_auto_actions = list(gapfill_summary.get("auto_actions", [])) + list(rumble_repair_summary.get("auto_actions", []))
            auto_db = Path(__file__).resolve().parent / "learning" / "asr_v23_auto_memory.sqlite3"
            auto_report_for_memory = auto_repair_csv if auto_repair_csv.is_file() else output_root / "auto_gapfill_report.csv"
            auto_memory_result = asr_v23_auto_memory.record_run(
                auto_db, stable_run_id, media, "en", all_auto_actions, auto_report_for_memory,
                ffmpeg, args.audio_stream_index,
            )
            learning_summary["v23_automatic_pseudo_memory"] = {"database": str(auto_db), **auto_memory_result,
                                                                "stats": asr_v23_auto_memory.stats(auto_db)}
            say("V2.6 自动经验记忆已更新：新增伪标签样本 {}；新增分歧记录 {}。".format(
                auto_memory_result['pseudo_examples_added'], auto_memory_result['disagreements_added']))
            if latest_final:
                mem_csv = output_root / "V23_AUTO_MEMORY_MATCHES.csv"
                match_count = asr_v23_auto_memory.write_memory_matches(auto_db, latest_final, mem_csv, "en", exclude_run_id=stable_run_id)
                learning_summary["v23_automatic_pseudo_memory"]["current_matches"] = match_count
                learning_summary["v23_automatic_pseudo_memory"]["matches_csv"] = str(mem_csv)
        except Exception as auto_memory_exc:
            learning_summary["v23_automatic_pseudo_memory"] = {"error": f"{type(auto_memory_exc).__name__}: {auto_memory_exc}"}
            say(f"WARNING: V2.4 自动经验记忆保存失败，不影响最终字幕：{auto_memory_exc}")

        # A short user-facing report: only the residual uncertain time ranges are listed.
        report_rows: list[dict[str, str]] = []
        report_path = auto_repair_csv if auto_repair_csv.is_file() else output_root / "auto_gapfill_report.csv"
        if report_path.is_file():
            try:
                with report_path.open("r", encoding="utf-8-sig", newline="") as fh:
                    report_rows = list(csv.DictReader(fh))
            except Exception:
                report_rows = []
        review_rows = [r for r in report_rows if str(r.get("action", "")).startswith("REVIEW_") or str(r.get("action", "")).endswith("_REVIEW")]
        focus_detail = rescue_status.get("focus_batch", {}) if isinstance(rescue_status, dict) else {}
        v26_pipeline_diagnostics: dict[str, Any] = {"status": "skipped"}
        try:
            v26_pipeline_diagnostics = run_pipeline_diagnostics(
                output_root=output_root,
                focus_status=focus_detail,
                primary_srt=srt_path,
                rescue_candidates=rescue_candidates,
                qa_input_srt=qa_srt_path,
                rumble_srt=rumble_srt_path,
                final_srt=latest_final,
                prior_srt_paths=prior_srt_paths,
            )
            manifest["v26_pipeline_diagnostics"] = v26_pipeline_diagnostics
            say("V2.8 流程诊断完成：{} 个重点时间窗；无模型时间戳候选 {}；候选进入 QA 前未对应 {}；映射丢失线索 {}。".format(
                v26_pipeline_diagnostics.get("focus_targets", 0),
                v26_pipeline_diagnostics.get("no_model_timed_cue", 0),
                v26_pipeline_diagnostics.get("candidate_not_in_qa_input", 0),
                v26_pipeline_diagnostics.get("unmapped_focus_cues", 0)))
        except Exception as diag_exc:
            v26_pipeline_diagnostics = {"status": "failed", "error": f"{type(diag_exc).__name__}: {diag_exc}"}
            manifest["v26_pipeline_diagnostics"] = v26_pipeline_diagnostics
            say(f"WARNING: V2.6 pipeline diagnostics failed; existing outputs remain unchanged: {diag_exc}")

        # V2.7 scans ALL prior English SRT artefacts from the same exact media,
        # not only the previous run's final.srt. This is designed to recover
        # short function words/fillers such as 'you know' or 'dark' that may
        # have existed in an intermediate model result but never reached final.
        v27_phrase_guard: dict[str, Any] = {"status": "skipped"}
        try:
            v27_phrase_guard = audit_historical_short_phrases(
                output_root=output_root,
                output_parent=output_root.parent,
                current_run_dir=output_root,
                media_path=media,
                media_duration=float(media_info["duration_seconds"]),
                focus_csv=Path(args.focus_ranges_csv).expanduser().resolve(),
                current_final_srt=latest_final,
            )
            manifest["v27_historical_short_phrase_guard"] = v27_phrase_guard
            say("V2.7 历史短语回归检查：扫描旧字幕文件 {} 个；找到历史短语候选 {} 条；本轮最终字幕缺失 {} 条。".format(
                v27_phrase_guard.get("prior_srt_files_scanned", 0),
                v27_phrase_guard.get("candidate_rows", 0),
                v27_phrase_guard.get("missing_historical_candidates", 0)))
            say(f"V2.7 短语回归报告：{v27_phrase_guard.get('summary')}")
        except Exception as v27_exc:
            v27_phrase_guard = {"status": "failed", "error": f"{type(v27_exc).__name__}: {v27_exc}"}
            manifest["v27_historical_short_phrase_guard"] = v27_phrase_guard
            say(f"WARNING: V2.7 historical short-phrase guard failed; existing final SRT remains unchanged: {v27_exc}")

        # V2.8 separates three issue classes: missed speech, historical short-phrase
        # regressions, and subtitle timing lag. It never overwrites final.srt.
        v28_alignment_guard: dict[str, Any] = {"status": "skipped"}
        try:
            v28_alignment_guard = audit_v28_alignment_and_recovery(
                output_root=output_root,
                output_parent=output_root.parent,
                current_run_dir=output_root,
                media_path=media,
                media_duration=float(media_info["duration_seconds"]),
                focus_csv=Path(args.focus_ranges_csv).expanduser().resolve(),
                current_final_srt=latest_final,
                v27_phrase_summary=v27_phrase_guard,
            )
            manifest["v28_alignment_and_recovery"] = v28_alignment_guard
            say("V2.8 时间轴/历史短语/漏听审计完成：时间对齐目标 {}；历史短语目标 {}；短时漏听目标 {}。".format(
                v28_alignment_guard.get("timing_targets", 0),
                v28_alignment_guard.get("phrase_targets", 0),
                v28_alignment_guard.get("missed_audio_targets", 0)))
            say(f"V2.8 诊断报告：{v28_alignment_guard.get('summary_txt')}")
        except Exception as v28_exc:
            v28_alignment_guard = {"status": "failed", "error": f"{type(v28_exc).__name__}: {v28_exc}"}
            manifest["v28_alignment_and_recovery"] = v28_alignment_guard
            say(f"WARNING: V2.8 alignment/recovery audit failed; final SRT remains unchanged: {v28_exc}")

        # V2.9 checks subtitle integrity after ASR/QA: duplicate repeated cues,
        # cues ending early relative to timed ASR evidence, and historic phrases
        # that disappeared. It writes a separate candidate and never overwrites final.srt.
        v29_integrity: dict[str, Any] = {"status": "skipped"}
        try:
            v29_integrity = run_v29_subtitle_integrity(
                output_root=output_root,
                output_parent=output_root.parent,
                current_run_dir=output_root,
                media_path=media,
                media_duration=float(media_info["duration_seconds"]),
                focus_csv=Path(args.focus_ranges_csv).expanduser().resolve(),
                current_final_srt=latest_final,
            )
            manifest["v29_subtitle_integrity"] = v29_integrity
            say("V2.9 字幕完整性检查：重复字幕候选 {}；可用证据支持的重复修订 {}；提前结束候选 {}；历史短语回退 {}。".format(
                v29_integrity.get("duplicate_candidates", 0),
                v29_integrity.get("duplicate_changes", 0),
                v29_integrity.get("early_end_candidates", 0),
                v29_integrity.get("historical_missing", 0)))
            say(f"V2.9 完整性报告：{v29_integrity.get('report_txt')}")
        except Exception as v29_exc:
            v29_integrity = {"status": "failed", "error": f"{type(v29_exc).__name__}: {v29_exc}"}
            manifest["v29_subtitle_integrity"] = v29_integrity
            say(f"WARNING: V2.9 subtitle integrity audit failed; official final SRT remains unchanged: {v29_exc}")

        # V2.10 creates a separate repaired SRT by applying only evidence-gated
        # V2.9 structural edits and strict V2.8 word-time alignment proposals.
        # Historical phrases such as PS5 remain separate unverified candidates.
        v210_repair: dict[str, Any] = {"status": "skipped"}
        try:
            v210_repair = run_v210_finalize_repair(
                output_root=output_root,
                media_path=media,
                media_duration=float(media_info["duration_seconds"]),
                current_final_srt=latest_final,
                focus_csv=Path(args.focus_ranges_csv).expanduser().resolve(),
                v28_summary=v28_alignment_guard,
                v29_summary=v29_integrity,
                v27_summary=v27_phrase_guard,
            )
            manifest["v210_automatic_repair"] = v210_repair
            say("V2.10 自动修复候选：结构修订应用={}；词级时间修订={}；历史候选={}。".format(
                v210_repair.get("v29_candidate_applied", False),
                v210_repair.get("timing_adjustments_applied", 0),
                v210_repair.get("historical_candidate_count", 0)))
            say(f"V2.10 修复后字幕：{v210_repair.get('repaired_srt')}")
        except Exception as v210_exc:
            v210_repair = {"status": "failed", "error": f"{type(v210_exc).__name__}: {v210_exc}"}
            manifest["v210_automatic_repair"] = v210_repair
            say(f"WARNING: V2.10 repair finalizer failed; original final SRT remains unchanged: {v210_exc}")

        # V2.13.0: the repaired English SRT becomes the single source of truth for
        # both Chinese-only and bilingual repaired subtitles. This is translation-only:
        # Parakeet and Rumble are not rerun. Exact QA cue translations and request-cache
        # entries are reused where source text, timestamps and context still match.
        repaired_bilingual_summary: dict[str, Any] = {"status": "skipped", "reason": "no_repaired_srt"}
        repaired_translation_rc = 0
        if v210_repair.get("repaired_srt") and Path(str(v210_repair["repaired_srt"])).is_file():
            seed_qa_dirs: list[Path] = []
            if latest_final and latest_final.is_file():
                seed_qa_dirs.append(latest_final.parent)
            seed_qa_dirs.extend(sorted(
                [p for p in output_root.glob("qa_runs*/run_v212_resume") if p.is_dir()],
                key=lambda p: p.stat().st_mtime_ns,
            ))
            deduped_seed_dirs: list[Path] = []
            seen_seed_dirs: set[str] = set()
            for seed_dir in seed_qa_dirs:
                resolved_seed = str(seed_dir.resolve())
                if resolved_seed not in seen_seed_dirs:
                    seen_seed_dirs.add(resolved_seed)
                    deduped_seed_dirs.append(seed_dir)
            try:
                auto_translation_repair = os.environ.get("ASR_TRANSLATION_AUTO_REPAIR", "1").strip().lower() not in {"0", "off", "false", "no"}
                auto_translation_rounds = max(0, min(8, int(os.environ.get("ASR_TRANSLATION_AUTO_REPAIR_ROUNDS", "3")))) if auto_translation_repair else 0
                translation_attempt_history = []
                repaired_source_for_translation = Path(str(v210_repair["repaired_srt"]))
                source_cue_count = len(parse_srt_cues(repaired_source_for_translation))
                for translation_attempt in range(auto_translation_rounds + 1):
                    try:
                        repaired_bilingual_summary = run_repaired_bilingual_translation(
                            media_path=media,
                            repaired_srt=repaired_source_for_translation,
                            output_root=output_root,
                            llama_exe=llama_exe,
                            translation_model=translation_model,
                            target_lang=args.translation_target,
                            context_cues=max(0, args.translation_context_cues),
                            llama_context_size=max(2048, args.llama_context_size),
                            llama_gpu_layers=max(0, args.llama_gpu_layers),
                            seed_dirs=deduped_seed_dirs,
                            translation_enabled=not args.no_translation,
                            request_timeout=min(900.0, max(10.0, args.translation_timeout) * (1.5 ** translation_attempt)),
                            max_retries=min(5, max(1, args.translation_retries) + 2 * translation_attempt),
                        )
                    except Exception as translation_start_exc:
                        # Service startup/request exceptions must be diagnosable and
                        # retryable in this same invocation, not abort the outer loop.
                        failure_text = f"{type(translation_start_exc).__name__}: {translation_start_exc}"
                        translation_dir = output_root / "repaired_translation"
                        translation_dir.mkdir(parents=True, exist_ok=True)
                        failure_log = translation_dir / "translation_auto_repair_errors.txt"
                        with failure_log.open("a", encoding="utf-8") as fh:
                            fh.write(f"Attempt {translation_attempt + 1}: {failure_text}\n")
                        repaired_bilingual_summary = {
                            "status": "partial", "error": failure_text,
                            "cue_count": source_cue_count,
                            "missing_translation_cues": source_cue_count,
                            "translation_dir": str(translation_dir),
                            "translation_report": str(failure_log),
                            "repaired_srt": str(repaired_source_for_translation),
                        }
                        say(f"[翻译自动诊断] 第 {translation_attempt + 1} 轮 PLaMo 服务/请求异常：{failure_text}。保留识别与 QA 检查点，下一轮重新启动服务。")
                    translation_attempt_history.append({
                        "attempt": translation_attempt + 1,
                        "status": repaired_bilingual_summary.get("status"),
                        "missing_translation_cues": repaired_bilingual_summary.get("missing_translation_cues", 0),
                        "elapsed_seconds": repaired_bilingual_summary.get("elapsed_seconds"),
                        "error": repaired_bilingual_summary.get("error", ""),
                    })
                    if repaired_bilingual_summary.get("status") not in {"partial", "failed"}:
                        break
                    if translation_attempt < auto_translation_rounds:
                        # The helper reuses exact completed cue checkpoints and retries only
                        # failed/suspected rows on the next fresh server session.
                        failure_count = int(repaired_bilingual_summary.get("missing_translation_cues", 0) or 0)
                        say(f"[翻译自动诊断] 第 {translation_attempt + 1} 轮后仍有 {failure_count} 条未通过；保留已成功译文，自动重启翻译服务并只重试未通过条目。")
                        time.sleep(1.0)
                repaired_bilingual_summary["auto_repair_attempts"] = translation_attempt_history
                repaired_bilingual_summary["auto_repair_round_limit"] = auto_translation_rounds
                v210_repair["media_named_repaired_srt"] = repaired_bilingual_summary.get("repaired_srt", "")
                manifest["v210_automatic_repair"] = v210_repair
                manifest["v212_repaired_bilingual_outputs"] = repaired_bilingual_summary
                set_step(
                    manifest, manifest_path, "repaired_bilingual_translation",
                    "completed" if repaired_bilingual_summary.get("status") in {"completed", "translation_disabled_by_user"} else "partial",
                    **{k: v for k, v in repaired_bilingual_summary.items()
                       if k in {"repaired_srt", "chinese_srt", "bilingual_srt", "translation_dir", "translation_report", "cue_count", "missing_translation_cues"}},
                )
                if repaired_bilingual_summary.get("status") == "completed":
                    say("V2.13.0 修复版字幕生成完成（PLaMo 仅在识别/修复定稿后执行一次）：")
                    say(f"  英文修复版：{repaired_bilingual_summary.get('repaired_srt')}")
                    say(f"  中文修复版：{repaired_bilingual_summary.get('chinese_srt')}")
                    say(f"  中英双语修复版（中文在上）：{repaired_bilingual_summary.get('bilingual_srt')}")
                elif repaired_bilingual_summary.get("status") == "translation_disabled_by_user":
                    say("V2.13.0 已生成媒体命名的英文修复版；本次通过 --no-translation 关闭了中文/双语翻译。")
                else:
                    # Translation gaps are a reported deliverable warning, not an ASR/QA process failure.
                    # The same-command resume remains available; the workflow itself exits normally.
                    repaired_translation_rc = 1
                    say("WARNING: 自动分析和补译轮次结束后仍有少量中文译文未通过质量检查；已保留逐条检查点和占位标记，不把它们计作成功。")
                    say(f"翻译报告：{repaired_bilingual_summary.get('translation_report', '')}")
            except Exception as repaired_translation_exc:
                repaired_translation_rc = 1
                repaired_bilingual_summary = {
                    "status": "failed",
                    "error": f"{type(repaired_translation_exc).__name__}: {repaired_translation_exc}",
                    "translation_dir": str(output_root / "repaired_translation"),
                }
                manifest["v212_repaired_bilingual_outputs"] = repaired_bilingual_summary
                set_step(manifest, manifest_path, "repaired_bilingual_translation", "failed",
                         error=repaired_bilingual_summary["error"])
                say(f"ERROR: 修复版中文/双语字幕生成失败：{repaired_translation_exc}")
                say("已保留英文修复字幕和逐条翻译检查点；再次运行相同命令可继续尝试，不会重跑已完成的 ASR/QA 阶段。")
        else:
            say("WARNING: V2.10 没有生成可用的 final_repaired.srt；跳过修复版中文/双语字幕生成。")
            if qa_rc == 0:
                repaired_translation_rc = 4
            manifest["v212_repaired_bilingual_outputs"] = repaired_bilingual_summary

        # End-to-end success requires complete Chinese translation and bilingual
        # deliverables. Keep ASR/QA checkpoints, but never report exit 0 while any
        # translation cue remains failed, missing, or placeholder-only.
        workflow_rc = qa_rc if qa_rc != 0 else (5 if repaired_translation_rc != 0 else 0)

        lines = [
            "English ASR V2.10 - FINAL MISSED-AUDIO CHECK", "=" * 68,
            f"Media: {media}",
            f"Final SRT: {latest_final if latest_final else 'not available'}",
            f"Automatic inserts: {gapfill_summary.get('auto_inserted', 0) + rumble_repair_summary.get('auto_inserted', 0)}",
            f"Automatic text repairs: {gapfill_summary.get('auto_replaced', 0) + rumble_repair_summary.get('auto_replaced', 0)}",
            f"Residual suspicious items: {len(review_rows)}", "",
            "Only inspect the times below for possible remaining missed speech. The candidate text is an aid, not guaranteed truth.",
        ]
        for n, row in enumerate(sorted(review_rows, key=lambda r: float(r.get("start") or 0)), 1):
            lines.append("{}. {} - {} | {} | candidate: {} | current: {}".format(
                n, row.get("start", "?"), row.get("end", "?"), row.get("models", ""),
                row.get("candidate_text", ""), row.get("primary_text", "")))
        if not review_rows:
            lines.append("No unresolved high-priority model disagreement was generated. This does NOT guarantee that no speech was missed.")
        lines += ["", "V2.7 CANDIDATE EVIDENCE (V2.4 ledger module carried forward):"]
        lines.append(f"Status: {v24_evidence_summary.get('status', 'skipped')}")
        lines.append(f"Candidate sources: {v24_evidence_summary.get('source_count', 0)}")
        lines.append(f"Alternate candidates retained: {v24_evidence_summary.get('alternate_cues', 0)}")
        lines.append(f"Candidate attention windows: {v24_evidence_summary.get('attention_windows', 0)}")
        if v24_evidence_summary.get('summary_txt'):
            lines.append(f"Evidence summary: {v24_evidence_summary['summary_txt']}")
        for item in v24_evidence_summary.get('attention', [])[:30]:
            lines.append("V27 candidate difference: {} - {} | {} distinct evidence item(s)".format(
                item.get('start', '?'), item.get('end', '?'), item.get('count', 0)))
        if v24_evidence_summary.get('alternate_srt'):
            lines.append(f"Alternate hypotheses SRT: {v24_evidence_summary['alternate_srt']}")
        lines += ["", "REGRESSION GUARD (prior runs of the same media):"]
        lines.append(f"Status: {regression_summary.get('status', 'skipped')}")
        lines.append(f"Prior runs checked: {regression_summary.get('prior_runs_checked', 0)}")
        lines.append(f"Prior captions preserved/restored: {regression_summary.get('preserved_or_restored', 0)}")
        lines.append(f"Prior/current text conflicts: {regression_summary.get('prior_current_conflicts', 0)}")
        if regression_report_csv.is_file():
            lines.append(f"Regression detail: {regression_report_csv}")
            try:
                with regression_report_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                    regression_rows = list(csv.DictReader(fh))
                for row in regression_rows:
                    action = str(row.get("action", ""))
                    if action in {"PRIOR_CURRENT_TEXT_CONFLICT", "PRIOR_NEAR_CURRENT_CUE_REVIEW", "RESTORED_RICHER_PRIOR_CUE"}:
                        lines.append("HISTORY {} {}-{} | previous: {} | current: {}".format(
                            action, row.get("start", "?"), row.get("end", "?"),
                            row.get("prior_text", ""), row.get("current_text", "")))
            except Exception as regression_read_exc:
                lines.append(f"Could not expand regression details: {regression_read_exc}")
        focus_detail = rescue_status.get("focus_batch", {}) if isinstance(rescue_status, dict) else {}
        if focus_detail.get("ranges"):
            lines += ["", "FOCUSED HARD-CASE RESCANS:"]
            for focus in focus_detail.get("ranges", []):
                lines.append("{} - {} sec | tag={} | context padding={} sec".format(
                    focus.get("start", "?"), focus.get("end", "?"), focus.get("tag", "focus"),
                    focus.get("padding_seconds", 1.5)))
            for mode, result in (focus_detail.get("passes") or {}).items():
                lines.append("Pass {}: status={} | Parakeet cues={} | Whisper cues={}".format(
                    mode, result.get("status", "?"), result.get("parakeet_mapped_cues", 0),
                    result.get("whisper_mapped_cues", 0)))
        lines += ["", "V2.6 PIPELINE-STAGE DIAGNOSTICS:"]
        lines.append(f"Status: {v26_pipeline_diagnostics.get('status', 'skipped')}")
        lines.append(f"Summary: {v26_pipeline_diagnostics.get('summary_txt', '')}")
        lines.append(f"Focus details: {v26_pipeline_diagnostics.get('focus_csv', '')}")
        lines.append(f"Time-mapping details: {v26_pipeline_diagnostics.get('mapping_csv', '')}")
        lines += ["", "V2.7 HISTORICAL SHORT-PHRASE REGRESSION CHECK:"]
        lines.append(f"Status: {v27_phrase_guard.get('status', 'skipped')}")
        lines.append(f"Historical SRT files scanned: {v27_phrase_guard.get('prior_srt_files_scanned', 0)}")
        lines.append(f"Historical short phrases missing now: {v27_phrase_guard.get('missing_historical_candidates', 0)}")
        if v27_phrase_guard.get("summary"):
            lines.append(f"Short-phrase regression report: {v27_phrase_guard['summary']}")
        if v27_phrase_guard.get("alternate_srt"):
            lines.append(f"Historical short-phrase candidate SRT: {v27_phrase_guard['alternate_srt']}")
        for row in v27_phrase_guard.get("rows", []):
            if row.get("status") in {"HISTORICAL_CANDIDATE_MISSING_NOW", "USER_REPORTED_HINT_NOT_FOUND_IN_ARCHIVE"}:
                lines.append("V2.7 SHORT-PHRASE {} {}-{} | candidate={} | prior_runs={} | current={}".format(
                    row.get("status"), row.get("start", "?"), row.get("end", "?"),
                    row.get("candidate_phrase", ""), row.get("historical_run_count", "0"),
                    row.get("current_nearby_text", "")))
        lines += ["", "V2.8 TIMING / HISTORICAL PHRASE / MISSED-AUDIO AUDIT:"]
        lines.append(f"Status: {v28_alignment_guard.get('status', 'skipped')}")
        if v28_alignment_guard.get("summary_txt"):
            lines.append(f"Report: {v28_alignment_guard['summary_txt']}")
        if v28_alignment_guard.get("timing_csv"):
            lines.append(f"Timing alignment detail: {v28_alignment_guard['timing_csv']}")
        if v28_alignment_guard.get("recovery_csv"):
            lines.append(f"Historical phrase recovery detail: {v28_alignment_guard['recovery_csv']}")
        if v28_alignment_guard.get("missed_audio_csv"):
            lines.append(f"Short missed-audio detail: {v28_alignment_guard['missed_audio_csv']}")
        if v28_alignment_guard.get("recovery_srt"):
            lines.append(f"Historical phrase candidates: {v28_alignment_guard['recovery_srt']}")
        if v28_alignment_guard.get("timing_review_srt"):
            lines.append(f"Timing review candidate: {v28_alignment_guard['timing_review_srt']}")
        for row in v28_alignment_guard.get("timing_rows", []):
            lines.append("V28 TIMING {}-{} | {} | {} | delta={}s".format(
                row.get("start", "?"), row.get("end", "?"), row.get("phrase", ""),
                row.get("recommendation", ""), row.get("current_minus_history_start_seconds", "n/a")))
        for row in v28_alignment_guard.get("recovery_rows", []):
            if row.get("status") != "PRESENT_CURRENT":
                lines.append("V28 PHRASE {}-{} | {} | {} | historical runs={}".format(
                    row.get("start", "?"), row.get("end", "?"), row.get("phrase_hint", ""),
                    row.get("status", ""), row.get("historical_run_count", "0")))
        lines += ["", "V2.9 SUBTITLE INTEGRITY (duplicate / early end / historical phrase):"]
        lines.append(f"Status: {v29_integrity.get('status', 'skipped')}")
        if v29_integrity.get("report_txt"):
            lines.append(f"Integrity report: {v29_integrity['report_txt']}")
        if v29_integrity.get("duplicate_csv"):
            lines.append(f"Duplicate subtitle detail: {v29_integrity['duplicate_csv']}")
        if v29_integrity.get("early_end_csv"):
            lines.append(f"Premature cue-end detail: {v29_integrity['early_end_csv']}")
        if v29_integrity.get("candidate_srt"):
            lines.append(f"Subtitle integrity candidate (separate, not official final): {v29_integrity['candidate_srt']}")
        if v29_integrity.get("history_srt"):
            lines.append(f"Historical phrase recovery candidate: {v29_integrity['history_srt']}")
        lines += ["", "V2.10 AUTOMATIC SUBTITLE REPAIR:"]
        lines.append(f"Status: {v210_repair.get('status', 'skipped')}")
        if v210_repair.get("repaired_srt"):
            lines.append(f"Repaired subtitle (separate file; original final.srt untouched): {v210_repair['repaired_srt']}")
        if v210_repair.get("report_txt"):
            lines.append(f"Automatic repair report: {v210_repair['report_txt']}")
        if v210_repair.get("historical_srt"):
            lines.append(f"Historical candidates (unverified): {v210_repair['historical_srt']}")
        if v210_repair.get("ps5_status"):
            lines.append(f"PS5 historical candidate status: {v210_repair['ps5_status']}")
        lines += ["", "V2.13.0 REPAIRED BILINGUAL OUTPUTS:"]
        lines.append(f"Status: {repaired_bilingual_summary.get('status', 'not_run')}")
        if repaired_bilingual_summary.get("repaired_srt"):
            lines.append(f"Repaired English: {repaired_bilingual_summary['repaired_srt']}")
        if repaired_bilingual_summary.get("chinese_srt"):
            lines.append(f"Repaired Simplified Chinese: {repaired_bilingual_summary['chinese_srt']}")
        if repaired_bilingual_summary.get("bilingual_srt"):
            lines.append(f"Repaired bilingual (Chinese first, English second): {repaired_bilingual_summary['bilingual_srt']}")
        if repaired_bilingual_summary.get("translation_report"):
            lines.append(f"Repaired translation report: {repaired_bilingual_summary['translation_report']}")
        lines += ["", "The automatic pseudo-memory stores multi-model consensus examples separately from human-confirmed ground truth.",
                  "No ASR model weights were modified or trained in this run."]
        final_missed_check.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

        if latest_final:
            try:
                memory_result = asr_learning.write_memory_matches(
                    learning_db,
                    [("parakeet_vad", srt_path), ("qa_input", qa_srt_path), ("qa_final_candidate", latest_final)],
                    "en", output_root / "learning_memory_matches.csv", output_root / "learning_memory_matches.txt",
                )
                learning_summary["historical_memory_lookup_after_qa"] = memory_result
            except Exception as learning_exc:
                learning_summary["historical_memory_lookup_after_qa"] = {"error": f"{type(learning_exc).__name__}: {learning_exc}"}
        try:
            learning_summary["database_stats"] = asr_learning.stats(learning_db)
        except Exception as learning_exc:
            learning_summary["database_stats"] = {"error": str(learning_exc)}

    if qa_rc == 0 and not latest_final:
        workflow_rc = 4
        repaired_translation_rc = 4
        repaired_bilingual_summary = {"status": "failed", "error": "QA completed without a usable final.srt"}
        manifest["v212_repaired_bilingual_outputs"] = repaired_bilingual_summary
        say("ERROR: QA 未提供可用 final.srt，无法生成 repaired 英文/中文/双语字幕。")

    manifest["asr_learning_memory"] = learning_summary
    manifest["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    invocation_elapsed = max(0.0, time.monotonic() - workflow_session_started)
    invocation_rows = manifest.setdefault("timing_invocations", [])
    invocation_rows.append({
        "started_at": invocation_started_at,
        "completed_at": manifest["completed_at"],
        "elapsed_seconds": round(invocation_elapsed, 3),
        "status": "workflow_returned",
    })
    manifest["runtime_summary"] = collect_runtime_summary(output_root, manifest, invocation_elapsed)
    finalization_entry = dict(manifest.setdefault("steps", {}).get("workflow_finalization", {}))
    finalization_status = ("completed_with_translation_gaps" if qa_rc == 0 and repaired_translation_rc != 0
                           else "completed" if workflow_rc == 0 else "repaired_translation_incomplete" if qa_rc == 0 else "failed")
    finalization_entry.update({
        "status": finalization_status,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "qa_exit_code": qa_rc,
        "repaired_translation_exit_code": repaired_translation_rc,
        "workflow_exit_code": workflow_rc,
        "final_srt": str(latest_final) if latest_final else "",
        "repaired_srt": str(repaired_bilingual_summary.get("repaired_srt") or ""),
        "repaired_chinese_srt": str(repaired_bilingual_summary.get("chinese_srt") or ""),
        "repaired_bilingual_srt": str(repaired_bilingual_summary.get("bilingual_srt") or ""),
    })
    manifest["steps"]["workflow_finalization"] = finalization_entry
    manifest["status"] = finalization_status if qa_rc == 0 else "qa_failed"
    manifest["v23_rumble_consensus_repair"] = rumble_repair_summary if 'rumble_repair_summary' in locals() else {"status": "not_run"}
    manifest["v24_candidate_evidence"] = v24_evidence_summary if 'v24_evidence_summary' in locals() else {"status": "not_run"}
    manifest["v27_historical_short_phrase_guard"] = v27_phrase_guard if 'v27_phrase_guard' in locals() else {"status": "not_run"}
    manifest["v28_alignment_and_recovery"] = v28_alignment_guard if 'v28_alignment_guard' in locals() else {"status": "not_run"}
    manifest["v29_subtitle_integrity"] = v29_integrity if 'v29_integrity' in locals() else {"status": "not_run"}
    manifest["v210_automatic_repair"] = v210_repair if 'v210_repair' in locals() else {"status": "not_run"}
    manifest["v212_repaired_bilingual_outputs"] = repaired_bilingual_summary if 'repaired_bilingual_summary' in locals() else {"status": "not_run"}
    manifest["final_missed_audio_check"] = str(final_missed_check) if 'final_missed_check' in locals() else None
    write_manifest(manifest_path, manifest)

    say("\n============================================================")
    if qa_rc == 0:
        say("ENGLISH WORKFLOW V2.13.0 FINISHED WITH TRANSLATION GAPS" if repaired_translation_rc != 0 else "ENGLISH WORKFLOW V2.13.0 FINISHED" if workflow_rc == 0 else "ENGLISH WORKFLOW V2.13.0: ASR/QA COMPLETED; REPAIRED TRANSLATION NEEDS RESUME")
        say(f"Primary Parakeet SRT (VAD ON): {srt_path}")
        if qa_srt_path != srt_path:
            say(f"Gap-filled SRT used by QA: {qa_srt_path}")
            say(f"Automatic gap-fill summary: {output_root / 'auto_gapfill_summary.txt'}")
        say(f"Workflow manifest: {manifest_path}")
        say(f"本地 ASR 学习记忆库：{learning_db}")
        if (output_root / "learning_memory_matches.txt").is_file():
            say(f"历史纠错匹配报告：{output_root / 'learning_memory_matches.txt'}")
        say(f"最终漏听检查清单：{final_missed_check}")
        if manifest.get("v26_pipeline_diagnostics", {}).get("summary_txt"):
            say(f"V2.6 流程诊断：{manifest['v26_pipeline_diagnostics']['summary_txt']}")
        say(f"V2.7 自动修复报告：{auto_repair_csv if auto_repair_csv.is_file() else output_root / 'auto_gapfill_report.csv'}")
        if v24_evidence_summary.get("summary_txt"):
            say(f"V2.7 候选证据摘要：{v24_evidence_summary['summary_txt']}")
            say(f"V2.4 替代候选字幕：{v24_evidence_summary.get('alternate_srt')}")
        say("本轮经验已自动写入伪标签记忆库；历史短语候选已单独保留，不把模型一致性冒充人工真值。")
        say(f"QA output root: {output_root / 'qa_runs'}")
        if latest_final:
            say(f"最终 SRT：{latest_final}")
            say(f"QA HTML 报告：{latest_final.parent / 'report.html'}")
        if rescue_candidates:
            say(f"多模型候选对照：{output_root / 'asr_rescue_comparison.csv'}")
        print_runtime_summary(manifest["runtime_summary"], resumed=bool(resumed))
        if repaired_bilingual_summary.get("status") == "completed":
            say(f"最终英文修复版：{repaired_bilingual_summary.get('repaired_srt')}")
            say(f"最终中文修复版：{repaired_bilingual_summary.get('chinese_srt')}")
            say(f"最终中英双语修复版：{repaired_bilingual_summary.get('bilingual_srt')}")
        elif repaired_translation_rc != 0:
            say("修复版翻译尚未完整：请再次运行同一条 BAT 命令续跑翻译检查点；Parakeet 和已完成的 QA/Rumble 阶段不会重跑。")
        say("A successful process exit does not guarantee zero missed speech; see FINAL_MISSED_AUDIO_CHECK.txt.")
    else:
        say(f"QA stage failed with exit code {qa_rc}.")
        say(f"Parakeet initial SRT remains available: {srt_path}")
        say(f"See QA log: {output_root / 'qa_workflow.log'}")
    say("============================================================")
    return workflow_rc


if __name__ == "__main__":
    raise SystemExit(main())
