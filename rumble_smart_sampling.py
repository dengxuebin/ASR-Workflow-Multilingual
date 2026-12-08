#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Risk-based Rumble sampling and VAD/word-timestamp coverage analysis.

The planner deliberately does NOT treat either VAD or model agreement as truth.
It uses VAD/word-time gaps to prioritize Rumble windows and stratified random
windows to sample apparently low-risk portions of the recording.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

TIME_RE = re.compile(r"(?P<h>\d+):(?P<m>\d{2}):(?P<s>\d{2})[,.](?P<ms>\d{1,3})")


def _time_value(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        m = TIME_RE.search(value.strip())
        if m:
            ms = int(m.group("ms").ljust(3, "0")[:3])
            return int(m.group("h")) * 3600 + int(m.group("m")) * 60 + int(m.group("s")) + ms / 1000
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _first(mapping: dict[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return None


def _entry_to_interval(item: dict[str, Any], sample_rate: float) -> tuple[float, float] | None:
    # CrispASR's official VAD export stores sample-index start/end together with
    # absolute centisecond t0_cs/t1_cs. Prefer the latter; start/end are samples.
    t0_cs, t1_cs = item.get("t0_cs"), item.get("t1_cs")
    if t0_cs is not None and t1_cs is not None:
        try:
            a, b = float(t0_cs) / 100.0, float(t1_cs) / 100.0
            if b > a >= 0:
                return a, b
        except (TypeError, ValueError):
            pass
    # Prefer explicitly-unit-labelled fields to avoid guessing units.
    start = _first(item, ("start_seconds", "start_sec", "start_s", "begin_seconds", "from_seconds"))
    end = _first(item, ("end_seconds", "end_sec", "end_s", "stop_seconds", "to_seconds"))
    if start is not None and end is not None:
        a, b = _time_value(start), _time_value(end)
    else:
        start = _first(item, ("start_cs", "start_centiseconds", "from_cs"))
        end = _first(item, ("end_cs", "end_centiseconds", "to_cs"))
        if start is not None and end is not None:
            a, b = float(start) / 100.0, float(end) / 100.0
        else:
            start = _first(item, ("start_ms", "from_ms", "begin_ms"))
            end = _first(item, ("end_ms", "to_ms", "stop_ms"))
            if start is not None and end is not None:
                a, b = float(start) / 1000.0, float(end) / 1000.0
            else:
                start = _first(item, ("start_sample", "start_samples", "sample_start"))
                end = _first(item, ("end_sample", "end_samples", "sample_end"))
                if start is not None and end is not None:
                    a, b = float(start) / sample_rate, float(end) / sample_rate
                else:
                    offsets = item.get("offsets")
                    if isinstance(offsets, dict):
                        x, y = _first(offsets, ("from", "start")), _first(offsets, ("to", "end"))
                        if x is not None and y is not None:
                            a, b = float(x) / 1000.0, float(y) / 1000.0
                        else:
                            a = b = None
                    else:
                        timestamps = item.get("timestamps")
                        if isinstance(timestamps, dict):
                            a = _time_value(_first(timestamps, ("from", "start")))
                            b = _time_value(_first(timestamps, ("to", "end")))
                        else:
                            x, y = item.get("start"), item.get("end")
                            if x is None or y is None:
                                return None
                            # Bare numeric start/end are seconds in current export payloads.
                            a, b = _time_value(x), _time_value(y)
                            if a is not None and b is not None and max(abs(a), abs(b)) > 100000:
                                a, b = a / sample_rate, b / sample_rate
    if a is None or b is None or b <= a or a < 0:
        return None
    return float(a), float(b)


def parse_vad_intervals(path: Path, duration: float) -> list[tuple[float, float]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    sample_rate = 16000.0
    if isinstance(payload, dict):
        metadata = payload.get("crispasr_vad") if isinstance(payload.get("crispasr_vad"), dict) else payload
        for key in ("sample_rate", "sample_rate_hz", "samplerate", "audio_sample_rate"):
            try:
                candidate = float(metadata.get(key, 0) or 0)
                if candidate > 1000:
                    sample_rate = candidate
                    break
            except (TypeError, ValueError):
                pass
    containers: list[Any] = []
    if isinstance(payload, list):
        containers = [payload]
    elif isinstance(payload, dict):
        for key in ("vad_segments", "segments", "speech_segments", "chunks", "intervals", "boundaries", "slices"):
            value = payload.get(key)
            if isinstance(value, list):
                containers.append(value)
        if not containers:
            # CrispASR wraps the canonical payload in crispasr_vad.slices.
            # Search shallow nested containers only; avoid transcription words/tokens.
            for value in payload.values():
                if isinstance(value, dict):
                    for key in ("vad_segments", "segments", "speech_segments", "chunks", "intervals", "slices"):
                        if isinstance(value.get(key), list):
                            containers.append(value[key])
    intervals: list[tuple[float, float]] = []
    for collection in containers:
        for item in collection:
            if not isinstance(item, dict):
                continue
            span = _entry_to_interval(item, sample_rate)
            if span:
                start, end = max(0.0, span[0]), min(duration, span[1])
                if end > start:
                    intervals.append((start, end))
    # Some export versions wrap records as "segments": {"items": [...]}
    if not intervals and isinstance(payload, dict):
        def walk(value: Any, depth: int = 0) -> None:
            if depth > 4:
                return
            if isinstance(value, dict):
                span = _entry_to_interval(value, sample_rate)
                if span:
                    start, end = max(0.0, span[0]), min(duration, span[1])
                    if end > start:
                        intervals.append((start, end))
                for key, child in value.items():
                    if key not in {"words", "tokens", "transcription"}:
                        walk(child, depth + 1)
            elif isinstance(value, list):
                for child in value:
                    walk(child, depth + 1)
        walk(payload)
    return merge_intervals(intervals, max_gap=0.25)


def merge_intervals(intervals: Iterable[tuple[float, float]], max_gap: float = 0.0) -> list[tuple[float, float]]:
    ordered = sorted((float(a), float(b)) for a, b in intervals if b > a >= 0)
    merged: list[list[float]] = []
    for a, b in ordered:
        if merged and a <= merged[-1][1] + max_gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def export_vad(
    *, media: Path, stream_index: int, ffmpeg: str, crispasr_exe: str,
    vad_model: str | None, run_dir: Path, duration: float,
) -> dict[str, Any]:
    """Run CrispASR's standalone Silero VAD export; no ASR model is loaded."""
    started = time.monotonic()
    work = run_dir / "rumble_sampling"
    work.mkdir(parents=True, exist_ok=True)
    wav_path = work / "vad_input_16k_mono.wav"
    vad_path = work / "vad_intervals.json"
    log_path = work / "vad_export.log"
    extract_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(media),
                   "-map", f"0:a:{stream_index}", "-vn", "-ac", "1", "-ar", "16000",
                   "-c:a", "pcm_s16le", str(wav_path)]
    try:
        proc = subprocess.run(extract_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=None)
    except Exception as exc:
        return {"status": "failed", "mode": "unavailable", "error": f"audio_extract: {type(exc).__name__}: {exc}", "intervals": [], "elapsed_seconds": round(time.monotonic()-started, 3)}
    if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 1000:
        msg = (proc.stderr or "FFmpeg did not create a usable WAV")[-2000:]
        return {"status": "failed", "mode": "unavailable", "error": f"audio_extract_rc={proc.returncode}: {msg}", "intervals": [], "elapsed_seconds": round(time.monotonic()-started, 3)}

    base = [str(crispasr_exe), "-f", str(wav_path)]
    if vad_model and Path(vad_model).is_file():
        base.extend(["--vad-model", str(vad_model)])
    attempts = [
        ("crispasr_vad_raw", [*base, "--vad-export-raw", str(vad_path.with_name("vad_raw.json"))]),
        ("crispasr_vad_chunks", [*base, "--vad-export", str(vad_path)]),
    ]
    failure_notes: list[str] = []
    result: dict[str, Any] | None = None
    for mode, cmd in attempts:
        target = Path(cmd[-1])
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            vad_proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
            log_path.write_text(
                "COMMAND: " + subprocess.list2cmdline(cmd) + "\nRETURN CODE: " + str(vad_proc.returncode) +
                "\nSTDOUT:\n" + (vad_proc.stdout or "") + "\nSTDERR:\n" + (vad_proc.stderr or ""),
                encoding="utf-8-sig",
            )
            if vad_proc.returncode == 0 and target.is_file() and target.stat().st_size > 5:
                intervals = parse_vad_intervals(target, duration)
                if intervals:
                    result = {"status": "completed", "mode": mode, "intervals": intervals,
                              "interval_count": len(intervals), "json_path": str(target),
                              "elapsed_seconds": round(time.monotonic()-started, 3), "error": ""}
                    break
                failure_notes.append(f"{mode}: JSON created but no recognized intervals; inspect {target}")
            else:
                detail = (vad_proc.stderr or vad_proc.stdout or "No VAD JSON created")[-1200:]
                failure_notes.append(f"{mode}: rc={vad_proc.returncode}: {detail}")
        except Exception as exc:
            failure_notes.append(f"{mode}: {type(exc).__name__}: {exc}")
    # Remove large extracted PCM; keep the small VAD JSON and log for diagnosis.
    try:
        wav_path.unlink(missing_ok=True)
    except OSError:
        pass
    if result:
        return result
    return {"status": "unavailable", "mode": "unsupported_or_failed", "intervals": [],
            "elapsed_seconds": round(time.monotonic()-started, 3), "error": " | ".join(failure_notes),
            "log_path": str(log_path)}


def parse_word_intervals(json_path: str | Path | None, duration: float) -> list[tuple[float, float]]:
    if not json_path:
        return []
    path = Path(json_path)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return []
    if not isinstance(payload, dict):
        return []
    transcription = payload.get("transcription") or payload.get("segments") or payload.get("results") or []
    if not isinstance(transcription, list):
        return []
    words: list[tuple[float, float]] = []
    for segment in transcription:
        if not isinstance(segment, dict):
            continue
        for word in segment.get("words", []) if isinstance(segment.get("words", []), list) else []:
            if not isinstance(word, dict):
                continue
            offsets = word.get("offsets")
            if isinstance(offsets, dict) and offsets.get("from") is not None and offsets.get("to") is not None:
                a, b = float(offsets["from"]) / 1000.0, float(offsets["to"]) / 1000.0
            elif word.get("t0") is not None and word.get("t1") is not None:
                # CrispASR legacy t0/t1 fields are centiseconds.
                a, b = float(word["t0"]) / 100.0, float(word["t1"]) / 100.0
            else:
                continue
            a, b = max(0.0, a), min(duration, b)
            if b > a:
                words.append((a, b))
    return merge_intervals(words, max_gap=0.0)


def subtract_intervals(start: float, end: float, covered: list[tuple[float, float]]) -> list[tuple[float, float]]:
    cursor = start
    gaps: list[tuple[float, float]] = []
    for a, b in covered:
        if b <= cursor or a >= end:
            continue
        if a > cursor:
            gaps.append((cursor, min(a, end)))
        cursor = max(cursor, b)
        if cursor >= end:
            break
    if cursor < end:
        gaps.append((cursor, end))
    return [(a, b) for a, b in gaps if b > a]


def _cue_ids_and_text(cues: list[Any], start: float, end: float) -> tuple[str, str]:
    selected = [c for c in cues if max(float(c.start), start) < min(float(c.end), end)]
    return ",".join(str(c.index) for c in selected), " ".join(str(c.text).replace("\n", " ").strip() for c in selected if c.text.strip())


def _speech_seconds(start: float, end: float, intervals: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in intervals)


def _overlap_any(start: float, end: float, intervals: list[tuple[float, float]]) -> float:
    return _speech_seconds(start, end, intervals)


def build_adaptive_jobs(
    *, cues: list[Any], issues: list[Any], overlaps: list[dict[str, Any]], duration: float,
    vad_intervals: list[tuple[float, float]], word_intervals: list[tuple[float, float]],
    silence_intervals: list[tuple[float, float]], stratum_seconds: float = 300.0,
    sample_seconds: float = 25.0, context_seconds: float = 1.5,
    random_seed: int = 20261208, max_window_seconds: float = 60.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prioritize detected risks, then sample one low-risk window per time stratum."""
    if duration <= 0:
        return [], {"status": "invalid_duration", "jobs": 0}
    jobs: list[dict[str, Any]] = []
    # Existing QA rule hits remain a source of candidate windows, not error verdicts.
    priority_codes = {"REPLACEMENT_CHARACTER", "EMPTY_TEXT", "INVALID_TIME", "START_AFTER_MEDIA", "END_AFTER_MEDIA",
                      "LONG_DURATION", "VERY_SHORT_DURATION", "HIGH_TEXT_RATE", "MOSTLY_SILENCE", "PUNCTUATION_ONLY",
                      "LARGE_GAP", "ASR_DISAGREEMENT"}
    for issue in issues:
        if getattr(issue, "code", "") not in priority_codes:
            continue
        a = max(0.0, float(issue.start) - context_seconds)
        b = min(duration, float(issue.end) + context_seconds)
        if b > a:
            jobs.append({"start": a, "end": b, "kind": "adaptive_high", "priority": "high",
                         "cue_ids": str(getattr(issue, "cue_ids", "")),
                         "reason": f"{issue.code}: {issue.detail}", "expected_text": str(getattr(issue, "text", ""))})
    for row in overlaps:
        try:
            a = _time_value(row.get("start_a"))
            b = _time_value(row.get("end_b"))
            if a is None or b is None:
                continue
            a, b = max(0.0, a - context_seconds), min(duration, b + context_seconds)
            if b > a:
                jobs.append({"start": a, "end": b, "kind": "adaptive_high", "priority": "high",
                             "cue_ids": f"{row.get('cue_a','')},{row.get('cue_b','')}",
                             "reason": f"字幕时间重叠 {row.get('overlap_ms', '')}ms", "expected_text": f"{row.get('text_a','')} {row.get('text_b','')}"})
        except (TypeError, ValueError):
            continue

    # Compare VAD speech intervals with word-level timings when available; use SRT
    # cue coverage only as a weaker fallback because a long cue can hide internal omissions.
    coverage = word_intervals if word_intervals else [(float(c.start), float(c.end)) for c in cues if c.end > c.start]
    coverage = merge_intervals([(max(0.0, a - 0.18), min(duration, b + 0.18)) for a, b in coverage], max_gap=0.0)
    vad_gaps: list[tuple[float, float]] = []
    if vad_intervals:
        for a, b in vad_intervals:
            for ga, gb in subtract_intervals(a, b, coverage):
                # Sub-second natural pauses are not useful Rumble clips on their own.
                if gb - ga >= 0.40:
                    vad_gaps.append((ga, gb))
        for ga, gb in merge_intervals(vad_gaps, max_gap=0.45):
            center = (ga + gb) / 2
            width = min(max_window_seconds, max(12.0, gb - ga + 2 * context_seconds))
            start = max(0.0, center - width / 2)
            end = min(duration, start + width)
            if end - start < width:
                start = max(0.0, end - width)
            ids, expected = _cue_ids_and_text(cues, start, end)
            jobs.append({"start": start, "end": end, "kind": "adaptive_high", "priority": "high",
                         "cue_ids": ids, "reason": f"VAD 检测到语音但词级时间戳未覆盖 {ga:.2f}-{gb:.2f}s",
                         "expected_text": expected})

    # Clip and normalize high-priority candidates, then merge nearby windows to avoid
    # re-transcribing the same audio. A merged clip is capped to max_window_seconds.
    normalized: list[dict[str, Any]] = []
    for job in jobs:
        a, b = max(0.0, float(job["start"])), min(duration, float(job["end"]))
        if b <= a:
            continue
        center = (a + b) / 2
        width = min(max_window_seconds, max(10.0, b - a))
        a = max(0.0, center - width / 2)
        b = min(duration, a + width)
        if b - a < width:
            a = max(0.0, b - width)
        ids, expected = _cue_ids_and_text(cues, a, b)
        normalized.append({"start": a, "end": b, "kind": "adaptive_high", "priority": "high",
                           "cue_ids": ids, "reason": str(job.get("reason", "风险区间")),
                           "expected_text": expected})
    normalized.sort(key=lambda x: (x["start"], x["end"]))
    high_merged: list[dict[str, Any]] = []
    for item in normalized:
        if high_merged and item["start"] <= high_merged[-1]["end"] + 1.0 and max(
            high_merged[-1]["end"], item["end"]
        ) - high_merged[-1]["start"] <= max_window_seconds:
            prev = high_merged[-1]
            prev["end"] = max(prev["end"], item["end"])
            prev["cue_ids"] = ",".join(sorted(set(filter(None, (prev["cue_ids"] + "," + item["cue_ids"]).split(","))), key=lambda x: int(x) if x.isdigit() else x))
            prev["reason"] += "；" + item["reason"]
            ids, expected = _cue_ids_and_text(cues, prev["start"], prev["end"])
            prev["cue_ids"], prev["expected_text"] = ids, expected
        else:
            high_merged.append(dict(item))

    # Stable seed from caller; the caller may derive it from media identity.
    rng = random.Random(random_seed)
    low_samples: list[dict[str, Any]] = []
    strata = max(60.0, float(stratum_seconds))
    win = min(max(8.0, float(sample_seconds)), 60.0)
    for stratum_start in range(0, int(duration), int(strata)):
        stratum_end = min(duration, stratum_start + strata)
        if stratum_end - stratum_start < min(6.0, win * 0.5):
            continue
        candidates: list[tuple[float, float, float]] = []
        attempts = 45
        latest = max(stratum_start, stratum_end - win)
        for _ in range(attempts):
            start = rng.uniform(stratum_start, latest) if latest > stratum_start else stratum_start
            end = min(stratum_end, start + win)
            high_overlap = _overlap_any(start, end, [(x["start"], x["end"]) for x in high_merged])
            if high_overlap > min(2.0, (end - start) * 0.20):
                continue
            if vad_intervals:
                speech = _speech_seconds(start, end, vad_intervals)
                # Require >= 6s detected speech for a useful low-risk sample.
                if speech < min(6.0, (end - start) * 0.25):
                    continue
            else:
                # Clearly mark the degraded fallback: prefer non-silent windows, not VAD claims.
                silent = _speech_seconds(start, end, silence_intervals)
                if (end - start) - silent < min(6.0, (end - start) * 0.25):
                    continue
                speech = (end - start) - silent
            candidates.append((speech - high_overlap * 2.0 + rng.random() * 0.001, start, end))
        if not candidates:
            continue
        # Choose randomly among eligible windows rather than always taking the
        # highest-speech candidate; this keeps the low-risk audit statistically
        # more representative within each time stratum.
        _, start, end = rng.choice(candidates)
        ids, expected = _cue_ids_and_text(cues, start, end)
        low_samples.append({"start": start, "end": end, "kind": "adaptive_sample", "priority": "low",
                            "cue_ids": ids, "reason": f"低风险分层随机抽样：{stratum_start:.0f}-{stratum_end:.0f}s",
                            "expected_text": expected})

    # Merge a low-risk sample into an existing high-risk window only if the overlap
    # would otherwise repeat most of the sample; never let a sample widen a risk clip.
    jobs = high_merged + low_samples
    jobs.sort(key=lambda x: (x["start"], x["end"]))
    for i, item in enumerate(jobs, 1):
        item["plan_id"] = i
    vad_mode = "crispasr_vad" if vad_intervals else ("ffmpeg_non_silence_proxy" if silence_intervals else "unavailable")
    raw_sampled_seconds = sum(float(x["end"]) - float(x["start"]) for x in jobs)
    unique_intervals = merge_intervals(
        [(float(x["start"]), float(x["end"])) for x in jobs], max_gap=0.0
    )
    unique_sampled_seconds = sum(b - a for a, b in unique_intervals)
    summary = {
        "status": "completed" if jobs else "no_jobs",
        "mode": "adaptive",
        "vad_mode": vad_mode,
        "vad_intervals": len(vad_intervals),
        "word_timestamp_intervals": len(word_intervals),
        "vad_uncovered_gap_count": len(vad_gaps),
        "high_risk_windows": len(high_merged),
        "low_risk_random_windows": len(low_samples),
        "total_rumble_windows": len(jobs),
        "requested_full_coverage": False,
        "sampled_seconds": round(unique_sampled_seconds, 3),
        "sampled_window_seconds_with_overlap": round(raw_sampled_seconds, 3),
        "media_duration_seconds": round(duration, 3),
        "sampling_fraction": round(unique_sampled_seconds / duration, 4),
        "limitations": "VAD/时间戳缺口用于风险排序，不是漏词真值；低风险随机样本只能抽查未覆盖风险，不能证明全片无漏词。",
    }
    return jobs, summary


def write_plan_csv(path: Path, jobs: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["plan_id", "kind", "priority", "start", "end", "duration_seconds", "cue_ids", "reason", "expected_text"]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for job in jobs:
            row = dict(job)
            row["duration_seconds"] = f"{float(job['end'])-float(job['start']):.3f}"
            writer.writerow(row)


def write_summary(path: Path, summary: dict[str, Any], vad_result: dict[str, Any] | None = None) -> None:
    lines = [
        "Rumble 智能抽样计划摘要", "=" * 64,
        f"模式：{summary.get('mode', 'unknown')}",
        f"VAD 状态：{(vad_result or {}).get('status', 'not_run')} / {(vad_result or {}).get('mode', 'not_run')}",
        f"抽样使用的活动区间模式：{summary.get('vad_mode', 'unknown')}",
        f"VAD 语音区间数：{summary.get('vad_intervals', 0)}",
        f"可用词级时间戳区间：{summary.get('word_timestamp_intervals', 0)}",
        f"VAD 与词级时间戳疑似未覆盖区间：{summary.get('vad_uncovered_gap_count', 0)}",
        f"高风险 Rumble 窗口：{summary.get('high_risk_windows', 0)}",
        f"低风险随机抽样窗口：{summary.get('low_risk_random_windows', 0)}",
        f"Rumble 总窗口：{summary.get('total_rumble_windows', 0)}",
        f"抽样音频去重后时长：{summary.get('sampled_seconds', 0)} 秒",
        f"抽样窗口时长（含重叠）：{summary.get('sampled_window_seconds_with_overlap', summary.get('sampled_seconds', 0))} 秒",
        f"媒体总时长：{summary.get('media_duration_seconds', 0)} 秒",
        f"预计覆盖时间占比：{summary.get('sampling_fraction', 0):.1%}",
        f"VAD 错误/降级说明：{(vad_result or {}).get('error', '') or '无'}",
        "限制：VAD 可能漏掉极轻声语音，也可能将笑声/非言语声音判为语音；随机抽样不能保证捕获所有共同漏听。",
        "建议：初次部署阶段与全量 Rumble 做影子对照；用真实参考文本验证捕获率后，再正式关闭全量模式。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
