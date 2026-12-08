#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audio-SRT QA Workbench 1.6: multilingual media/SRT inspection, local translation and Rumble ASR verification.

Requires FFmpeg/FFprobe and Python 3.9+. The default second ASR uses the user's existing
CrispASR executable + Rumble-2-Flash GGUF through a loopback-only persistent server.
No Faster-Whisper installation or cloud upload is required.
By default, a local llama.cpp server loads PLaMo to translate cues into Simplified Chinese.

Typical use with an existing SRT:
  python audio_srt_qa.py --media "input.mp4" --srt "input.srt"

One-command Japanese workflow (Haas V3.1 -> QA -> Rumble -> PLaMo consensus review):
  python audio_srt_qa.py --media "input.mp4" --transcribe-haas --language ja

Writes <media>_auto.srt, <media>.srt and media-named translation/bilingual SRT files when validation permits.
After the run it prints validation/review summaries and opens report.html automatically (disable with --no-open-report).
Optional sample-approved output:
  python audio_srt_qa.py --media "input.mp4" --srt "input.srt" --finalize --approve-samples
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import webbrowser
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from rumble_smart_sampling import (
    build_adaptive_jobs, export_vad, merge_intervals, parse_word_intervals, write_plan_csv, write_summary,
)

TIME_RE = re.compile(r"(?P<h>\d{1,}):(?P<m>\d{2}):(?P<s>\d{2})[,.](?P<ms>\d{1,3})")
SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)")

@dataclass
class Cue:
    index: int                 # sequential one-based index in parsed file
    original_id: str
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

@dataclass
class Issue:
    severity: str
    code: str
    cue_ids: str
    start: float
    end: float
    detail: str
    text: str


def time_to_seconds(value: str) -> float:
    m = TIME_RE.search(value)
    if not m:
        raise ValueError(f"无法解析时间戳：{value}")
    ms = int(m.group("ms").ljust(3, "0")[:3])
    return int(m.group("h")) * 3600 + int(m.group("m")) * 60 + int(m.group("s")) + ms / 1000.0


def seconds_to_srt(value: float) -> str:
    value = max(0.0, value)
    total_ms = int(round(value * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def read_text_auto(path: Path) -> tuple[str, str]:
    data = path.read_bytes()
    encodings = ["utf-8-sig", "utf-8", "utf-16", "cp932", "shift_jis", "gb18030", "cp1252"]
    for enc in encodings:
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8 (replacement fallback)"


def parse_srt(path: Path) -> tuple[list[Cue], list[dict[str, str]], str]:
    raw, encoding = read_text_auto(path)
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n").strip("\ufeff\n")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", normalized) if b.strip()]
    cues: list[Cue] = []
    errors: list[dict[str, str]] = []
    for block_no, block in enumerate(blocks, 1):
        lines = block.split("\n")
        time_line_idx = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_line_idx is None:
            errors.append({"block": str(block_no), "reason": "未找到时间轴行", "raw": block[:300]})
            continue
        time_line = lines[time_line_idx]
        parts = time_line.split("-->", 1)
        if len(parts) != 2:
            errors.append({"block": str(block_no), "reason": "时间轴格式错误", "raw": block[:300]})
            continue
        try:
            start = time_to_seconds(parts[0].strip())
            # Permit SRT settings after end timestamp (e.g. X1:...)
            end_match = TIME_RE.search(parts[1])
            if not end_match:
                raise ValueError("结束时间戳无法解析")
            end = time_to_seconds(end_match.group(0))
        except ValueError as exc:
            errors.append({"block": str(block_no), "reason": str(exc), "raw": block[:300]})
            continue
        cue_id = lines[time_line_idx - 1].strip() if time_line_idx > 0 else str(block_no)
        body_lines = lines[time_line_idx + 1:]
        text = "\n".join(body_lines).strip()
        cues.append(Cue(len(cues) + 1, cue_id, start, end, text))
    return cues, errors, encoding


def write_srt(path: Path, cues: list[Cue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks = []
    for i, cue in enumerate(cues, 1):
        chunks.append(f"{i}\n{seconds_to_srt(cue.start)} --> {seconds_to_srt(cue.end)}\n{cue.text}".rstrip())
    path.write_text("\n\n".join(chunks) + ("\n" if chunks else ""), encoding="utf-8-sig", newline="\n")


def safe_media_stem(media: Path) -> str:
    """Return the source basename, preserving CJK but removing Windows-invalid filename characters."""
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", media.stem).rstrip(" .")
    return stem or "media"


def subtitle_output_names(media: Path) -> dict[str, str]:
    """Consistent media-based names for every user-facing subtitle produced by QA."""
    stem = safe_media_stem(media)
    return {
        "candidate": f"{stem}_candidate.srt",
        "auto": f"{stem}_auto.srt",
        "final": f"{stem}.srt",
        "verified": f"{stem}_verified.srt",
        "translation": f"{stem}_zh.srt",
        "bilingual": f"{stem}_bilingual.srt",
        "final_translation": f"{stem}_final_zh.srt",
        "final_bilingual": f"{stem}_final_bilingual.srt",
    }


def run_process(args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)


def locate_binary(explicit: str | None, name: str) -> str | None:
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return str(p.resolve())
        return shutil.which(explicit)
    return shutil.which(name)


def probe_media(audio: Path, ffprobe: str) -> dict[str, Any]:
    cmd = [ffprobe, "-v", "error", "-show_entries",
           "format=duration,format_name,size:stream=codec_type,codec_name,sample_rate,channels,channel_layout,duration",
           "-of", "json", str(audio)]
    proc = run_process(cmd, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe 读取音频失败：\n{proc.stderr[-3000:]}")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    audio_streams = [x for x in streams if x.get("codec_type") == "audio"]
    if not audio_streams:
        raise RuntimeError("输入媒体中没有找到音频流。")
    fmt = data.get("format", {})
    duration = float(audio_streams[0].get("duration") or fmt.get("duration") or 0.0)
    if duration <= 0:
        raise RuntimeError("无法从媒体信息中取得有效音频时长。")
    return {"duration": duration, "format": fmt, "audio_streams": audio_streams, "raw": data}


def detect_silence(audio: Path, ffmpeg: str, noise_db: float, min_silence: float, stream_index: int = 0) -> tuple[list[tuple[float, float]], str]:
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-i", str(audio), "-map", f"0:a:{stream_index}",
           "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}", "-f", "null", "-"]
    proc = run_process(cmd, timeout=None)
    # ffmpeg returns non-zero for some unusual containers even if analysis output exists.
    text = (proc.stderr or "") + "\n" + (proc.stdout or "")
    starts = [float(x) for x in SILENCE_START_RE.findall(text)]
    ends = [(float(a), float(b)) for a, b in SILENCE_END_RE.findall(text)]
    silences: list[tuple[float, float]] = []
    start_iter = iter(starts)
    pending: float | None = None
    for end, dur in ends:
        if pending is None:
            pending = end - dur
        silences.append((max(0.0, pending), max(0.0, end)))
        pending = None
    # Silence can extend until EOF and therefore have no silence_end record.
    if starts:
        last_start = starts[-1]
        if not ends or last_start > ends[-1][0]:
            silences.append((max(0.0, last_start), 1e15))
    if proc.returncode not in (0, 1) and not silences:
        raise RuntimeError(f"FFmpeg 静音检测失败：\n{text[-3000:]}")
    return silences, text


def overlap_seconds(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def silence_overlap(cue: Cue, silences: list[tuple[float, float]]) -> float:
    # Merge overlapping silence intervals before summing to avoid double counting.
    intervals = []
    for s, e in silences:
        x, y = max(cue.start, s), min(cue.end, e)
        if y > x:
            intervals.append((x, y))
    if not intervals:
        return 0.0
    intervals.sort()
    total = 0.0
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            total += ce - cs
            cs, ce = s, e
    total += ce - cs
    return total


def text_chars(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "S"})


def is_punctuation_only(text: str) -> bool:
    chars = [c for c in text if not c.isspace()]
    return bool(chars) and all(unicodedata.category(c)[0] in {"P", "S"} for c in chars)


def infer_language(cues: list[Cue], requested: str = "auto") -> tuple[str, str]:
    """Infer a broad writing-system profile; never claim reliable spoken-language ID from text alone."""
    if requested and requested != "auto":
        labels = {"zh": "中文", "ja": "日语", "en": "英语", "ko": "韩语", "fr": "法语", "de": "德语",
                  "es": "西班牙语", "it": "意大利语", "pt": "葡萄牙语", "ru": "俄语", "ar": "阿拉伯语",
                  "th": "泰语", "und": "未指定/其他语言"}
        return requested, labels.get(requested, requested)
    text = "".join(c.text for c in cues[: min(len(cues), 500)])
    counts = Counter()
    for ch in text:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x30FF:
            counts["ja"] += 1
        elif 0xAC00 <= cp <= 0xD7AF:
            counts["ko"] += 1
        elif 0x4E00 <= cp <= 0x9FFF:
            counts["cjk"] += 1
        elif 0x0600 <= cp <= 0x06FF:
            counts["ar"] += 1
        elif 0x0E00 <= cp <= 0x0E7F:
            counts["th"] += 1
        elif (0x0041 <= cp <= 0x024F) and ch.isalpha():
            counts["latin"] += 1
        elif 0x0400 <= cp <= 0x052F:
            counts["ru"] += 1
    if counts["ja"]:
        return "ja", "日语（按假名特征推断）"
    if counts["ko"]:
        return "ko", "韩语（按韩文特征推断）"
    if counts["cjk"]:
        return "zh", "中文（按汉字特征推断；未发现假名）"
    if counts["ar"]:
        return "ar", "阿拉伯语（按文字特征推断）"
    if counts["th"]:
        return "th", "泰语（按文字特征推断）"
    if counts["ru"]:
        return "ru", "西里尔文字（具体语言未确定）"
    if counts["latin"]:
        return "latin", "拉丁字母语言（仅能识别文字系统，不能仅凭文字确认具体语言）"
    return "und", "未能自动推断语言/文字系统"


def reading_rate(text: str, language: str, max_cps: float | None = None,
                 max_words_per_second: float | None = None) -> tuple[float, str, float]:
    """Language-aware heuristic. This is a review signal, not a correctness verdict."""
    clean = "".join(ch for ch in text if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "S"})
    if language in {"en", "fr", "de", "es", "it", "pt", "latin"}:
        words = re.findall(r"[\w]+(?:['’][\w]+)?", text, flags=re.UNICODE)
        rate = len(words) / max(0.001, 1.0)
        # Caller divides by cue duration by passing a normalized duration marker below.
        threshold = max_words_per_second if max_words_per_second is not None else 5.0
        return float(len(words)), "words", float(threshold)
    rate = float(len(clean))
    defaults = {"zh": 18.0, "ja": 18.0, "ko": 18.0, "ar": 22.0, "th": 18.0, "ru": 22.0, "und": 20.0}
    threshold = max_cps if max_cps is not None else defaults.get(language, 20.0)
    return rate, "chars", float(threshold)


def add_issue(issues: list[Issue], severity: str, code: str, ids: str, start: float, end: float, detail: str, text: str) -> None:
    issues.append(Issue(severity, code, ids, start, end, detail, text))


def inspect_cues(cues: list[Cue], duration: float, silences: list[tuple[float, float]],
                 language: str = "und", max_cps: float | None = None,
                 max_words_per_second: float | None = None) -> tuple[list[Issue], list[dict[str, Any]]]:
    issues: list[Issue] = []
    overlaps: list[dict[str, Any]] = []
    ordered = sorted(cues, key=lambda c: (c.start, c.end, c.index))
    for cue in cues:
        if not cue.text.strip():
            add_issue(issues, "high", "EMPTY_TEXT", str(cue.index), cue.start, cue.end, "字幕文本为空", cue.text)
        if "\ufffd" in cue.text:
            add_issue(issues, "high", "REPLACEMENT_CHARACTER", str(cue.index), cue.start, cue.end, "包含 Unicode 替换字符，可能存在乱码", cue.text)
        if cue.start < 0 or cue.end <= cue.start:
            add_issue(issues, "high", "INVALID_TIME", str(cue.index), cue.start, cue.end, "时间为负数或结束时间不晚于开始时间", cue.text)
        if cue.start > duration:
            add_issue(issues, "high", "START_AFTER_MEDIA", str(cue.index), cue.start, cue.end, "字幕起点超出音频时长", cue.text)
        if cue.end > duration + 0.05:
            add_issue(issues, "high", "END_AFTER_MEDIA", str(cue.index), cue.start, cue.end, f"字幕结束超出音频时长 {cue.end-duration:.3f}s", cue.text)
        if cue.duration > 8:
            add_issue(issues, "review", "LONG_DURATION", str(cue.index), cue.start, cue.end, f"单条字幕持续 {cue.duration:.2f}s（风险提示阈值 8s）", cue.text)
        if cue.duration > 0 and cue.duration < 0.15:
            add_issue(issues, "review", "VERY_SHORT_DURATION", str(cue.index), cue.start, cue.end, f"单条字幕仅 {cue.duration*1000:.0f}ms；短促语气词也可能合理", cue.text)
        n = text_chars(cue.text)
        if n == 0 and cue.text.strip():
            add_issue(issues, "review", "PUNCTUATION_ONLY", str(cue.index), cue.start, cue.end, "字幕只有标点或符号", cue.text)
        elif 0 < n <= 2:
            add_issue(issues, "info", "VERY_SHORT_TEXT", str(cue.index), cue.start, cue.end, f"有效字符数 {n}，可能是语气词或识别残片；不自动删除", cue.text)
        if cue.duration > 0 and n > 0:
            count, unit, threshold = reading_rate(cue.text, language, max_cps, max_words_per_second)
            rate = count / cue.duration
            if rate > threshold:
                add_issue(issues, "review", "HIGH_TEXT_RATE", str(cue.index), cue.start, cue.end,
                          f"文本速率 {rate:.2f} {unit}/秒（提示阈值 {threshold:.2f} {unit}/秒；语言配置={language}）", cue.text)
        if cue.duration > 0:
            silent = silence_overlap(cue, silences)
            ratio = silent / cue.duration
            if ratio >= 0.70:
                add_issue(issues, "review", "MOSTLY_SILENCE", str(cue.index), cue.start, cue.end, f"约 {ratio:.0%} 的字幕区间落在静音检测区间；低音量语音也可能被误判", cue.text)
            for edge, label in ((cue.start, "起点"), (cue.end, "终点")):
                if any(s <= edge <= e for s, e in silences):
                    add_issue(issues, "info", "BOUNDARY_IN_SILENCE", str(cue.index), cue.start, cue.end, f"字幕{label}落在静音检测区间，可能需要试听微调；不自动改时间", cue.text)

    active: list[Cue] = []
    for cue in ordered:
        active = [x for x in active if x.end > cue.start]
        for other in active:
            ov = overlap_seconds(other.start, other.end, cue.start, cue.end)
            if ov > 0:
                row = {"cue_a": other.index, "cue_b": cue.index,
                       "start_a": seconds_to_srt(other.start), "end_a": seconds_to_srt(other.end),
                       "start_b": seconds_to_srt(cue.start), "end_b": seconds_to_srt(cue.end),
                       "overlap_ms": round(ov * 1000), "overlap_fraction_shorter": round(ov / max(0.001, min(other.duration, cue.duration)), 4),
                       "text_a": other.text, "text_b": cue.text}
                overlaps.append(row)
                add_issue(issues, "review", "OVERLAP", f"{other.index},{cue.index}", max(other.start, cue.start), min(other.end, cue.end),
                          f"两条字幕重叠 {ov*1000:.0f}ms；重叠比例（较短字幕）{ov/max(0.001,min(other.duration,cue.duration)):.0%}；重叠不等于重复", f"A: {other.text}\nB: {cue.text}")
        active.append(cue)

    for left, right in zip(ordered, ordered[1:]):
        gap = right.start - left.end
        if gap >= 3.0:
            silence_cover = silence_overlap(Cue(0, "", left.end, right.start, ""), silences)
            if silence_cover / max(gap, 0.001) < 0.65:
                add_issue(issues, "info", "LARGE_GAP", f"{left.index},{right.index}", left.end, right.start,
                          f"相邻字幕间隔 {gap:.2f}s，静音检测未覆盖大部分间隔；可能是漏字幕，也可能是正常停顿", f"前: {left.text}\n后: {right.text}")
    return issues, overlaps

def apply_safe_fixes(cues: list[Cue], duration: float) -> tuple[list[Cue], list[dict[str, str]]]:
    """Only format-level corrections with deterministic rationale. Never guess words or timings."""
    out = [replace(c) for c in cues]
    actions: list[dict[str, str]] = []
    # Clamp only end slightly or materially past the media end; preserve valid positive span.
    for cue in out:
        if cue.end > duration and cue.start < duration and duration - cue.start >= 0.04:
            old = cue.end
            cue.end = duration
            actions.append({"cue_index": str(cue.index), "action": "CLAMP_END_TO_MEDIA", "old_start": seconds_to_srt(cue.start),
                            "old_end": seconds_to_srt(old), "new_start": seconds_to_srt(cue.start), "new_end": seconds_to_srt(cue.end),
                            "old_text": cue.text, "new_text": cue.text, "reason": "结束时间超出媒体时长，截到音频结尾"})
    # Merge punctuation-only cue into immediately preceding cue only when the time gap/overlap is <=0.5 sec.
    merged: list[Cue] = []
    for cue in out:
        if is_punctuation_only(cue.text) and merged:
            prev = merged[-1]
            distance = cue.start - prev.end
            if distance <= 0.5 and cue.start >= prev.start:
                old_text = prev.text
                prev.text = (prev.text.rstrip() + cue.text.strip())
                # Do not extend the prior cue's timing: a delayed punctuation token must not inflate duration.
                actions.append({"cue_index": str(cue.index), "action": "MERGE_PUNCTUATION", "old_start": seconds_to_srt(cue.start),
                                "old_end": seconds_to_srt(cue.end), "new_start": seconds_to_srt(prev.start), "new_end": seconds_to_srt(prev.end),
                                "old_text": cue.text, "new_text": prev.text, "reason": f"并入前一条字幕；不延长前一条时间，前文：{old_text}"})
                continue
        merged.append(cue)
    # Reindex after deterministic format-level operations.
    for i, cue in enumerate(merged, 1):
        cue.index = i
    return merged, actions


def apply_decisions(cues: list[Cue], decision_path: Path | None) -> tuple[list[Cue], list[dict[str, str]], set[int]]:
    if not decision_path:
        return cues, [], set()
    if not decision_path.is_file():
        raise FileNotFoundError(f"找不到 decisions 文件：{decision_path}")
    out = [replace(c) for c in cues]
    applied: list[dict[str, str]] = []
    with decision_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_index = {c.index: c for c in out}
    delete_ids: set[int] = set()
    reviewed_ids: set[int] = set()
    seen_decisions: set[int] = set()
    for row_no, row in enumerate(rows, 2):
        raw_id = (row.get("cue_index") or "").strip()
        action = (row.get("action") or "").strip().upper()
        if not raw_id or action in {"", "IGNORE"}:
            continue
        try:
            idx = int(raw_id)
        except ValueError:
            raise ValueError(f"decisions.csv 第 {row_no} 行 cue_index 不是整数：{raw_id}")
        cue = by_index.get(idx)
        if not cue:
            raise ValueError(f"decisions.csv 第 {row_no} 行 cue_index={idx} 不存在；请使用本次输入 SRT 的字幕序号")
        if idx in seen_decisions:
            raise ValueError(f"decisions.csv 中 cue_index={idx} 重复出现，请每条字幕只保留一行决策。")
        seen_decisions.add(idx)
        old = replace(cue)
        if action in {"KEEP", "REVIEWED_KEEP"}:
            reviewed_ids.add(idx)
        elif action == "DELETE":
            reviewed_ids.add(idx)
            delete_ids.add(idx)
        elif action in {"EDIT", "TIMING", "EDIT_TIMING"}:
            reviewed_ids.add(idx)
            if action == "EDIT" and not (row.get("new_text") or "").strip():
                raise ValueError(f"decisions.csv 第 {row_no} 行 action=EDIT，但 new_text 为空。")
            if action in {"TIMING", "EDIT_TIMING"} and not ((row.get("new_start") or "").strip() or (row.get("new_end") or "").strip()):
                raise ValueError(f"decisions.csv 第 {row_no} 行 action=TIMING，但 new_start/new_end 都为空。")
            if (row.get("new_text") or "").strip():
                cue.text = row["new_text"].replace("\\n", "\n")
            if (row.get("new_start") or "").strip():
                cue.start = time_to_seconds(row["new_start"])
            if (row.get("new_end") or "").strip():
                cue.end = time_to_seconds(row["new_end"])
        else:
            raise ValueError(f"decisions.csv 第 {row_no} 行 action 不支持：{action}；支持 KEEP/DELETE/EDIT/TIMING")
        applied.append({"cue_index": str(idx), "action": action, "old_start": seconds_to_srt(old.start), "old_end": seconds_to_srt(old.end),
                        "new_start": seconds_to_srt(cue.start), "new_end": seconds_to_srt(cue.end), "old_text": old.text,
                        "new_text": cue.text, "reason": row.get("reason", "")})
    out = [c for c in out if c.index not in delete_ids]
    remapped_reviewed: set[int] = set()
    for i, cue in enumerate(out, 1):
        old_index = cue.index
        if old_index in reviewed_ids:
            remapped_reviewed.add(i)
        cue.index = i
    return out, applied, remapped_reviewed




def write_runtime_timing(run_dir: Path, rumble_summary: dict[str, Any],
                         plamo_session: Any, plamo_stage_wall_seconds: float,
                         translation_enabled: bool, translation_mode: str) -> Path:
    """Persist cumulative model-use timers for the outer English workflow summary.

    Rumble's resume state already stores cumulative model-load and clip-request
    totals. PLaMo session counters are accumulated here across QA resumes/reruns.
    """
    path = run_dir / "runtime_timing.json"
    previous: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                previous = loaded
        except Exception:
            previous = {}

    def number(value: Any) -> float:
        try:
            return max(0.0, float(value or 0.0))
        except (TypeError, ValueError):
            return 0.0

    rumble_state: dict[str, Any] = {}
    state_path = run_dir / "rumble_resume_state.json"
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                rumble_state = loaded
        except Exception:
            rumble_state = {}
    rumble = {
        "status": str(rumble_summary.get("status") or "unknown"),
        "model_start_seconds_total": max(
            number(rumble_summary.get("server_start_seconds_total")),
            number(rumble_state.get("server_start_seconds_total")),
        ),
        "request_inference_seconds_total": max(
            number(rumble_summary.get("inference_seconds")),
            number(rumble_state.get("inference_seconds_total")),
        ),
        "clips_completed": int(rumble_summary.get("clips_completed") or rumble_state.get("clips_completed") or 0),
        "clips_failed": int(rumble_summary.get("clips_failed") or rumble_state.get("clips_failed") or 0),
    }

    old_plamo = previous.get("plamo", {}) if isinstance(previous.get("plamo"), dict) else {}
    plamo = dict(old_plamo)
    plamo["enabled"] = bool(translation_enabled)
    plamo["status"] = translation_mode if translation_enabled else "disabled"
    # The adapter writes this checkpoint after server startup and every actual
    # uncached request, so timings survive an interrupted translation stage.
    plamo_state: dict[str, Any] = {}
    plamo_state_path = run_dir / "plamo_runtime_timing.json"
    if plamo_state_path.is_file():
        try:
            loaded = json.loads(plamo_state_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                plamo_state = loaded
        except Exception:
            plamo_state = {}
    plamo["server_start_seconds_total"] = max(
        number(old_plamo.get("server_start_seconds_total")),
        number(plamo_state.get("server_start_seconds_total")),
        number(old_plamo.get("server_start_seconds_total")) + number(getattr(plamo_session, "startup_seconds", 0.0)),
    )
    plamo["request_inference_seconds_total"] = max(
        number(old_plamo.get("request_inference_seconds_total")),
        number(plamo_state.get("request_inference_seconds_total")),
        number(old_plamo.get("request_inference_seconds_total")) + number(getattr(plamo_session, "inference_seconds", 0.0)),
    )
    plamo["actual_requests_total"] = max(
        int(old_plamo.get("actual_requests_total") or 0),
        int(plamo_state.get("actual_requests_total") or 0),
        int(old_plamo.get("actual_requests_total") or 0) + int(getattr(plamo_session, "request_count", 0) or 0),
    )
    plamo["stage_wall_seconds_total"] = round(
        number(old_plamo.get("stage_wall_seconds_total")) +
        (max(0.0, plamo_stage_wall_seconds) if translation_enabled else 0.0), 3
    )

    payload = {
        "version": 1,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "rumble": rumble,
        "plamo": plamo,
        "notes": {
            "rumble_request_time": "Successful clip HTTP request latency sum; includes server-side work and request overhead, not pure GPU kernel time.",
            "plamo_request_time": "Uncached llama completion request latency sum; adapter checkpoints each actual request, and cache hits are not counted as model inference.",
            "plamo_stage_wall_time": "Whole PLaMo stage wall time, including server startup, translation/consensus handling and shutdown.",
        },
    }
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")
    temp.replace(path)
    return path


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else ["cue_index", "action", "new_text", "new_start", "new_end", "reason"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stratified_samples(cues: list[Cue], duration: float, count: int, seed: int = 20261204) -> list[Cue]:
    valid = [c for c in cues if c.duration > 0 and c.start < duration and c.end > 0]
    if count <= 0 or not valid:
        return []
    if len(valid) <= count:
        return valid
    rng = random.Random(seed)
    selected: list[Cue] = []
    used: set[int] = set()
    # Divide full recording into equal temporal strata; choose a cue near each stratum center.
    for i in range(count):
        target = duration * (i + 0.5) / count
        candidates = [c for c in valid if c.index not in used]
        if not candidates:
            break
        c = min(candidates, key=lambda x: abs((x.start + x.end) / 2 - target) + rng.random() * 0.001)
        selected.append(c)
        used.add(c.index)
    return selected


def build_clip_jobs(cues: list[Cue], issues: list[Issue], overlaps: list[dict[str, Any]], duration: float,
                    sample_count: int, max_clips: int, context: float) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    def add(start: float, end: float, kind: str, ids: str, reason: str):
        start = max(0.0, start)
        end = min(duration, end)
        if end <= start:
            return
        key = (round(start * 2), round(end * 2), kind)
        if key in seen:
            return
        seen.add(key)
        id_set = set()
        for part in ids.split(","):
            try:
                id_set.add(int(part.strip()))
            except ValueError:
                pass
        expected = " ".join(c.text.replace("\n", " ") for c in cues if (c.index in id_set) or overlap_seconds(c.start, c.end, start, end) > 0)
        jobs.append({"start": start, "end": end, "kind": kind, "cue_ids": ids, "reason": reason, "expected_text": expected})
    priority_codes = {"REPLACEMENT_CHARACTER", "EMPTY_TEXT", "INVALID_TIME", "START_AFTER_MEDIA", "END_AFTER_MEDIA",
                      "LONG_DURATION", "VERY_SHORT_DURATION", "HIGH_TEXT_RATE", "MOSTLY_SILENCE", "PUNCTUATION_ONLY", "LARGE_GAP", "ASR_DISAGREEMENT"}
    for issue in issues:
        if issue.code in priority_codes:
            add(issue.start - context, issue.end + context, "flagged", issue.cue_ids, f"{issue.code}: {issue.detail}")
    for row in overlaps:
        start = min(time_to_seconds(row["start_a"]), time_to_seconds(row["start_b"]))
        end = max(time_to_seconds(row["end_a"]), time_to_seconds(row["end_b"]))
        add(start - context, end + context, "overlap", f"{row['cue_a']},{row['cue_b']}", f"字幕重叠 {row['overlap_ms']}ms")

    issue_jobs = sorted(jobs, key=lambda j: (0 if j["kind"] == "overlap" else 1, j["start"]))
    sample_jobs: list[dict[str, Any]] = []
    # Guarantee temporal coverage: reserve up to sample_count slots for all-recording samples.
    for cue in stratified_samples(cues, duration, sample_count):
        before = len(jobs)
        add(cue.start - context, cue.end + context, "random_sample", str(cue.index), "全片分层抽样（覆盖录音时间轴）")
        if len(jobs) > before:
            sample_jobs.append(jobs[-1])
    if max_clips <= 0:
        # Zero means no cap: check every flagged/overlap clip plus the full stratified sample.
        return issue_jobs + sample_jobs
    sample_quota = min(len(sample_jobs), max_clips)
    issue_quota = max(0, max_clips - sample_quota)
    return issue_jobs[:issue_quota] + sample_jobs[:sample_quota]


def build_full_coverage_jobs(cues: list[Cue], duration: float, chunk_seconds: float = 60.0,
                             overlap_seconds: float = 3.0) -> list[dict[str, Any]]:
    """Partition the entire media timeline into overlapping ASR verification clips."""
    chunk_seconds = max(10.0, float(chunk_seconds))
    overlap_amount = max(0.0, min(float(overlap_seconds), chunk_seconds * 0.25))
    step = max(5.0, chunk_seconds - overlap_amount)
    jobs: list[dict[str, Any]] = []
    start = 0.0
    clip_no = 0
    while start < duration:
        end = min(duration, start + chunk_seconds)
        overlapping = [c for c in cues if max(0.0, min(c.end, end) - max(c.start, start)) > 0]
        cue_ids = ",".join(str(c.index) for c in overlapping)
        expected = " ".join(c.text.replace("\n", " ").strip() for c in overlapping if c.text.strip())
        clip_no += 1
        jobs.append({
            "start": start, "end": end, "kind": "full_coverage",
            "cue_ids": cue_ids, "reason": "全片第二套 ASR 连续覆盖分段 #{:04d}".format(clip_no),
            "expected_text": expected,
        })
        if end >= duration:
            break
        start += step
    return jobs

def extract_clips(jobs: list[dict[str, Any]], clips_dir: Path, audio: Path, ffmpeg: str, stream_index: int = 0) -> list[dict[str, Any]]:
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    started = time.monotonic()
    ok_count = 0
    fail_count = 0
    print(f"开始提取复核音频：共 {len(jobs)} 个片段。", flush=True)
    for i, job in enumerate(jobs, 1):
        name = f"clip_{i:04d}_{job['kind']}_{job['start']:09.3f}.wav"
        output = clips_dir / name
        length = job["end"] - job["start"]
        # V2.12: on resume, reuse a previously extracted clip in the same QA run folder.
        # The parent workflow validates media/SRT fingerprints before reusing this folder.
        minimum_pcm_bytes = max(1000, int(max(0.0, length) * 16000 * 2 * 0.50))
        if output.is_file() and output.stat().st_size >= minimum_pcm_bytes:
            proc = None
            status = "ok"
            ffmpeg_error = ""
        else:
            cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{job['start']:.3f}",
                   "-i", str(audio), "-t", f"{length:.3f}", "-map", f"0:a:{stream_index}", "-vn", "-ac", "1", "-ar", "16000",
                   "-c:a", "pcm_s16le", str(output)]
            proc = run_process(cmd, timeout=None)
            status = "ok" if proc.returncode == 0 and output.is_file() and output.stat().st_size >= minimum_pcm_bytes else "failed"
            ffmpeg_error = proc.stderr[-1000:] if status == "failed" else ""
        manifest.append({"clip_id": i, "file": str(Path("clips") / name), "status": status,
                         "kind": job["kind"], "start": seconds_to_srt(job["start"]), "end": seconds_to_srt(job["end"]),
                         "duration_seconds": f"{length:.3f}", "cue_ids": job["cue_ids"], "reason": job["reason"], "expected_text": job.get("expected_text", ""),
                         "ffmpeg_error": ffmpeg_error})
        if status == "ok": ok_count += 1
        else: fail_count += 1
        if i == 1 or i % 10 == 0 or i == len(jobs):
            print(f"复核音频提取进度：{i}/{len(jobs)}；成功 {ok_count}；失败 {fail_count}；耗时 {time.monotonic()-started:.1f}s。", flush=True)
    return manifest


def clean_translation_prefix(value: str) -> str:
    """Remove only leading translation-language labels, not subtitle content."""
    text = str(value or "").strip()
    label_line = re.compile(
        r"(?im)^\s*(?:(?:【\s*(?:简体中文|中文译文|中文翻译|Chinese(?: translation)?)\s*】|\[\s*(?:简体中文|中文译文|中文翻译|Chinese(?: translation)?)\s*\])\s*[:：]?|(?:简体中文|中文译文|中文翻译|Chinese(?: translation)?)\s*[:：]?)\s*$",
        re.IGNORECASE,
    )
    text = label_line.sub("", text).strip()
    inline_label = re.compile(
        r"^(?:(?:【\s*(?:简体中文|中文译文|中文翻译|Chinese(?: translation)?)\s*】|\[\s*(?:简体中文|中文译文|中文翻译|Chinese(?: translation)?)\s*\])\s*[:：]?|(?:简体中文|中文译文|中文翻译|Chinese(?: translation)?)\s*[:：])\s*",
        re.IGNORECASE,
    )
    for _ in range(3):
        updated = inline_label.sub("", text, count=1).lstrip()
        if updated == text:
            break
        text = updated
    # Also remove standalone label lines in a multi-line translation.
    text = label_line.sub("", text).strip()
    return text


def clean_source_language_prefix(value: str) -> str:
    """Remove explicit English/Japanese language markers from bilingual source text."""
    text = str(value or "").strip()
    names = r"(?:English|英文|英语|Japanese|日本語|日语|日文)"
    bracket_prefix = re.compile(
        rf"^\s*(?:【\s*{names}\s*】|\[\s*{names}\s*\])\s*[:：]?\s*",
        re.IGNORECASE,
    )
    colon_prefix = re.compile(rf"^\s*{names}\s*[:：]\s*", re.IGNORECASE)
    for _ in range(3):
        updated = bracket_prefix.sub("", text, count=1)
        if updated == text:
            updated = colon_prefix.sub("", text, count=1)
        if updated == text:
            lines = text.splitlines()
            # Remove an unbracketed standalone language name only when it is
            # clearly a heading above actual subtitle text, never when it is
            # the cue's only spoken word.
            if len(lines) > 1 and re.fullmatch(names, lines[0].strip(), re.IGNORECASE):
                updated = "\n".join(lines[1:]).strip()
        if updated == text:
            break
        text = updated.strip()
    return text


def write_translation_srt(path: Path, cues: list[Cue], translations: dict[int, str], bilingual: bool = False) -> None:
    output: list[Cue] = []
    for cue in cues:
        zh = clean_translation_prefix(translations.get(cue.index, ""))
        if bilingual:
            source = clean_source_language_prefix(cue.text)
            # Chinese first, followed by the original English/Japanese text.
            # Keep one cue and one shared timestamp range for both languages.
            chinese_line = zh if zh else "【中文译文待生成】"
            body = chinese_line + ("\n" + source if source else "")
        else:
            body = zh if zh else "【翻译失败/未生成】" + cue.text
        output.append(Cue(cue.index, cue.original_id, cue.start, cue.end, body))
    write_srt(path, output)

def write_translation_status(path: Path, rows: list[dict[str, str]], target_lang: str,
                              model_path: str, server_mode: str, error: str = "") -> dict[str, int]:
    counts = Counter(row.get("status", "unknown") for row in rows)
    retried = sum(1 for row in rows if str(row.get("quality_check", "")).startswith("passed_after_retry"))
    summary = {
        "total_cues": len(rows),
        "translated": counts.get("translated", 0),
        "failed": counts.get("failed", 0),
        "suspected_untranslated": counts.get("suspected_untranslated", 0),
        "retried_success": retried,
        "skipped": sum(v for k, v in counts.items() if k.startswith("skipped_")),
        "not_requested": counts.get("not_requested", 0),
    }
    lines = ["本地 PLaMo 翻译状态", "=" * 60,
             f"目标语言：{target_lang}", f"模型：{model_path}", f"运行方式：{server_mode or '未启动'}",
             f"字幕总数：{summary['total_cues']}", f"翻译成功：{summary['translated']}",
             f"重试后成功：{summary['retried_success']}",
             f"疑似未翻译：{summary['suspected_untranslated']}",
             f"翻译失败：{summary['failed']}", f"跳过：{summary['skipped']}",
             f"未请求：{summary['not_requested']}"]
    if error:
        lines += ["", "错误/说明：", error]
    lines += ["", "注意：疑似未翻译项目不会被当作成功译文写入双语 SRT；请查看 translation_suspects.csv。",
              "说明：自动检测依据源文回显和源语言字符残留等启发式规则，不能替代语义审校；日文汉字与中文汉字相同的内容无法仅凭字符可靠区分。",
              "中文译文用于辅助理解和筛查，不是原始语音转写的真值；不要用译文覆盖原文字幕。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return summary


def _issue_cue_ids(issue: Issue) -> set[int]:
    ids: set[int] = set()
    for part in str(issue.cue_ids).split(","):
        try:
            ids.add(int(part.strip()))
        except (TypeError, ValueError):
            continue
    return ids


def build_auto_assessment(validation: dict[str, Any], issues: list[Issue], overlaps: list[dict[str, Any]],
                          review_rows: list[dict[str, Any]], manifest: list[dict[str, Any]],
                          translation_rows: list[dict[str, str]], asr_rows: list[dict[str, str]],
                          parse_errors: list[dict[str, str]], language_label: str,
                          asr_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generate a deterministic, plain-Chinese reading of the run results.

    This interprets program checks and model outputs; it does not claim to verify
    the actual spoken words without an independent ASR or human listening.
    """
    auto = validation.get("auto_output", {})
    high_ids: set[int] = set()
    review_ids: set[int] = set()
    info_ids: set[int] = set()
    code_cues: dict[str, set[int]] = defaultdict(set)
    code_hits: Counter[str] = Counter()
    for issue in issues:
        ids = _issue_cue_ids(issue)
        code_hits[issue.code] += 1
        code_cues[issue.code].update(ids)
        if issue.severity == "high":
            high_ids.update(ids)
        elif issue.severity == "review":
            review_ids.update(ids)
        elif issue.severity == "info":
            info_ids.update(ids)

    review_only_ids = review_ids - high_ids
    review_cue_total = len(review_rows)
    translation_statuses = Counter((r.get("status") or "unknown") for r in translation_rows)
    translated = translation_statuses.get("translated", 0)
    translation_failed = translation_statuses.get("failed", 0)
    translation_suspected = translation_statuses.get("suspected_untranslated", 0)
    translation_skipped = sum(v for k, v in translation_statuses.items() if k.startswith("skipped"))
    translation_total = len(translation_rows)
    translation_attempted = translated + translation_failed + translation_suspected
    translation_pct = (translated / translation_attempted * 100.0) if translation_attempted else 0.0
    clip_ok = [m for m in manifest if m.get("status") == "ok"]
    clip_fail = [m for m in manifest if m.get("status") != "ok"]
    random_clips = [m for m in manifest if m.get("status") == "ok" and m.get("kind") == "random_sample"]
    flagged_clips = [m for m in manifest if m.get("status") == "ok" and m.get("kind") != "random_sample"]
    asr_summary = asr_summary or validation.get("asr_summary", {}) or {}
    completed_asr_rows = [r for r in asr_rows if r.get("status") == "completed"]
    asr_failed_rows = [r for r in asr_rows if r.get("status") != "completed"]
    asr_low = []
    asr_moderate = []
    for row in completed_asr_rows:
        try:
            ratio = float(row.get("text_similarity_ratio", "0"))
        except (TypeError, ValueError):
            ratio = 0.0
        if ratio < 0.40:
            asr_low.append(row)
        elif ratio < 0.70:
            asr_moderate.append(row)

    if parse_errors or auto.get("status") != "PASS":
        status_code = "BLOCKED"
        status_label = "结构检查未通过"
        headline = "当前候选字幕尚不能作为结构完整的输出文件。"
    elif high_ids:
        status_code = "ACTION_REQUIRED"
        status_label = "存在高优先级问题"
        headline = f"字幕文件结构可解析，但有 {len(high_ids)} 条字幕存在高优先级异常，需要先处理。"
    else:
        status_code = "CANDIDATE_READY"
        status_label = "自动候选版已生成"
        headline = "结构检查通过，已生成可用的自动候选字幕；剩余提示不等于确定错误。"

    actions: list[str] = []
    if status_code == "BLOCKED":
        actions.append("先处理 SRT 解析错误或时间轴结构错误；在这些问题解决前，不要把候选字幕当作完整候选版。")
    elif high_ids:
        ids_preview = ", ".join(str(x) for x in sorted(high_ids)[:20])
        suffix = "等" if len(high_ids) > 20 else ""
        actions.append(f"优先检查高优先级字幕编号：{ids_preview}{suffix}。这些项目涉及空文本、乱码或非法/越界时间等结构性问题。")
    else:
        actions.append("结构验证已通过；可以把自动候选字幕作为当前最佳自动候选版使用，不需要逐行阅读所有规则信号。")

    if review_cue_total:
        by_code = []
        for code, ids in sorted(code_cues.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if code in {"OVERLAP", "ASR_DISAGREEMENT"} or not ids:
                continue
            if code in {"LONG_DURATION", "VERY_SHORT_DURATION", "HIGH_TEXT_RATE", "MOSTLY_SILENCE", "PUNCTUATION_ONLY"}:
                by_code.append(f"{code} {len(ids)} 条")
        if by_code:
            actions.append(f"普通风险提示共涉及 {len(review_only_ids)} 条字幕；主要类型：{'、'.join(by_code[:5])}。这些是复核线索，不表示字幕必然错误。")
        else:
            actions.append(f"有 {review_cue_total} 条字幕被列入复核清单。请优先看高优先级项目；短语气词、静音边界和重叠本身不能直接判错。")
    else:
        actions.append("没有 high/review 级别的字幕进入复核清单；仍建议保留全片抽样记录。")

    if overlaps:
        actions.append(f"检测到 {len(overlaps)} 对时间重叠。重叠不等于重复，程序不会只凭时间重叠自动删除；只有独立识别证据充分时才能进一步判定。")
    review_preview = []
    for row in sorted(review_rows, key=lambda r: (int(r.get("priority", 9) or 9), int(r.get("cue_index", 0) or 0)))[:15]:
        review_preview.append({
            "cue_index": str(row.get("cue_index", "")),
            "priority": str(row.get("priority", "")),
            "start": str(row.get("start", "")),
            "end": str(row.get("end", "")),
            "codes": str(row.get("codes", "")),
            "text": str(row.get("text", "")),
        })
    if review_preview:
        preview_ids = "、".join(x["cue_index"] for x in review_preview if x["cue_index"])
        actions.append(f"优先查看的字幕编号（最多列出 15 条）：{preview_ids}。这些编号也会显示在 HTML 的待复核清单中，并尽可能附有中文释义。")

    if translation_total:
        if translation_failed or translation_suspected:
            actions.append(f"中文辅助翻译确认成功 {translated}/{translation_total} 条（已请求项成功率 {translation_pct:.1f}%）；失败 {translation_failed} 条，疑似漏译 {translation_suspected} 条。请查看 translation_failures.csv、translation_suspects.csv。")
        else:
            actions.append(f"中文辅助翻译成功 {translated}/{translation_total} 条（{translation_pct:.1f}%）；程序未检测到明显源语言残留，但字符检测不能证明每句语义都准确。")
    else:
        actions.append("本轮没有生成中文辅助翻译；如果你不熟悉源语言，建议启用本地翻译模块后再查看报告。")

    if completed_asr_rows:
        provider = str(asr_summary.get("provider", "第二套 ASR"))
        actions.append(f"独立 ASR（{provider}）成功检查 {len(completed_asr_rows)} 个音频片段，其中低相似度 {len(asr_low)} 个、中等相似度 {len(asr_moderate)} 个；这些差异是重点复核线索，不直接把第二套 ASR 当作标准答案。")
    elif asr_summary.get("status") == "failed":
        actions.append(f"第二套 ASR 启动或运行失败：{asr_summary.get('error') or '详见 rumble_status.txt'}。本轮仍完成结构、时间、静音和翻译检查，但没有完成独立语音内容交叉验证。")
    else:
        actions.append("本轮未执行独立第二套 ASR。程序完成了结构、时间、静音和翻译检查，但没有通过第二个识别模型验证实际说话内容。")
    if asr_failed_rows:
        actions.append(f"另有 {len(asr_failed_rows)} 个音频片段未能完成 Rumble 识别；详见 asr_second_opinion.csv 和 rumble_status.txt。")

    if clip_fail:
        actions.append(f"有 {len(clip_fail)} 个音频片段提取失败；请检查 clip_manifest.csv 和 FFmpeg 日志。")
    if random_clips:
        actions.append(f"已从全片时间轴分层抽取 {len(random_clips)} 个样本；这用于抽查覆盖，不代表每条字幕都已验证。")
    else:
        actions.append("没有成功提取全片分层样本；请检查 sample_count、max_clips 和 FFmpeg 状态。")

    return {
        "status_code": status_code,
        "status_label": status_label,
        "headline": headline,
        "language_label": language_label,
        "auto_srt": auto.get("path", "") if auto.get("status") == "PASS" else "",
        "auto_validation": auto.get("status", "UNKNOWN"),
        "cue_count": auto.get("parsed_cues", 0),
        "parse_errors": len(parse_errors),
        "invalid_time_count": auto.get("invalid_time_count", 0),
        "high_cue_count": len(high_ids),
        "review_cue_count": review_cue_total,
        "info_cue_count": len(info_ids),
        "overlap_pairs": len(overlaps),
        "translation_total": translation_total,
        "translation_attempted": translation_attempted,
        "translation_success": translated,
        "translation_failed": translation_failed,
        "translation_suspected_untranslated": translation_suspected,
        "translation_skipped": translation_skipped,
        "translation_percent": round(translation_pct, 1),
        "clips_success": len(clip_ok),
        "clips_failed": len(clip_fail),
        "random_samples": len(random_clips),
        "flagged_clips": len(flagged_clips),
        "asr_checked": len(completed_asr_rows),
        "asr_failed": len(asr_failed_rows),
        "asr_provider": str(asr_summary.get("provider", "")),
        "asr_status": str(asr_summary.get("status", "not_requested")),
        "asr_low_similarity": len(asr_low),
        "asr_moderate_similarity": len(asr_moderate),
        "code_cue_counts": {code: len(ids) for code, ids in sorted(code_cues.items())},
        "review_preview": review_preview,
        "actions": actions,
    }


def write_auto_assessment(run_dir: Path, assessment: dict[str, Any]) -> Path:
    lines = [
        "自动检查判读与建议", "=" * 68,
        f"总体状态：{assessment['status_label']}（{assessment['status_code']}）",
        assessment["headline"],
        f"语言/文字系统：{assessment['language_label']}",
        f"结构验证：{assessment['auto_validation']}；字幕数：{assessment['cue_count']}；解析错误：{assessment['parse_errors']}；无效时间：{assessment['invalid_time_count']}",
        f"高优先级字幕：{assessment['high_cue_count']}；待复核字幕：{assessment['review_cue_count']}；提示类字幕：{assessment['info_cue_count']}；重叠对：{assessment['overlap_pairs']}",
        "优先字幕编号：" + ("、".join(x["cue_index"] for x in assessment.get("review_preview", []) if x.get("cue_index")) or "无"),
        (f"中文翻译：{assessment['translation_success']}/{assessment['translation_total']} 成功（已尝试项成功率 {assessment['translation_percent']:.1f}%）；疑似漏译：{assessment.get('translation_suspected_untranslated', 0)}；失败：{assessment['translation_failed']}；跳过：{assessment['translation_skipped']}"
         if assessment['translation_total'] else "中文翻译：未启用或本轮没有翻译记录"),
        f"音频片段：成功 {assessment['clips_success']}；失败 {assessment['clips_failed']}；全片抽样 {assessment['random_samples']}；异常片段 {assessment['flagged_clips']}",
        f"第二套 ASR（{assessment.get('asr_provider') or '未启用'}）：状态 {assessment.get('asr_status', 'unknown')}；成功检查 {assessment['asr_checked']} 段；失败 {assessment.get('asr_failed', 0)}；低相似度 {assessment['asr_low_similarity']}；中等相似度 {assessment['asr_moderate_similarity']}",
        "", "系统自动给出的下一步建议：",
    ]
    lines.extend(f"{i}. {item}" for i, item in enumerate(assessment["actions"], 1))
    lines += [
        "", "判读边界：",
        "- 本判读根据 SRT 结构规则、音频静音/时间特征、机器翻译和可选第二套 ASR 生成。",
        "- 中文翻译可帮助理解，但不能证明原文转写正确。",
        "- 未启用第二套 ASR 时，实际说话内容没有经过独立模型交叉验证。",
        "- 自动候选版是安全规则修复后的最佳候选，不等同于逐词人工听验。",
    ]
    out = run_dir / "AUTO_ASSESSMENT.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    (run_dir / "auto_assessment.json").write_text(json.dumps(assessment, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    return out


def make_html(run_dir: Path, audio: Path, srt: Path, metadata: dict[str, Any], cues: list[Cue], issues: list[Issue],
              overlaps: list[dict[str, Any]], manifest: list[dict[str, Any]], encoding: str, silences: list[tuple[float, float]],
              asr_rows: list[dict[str, str]] | None = None, final_path: Path | None = None,
              auto_final_path: Path | None = None, language_label: str = "未指定",
              review_rows: list[dict[str, Any]] | None = None,
              validation: dict[str, Any] | None = None,
              translation_rows: list[dict[str, str]] | None = None,
              assessment: dict[str, Any] | None = None,
              consensus_rows: list[dict[str, str]] | None = None,
              final_srt_path: Path | None = None,
              consensus_summary: dict[str, Any] | None = None,
              cue_candidate_rows: list[dict[str, Any]] | None = None) -> str:
    sev_rank = {"high": 0, "review": 1, "info": 2}
    issue_rows = sorted(issues, key=lambda x: (sev_rank.get(x.severity, 9), x.start))
    issue_html = "".join(f"<tr><td>{html.escape(i.severity)}</td><td>{html.escape(i.code)}</td><td>{html.escape(i.cue_ids)}</td><td>{seconds_to_srt(i.start)}–{seconds_to_srt(i.end)}</td><td>{html.escape(i.detail)}</td><td>{html.escape(i.text)}</td></tr>" for i in issue_rows)
    overlap_html = "".join(f"<tr><td>{r['cue_a']} / {r['cue_b']}</td><td>{html.escape(str(r['overlap_ms']))} ms</td><td>{html.escape(r['text_a'])}</td><td>{html.escape(r['text_b'])}</td></tr>" for r in overlaps)
    assessment = assessment or {}
    subtitle_names = subtitle_output_names(audio)
    cue_map = {str(c.index): c for c in cues}
    translation_rows = translation_rows or []
    translation_map = {str(r.get("cue_index", "")): str(r.get("translation_zh", "")) for r in translation_rows}
    clip_html = []
    for item in manifest:
        cue_id_list = [x.strip() for x in str(item.get("cue_ids", "")).split(",") if x.strip()]
        source_ref = " | ".join(cue_map[cid].text.replace("\n", " ") for cid in cue_id_list if cid in cue_map)
        chinese_ref = " | ".join(translation_map.get(cid, "") for cid in cue_id_list if translation_map.get(cid, ""))
        if item.get("status") != "ok":
            clip_html.append(f"<tr id='clip-{item['clip_id']}'><td>{item['clip_id']}</td><td>{html.escape(item['kind'])}</td><td>{html.escape(item['start'])}–{html.escape(item['end'])}</td><td>{html.escape(item['reason'])}</td><td>{html.escape(source_ref)}</td><td>{html.escape(chinese_ref)}</td><td>提取失败</td></tr>")
        else:
            src = html.escape(item["file"], quote=True)
            clip_html.append(f"<tr id='clip-{item['clip_id']}'><td>{item['clip_id']}</td><td>{html.escape(item['kind'])}</td><td>{html.escape(item['start'])}–{html.escape(item['end'])}</td><td>{html.escape(item['reason'])}</td><td>{html.escape(source_ref)}</td><td>{html.escape(chinese_ref)}</td><td><audio controls preload='none' src='{src}'></audio></td></tr>")
    review_rows = review_rows or []
    validation = validation or {}
    auto_validation = validation.get("auto_output", {})
    cue_clip_links: dict[str, list[int]] = defaultdict(list)
    for clip_item in manifest:
        if clip_item.get("status") != "ok":
            continue
        for cue_id in str(clip_item.get("cue_ids", "")).split(","):
            cue_id = cue_id.strip()
            if cue_id:
                cue_clip_links[cue_id].append(int(clip_item["clip_id"]))
    review_html_parts = []
    for r in review_rows:
        cue_id = str(r.get("cue_index", ""))
        clip_ids = sorted(set(cue_clip_links.get(cue_id, [])))
        listen_links = "、".join(f"<a href='#clip-{cid}'>片段 {cid}</a>" for cid in clip_ids) or "无对应片段（可查看全片抽样）"
        review_html_parts.append(
            f"<tr><td>{html.escape(cue_id)}</td><td>{html.escape(str(r.get('priority','')))}</td>"
            f"<td>{html.escape(str(r.get('severity','')))}</td><td>{html.escape(str(r.get('start','')))}–{html.escape(str(r.get('end','')))}</td>"
            f"<td>{html.escape(str(r.get('codes','')))}</td><td>{html.escape(str(r.get('text','')))}</td>"
            f"<td>{html.escape(translation_map.get(cue_id, ''))}</td>"
            f"<td>{html.escape(str(r.get('details','')))}</td><td>{listen_links}</td></tr>"
        )
    review_html_rows = "".join(review_html_parts)
    validation_banner = (
        f"<div class='status'><b>结构验证：{html.escape(str(auto_validation.get('status','UNKNOWN')))}</b>；"
        f"字幕 {html.escape(str(auto_validation.get('parsed_cues',0)))}/{html.escape(str(auto_validation.get('expected_cues',0)))}；"
        f"解析错误 {html.escape(str(auto_validation.get('parse_errors',0)))}；"
        f"无效/越界时间 {html.escape(str(auto_validation.get('invalid_time_count',0)))}；"
        f"待复核字幕 {len(review_rows)} 条；重叠对 {len(overlaps)} 组。</div>"
    )
    assessment_actions = assessment.get("actions", [])
    assessment_status = html.escape(str(assessment.get("status_label", "未生成自动判读")))
    assessment_headline = html.escape(str(assessment.get("headline", "")))
    assessment_metrics = "".join(
        f"<div class='tile'><b>{html.escape(str(value))}</b><span>{html.escape(str(label))}</span></div>"
        for label, value in [
            ("高优先级字幕", assessment.get("high_cue_count", 0)),
            ("待复核字幕", assessment.get("review_cue_count", 0)),
            ("时间重叠对", assessment.get("overlap_pairs", len(overlaps))),
            ("中文翻译成功率", f"{assessment.get('translation_percent', 0):.1f}%" if assessment.get("translation_total", 0) else "未启用"),
            ("全片抽样片段", assessment.get("random_samples", 0)),
        ]
    )
    assessment_actions_html = "".join(f"<li>{html.escape(str(x))}</li>" for x in assessment_actions)
    preview_rows_html = "".join(
        f"<tr><td>{html.escape(str(r.get('cue_index','')))}</td>"
        f"<td>{html.escape(str(r.get('start','')))}–{html.escape(str(r.get('end','')))}</td>"
        f"<td>{html.escape(str(r.get('codes','')))}</td>"
        f"<td>{html.escape(str(r.get('text','')))}</td>"
        f"<td>{html.escape(translation_map.get(str(r.get('cue_index','')),''))}</td></tr>"
        for r in assessment.get("review_preview", [])
    )
    preview_table_html = ("<h3>建议优先关注的字幕（最多 15 条）</h3><table><tr><th>字幕</th><th>时间</th><th>问题类型</th><th>原文</th><th>简体中文参考</th></tr>" + preview_rows_html + "</table>") if preview_rows_html else "<p>没有 high/review 项目需要优先关注。</p>"
    assessment_html = (
        "<section id='auto-assessment' class='assessment'><h2>系统自动判读：你现在需要看什么？</h2>"
        f"<h3>{assessment_status}</h3><p><b>{assessment_headline}</b></p>"
        f"<div class='tiles'>{assessment_metrics}</div><ol>{assessment_actions_html}</ol>{preview_table_html}"
        "<p class='small'>本节由规则、时间/静音分析、翻译状态和可选第二套 ASR 自动汇总。它不会把机器翻译或结构 PASS 当作逐词正确的证明。</p>"
        "<p><a href='AUTO_ASSESSMENT.txt'>下载自动判读摘要</a> · <a href='auto_assessment.json'>查看机器可读判读结果</a></p></section>"
    )
    asr_html = ""
    if asr_rows:
        asr_html = ("<section id='asr'><h2>第二套 ASR：Rumble-2-Flash 交叉核对</h2>"
            "<p>Rumble 通过本机 CrispASR Vulkan 服务识别抽取的音频片段。相似度低表示两套结果存在差异，应结合中文参考和音频上下文判断；程序不会用 Rumble 结果直接覆盖原字幕。</p>"
            "<p><a href='asr_second_opinion.csv'>下载 ASR 对照 CSV</a> · <a href='asr_consensus_review.csv'>双 ASR 中文对照</a> · <a href='revision_suggestions.csv'>修订建议</a> · <a href='rumble_status.txt'>查看 Rumble 运行状态</a> · <a href='rumble_server.log'>查看服务日志</a></p>"
            "<table><tr><th>片段</th><th>状态</th><th>语言</th><th>SRT 对照文本</th><th>Rumble 识别</th><th>文本相似度</th><th>错误</th></tr>" + "".join(
                f"<tr><td>{html.escape(str(r.get('clip_id','')))}</td><td>{html.escape(str(r.get('status','')))}</td><td>{html.escape(str(r.get('detected_language','')))}</td><td>{html.escape(str(r.get('srt_expected_text','')))}</td><td>{html.escape(str(r.get('asr_text','')))}</td><td>{html.escape(str(r.get('text_similarity_ratio','')))}</td><td>{html.escape(str(r.get('error','')))}</td></tr>" for r in asr_rows
            ) + "</table><p>说明：交叉验证覆盖本轮成功提取并送检的音频片段；不等于对 SRT 每一条字幕逐条重新识别。差异只作为复核提示。</p></section>")
    translation_html = ""
    if translation_rows:
        translation_table_rows = []
        for row in translation_rows:
            translation_table_rows.append(
                f"<tr><td>{html.escape(str(row.get('cue_index','')))}</td>"
                f"<td>{html.escape(str(row.get('start','')))}–{html.escape(str(row.get('end','')))}</td>"
                f"<td>{html.escape(str(row.get('source_text','')))}</td>"
                f"<td>{html.escape(str(row.get('translation_zh','')))}</td>"
                f"<td>{html.escape(str(row.get('status','')))}</td>"
                f"<td>{html.escape(str(row.get('attempts','')))}</td>"
                f"<td>{html.escape(str(row.get('quality_check','')))}</td></tr>"
            )
        translation_html = ("<section id='translations'><h2>逐条简体中文辅助翻译</h2>"
            "<p>译文由本地 PLaMo 模型生成，用于帮助理解字幕语境；不是 ASR 真值，不会替换原文。"
            "空译文、疑似保留日文的内容会自动重试；无法确认的项目不会冒充成功译文，并会列入疑似漏译清单。</p>"
            "<p><a href='translations_zh.csv'>下载逐条翻译 CSV</a> · "
            "<a href='translation_failures.csv'>下载翻译失败/疑似漏译/未请求清单</a> · "
            "<a href='translation_suspects.csv'>下载疑似漏译清单</a> · "
            f"<a href='{html.escape(subtitle_names['translation'], quote=True)}'>下载 {html.escape(subtitle_names['translation'])}</a> · "
            f"<a href='{html.escape(subtitle_names['bilingual'], quote=True)}'>下载 {html.escape(subtitle_names['bilingual'])}</a> · "
            f"<a href='{html.escape(subtitle_names['final_translation'], quote=True)}'>下载 {html.escape(subtitle_names['final_translation'])}</a> · "
            f"<a href='{html.escape(subtitle_names['final_bilingual'], quote=True)}'>下载 {html.escape(subtitle_names['final_bilingual'])}</a></p>"
            "<table><tr><th>字幕</th><th>时间</th><th>原文</th><th>简体中文</th><th>状态</th><th>尝试次数</th><th>质量检查</th></tr>"
            + "".join(translation_table_rows) + "</table></section>")
    consensus_rows = consensus_rows or []
    consensus_summary = consensus_summary or {}
    consensus_html = ""
    if consensus_rows:
        consensus_body = "".join(
            f"<tr><td>{html.escape(str(r.get('clip_id','')))}</td>"
            f"<td>{html.escape(str(r.get('clip_start','')))}–{html.escape(str(r.get('clip_end','')))}</td>"
            f"<td>{html.escape(str(r.get('source_text','')))}</td>"
            f"<td>{html.escape(str(r.get('source_text_zh','')))}</td>"
            f"<td>{html.escape(str(r.get('rumble_text','')))}</td>"
            f"<td>{html.escape(str(r.get('rumble_text_zh','')))}</td>"
            f"<td>{html.escape(str(r.get('source_text_similarity','')))}</td>"
            f"<td>{html.escape(str(r.get('chinese_surface_similarity','')))}</td>"
            f"<td>{html.escape(str(r.get('classification','')))}<br>{html.escape(str(r.get('recommendation','')))}</td></tr>"
            for r in consensus_rows
        )
        consensus_html = (
            "<section id='consensus'><h2>双 ASR + 双中文译文交叉意见</h2>"
            "<p>每个片段的原始 SRT 文字和 Rumble 替代文字均单独翻译成简体中文。原文相似度与中文译文字符串相似度均为筛查指标，不是模型正确率或真正的语义评分。上下文只帮助理解，不能证明某个词一定正确。</p>"
            f"<div class='tiles'><div class='tile'><b>{html.escape(str(consensus_summary.get('clips_translated_both',0)))}</b><span>两版中文均翻译成功</span></div>"
            f"<div class='tile'><b>{html.escape(str(consensus_summary.get('high_agreement',0)))}</b><span>原文高度一致</span></div>"
            f"<div class='tile'><b>{html.escape(str(consensus_summary.get('strong_disagreement',0)))}</b><span>明显分歧片段</span></div>"
            f"<div class='tile'><b>{html.escape(str(consensus_summary.get('auto_repaired_corrupt_cues',0)))}</b><span>受损字幕自动恢复</span></div></div>"
            "<p><a href='asr_consensus_review.csv'>下载双 ASR 中文对照</a> · <a href='revision_suggestions.csv'>下载自动修订建议</a> · <a href='cue_revision_candidates.csv'>下载字幕级 Rumble 候选</a> · <a href='final_decisions.csv'>下载最终修改记录</a></p>"
            "<table><tr><th>片段</th><th>时间</th><th>原始 ASR 文本</th><th>原始中文</th><th>Rumble 文本</th><th>Rumble 中文</th><th>原文相似度</th><th>中文表面相似度</th><th>分类/建议</th></tr>"
            + consensus_body + "</table>"
            "<p class='small'>自动替换只允许用于：原字幕为空或含 U+FFFD，且 Rumble 的 verbose_json 时间戳片段能够唯一映射并覆盖该字幕至少 75%。其它模型分歧只生成建议，不自动选择 Rumble 作为真值。</p></section>"
        )
    cue_candidate_rows = cue_candidate_rows or []
    cue_consensus_html = ""
    if cue_candidate_rows:
        candidate_body = "".join(
            f"<tr><td>{html.escape(str(r.get('cue_index','')))}</td>"
            f"<td>{html.escape(str(r.get('start','')))}–{html.escape(str(r.get('end','')))}</td>"
            f"<td>{html.escape(str(r.get('original_text','')))}<br><span class='small'>{html.escape(str(r.get('original_text_zh','')))}</span></td>"
            f"<td>{html.escape(str(r.get('rumble_candidate_text','')))}<br><span class='small'>{html.escape(str(r.get('rumble_candidate_zh','')))}</span></td>"
            f"<td>{html.escape(str(r.get('text_similarity','')))}</td>"
            f"<td>{html.escape(str(r.get('chinese_surface_similarity','')))}</td>"
            f"<td>{html.escape(str(r.get('action','')))}<br>{html.escape(str(r.get('reason','')))}</td></tr>"
            for r in cue_candidate_rows
        )
        cue_consensus_html = (
            "<section id='cue-consensus'><h2>字幕级 Rumble 替代识别、中文对照与修订建议</h2>"
            "<p>下表只包含有时间戳且可唯一映射到单条字幕的 Rumble 片段。初始文本和 Rumble 候选分别翻译为中文，并附带相邻字幕上下文。程序只自动修复空白/乱码且时间覆盖充分的字幕；正常文字分歧只建议，不自动替换。</p>"
            "<p><a href='cue_revision_candidates.csv'>下载所有字幕级候选</a> · <a href='revision_suggestions.csv'>下载修订建议</a> · <a href='final_decisions.csv'>下载最终决策记录</a></p>"
            "<table><tr><th>字幕</th><th>时间</th><th>初始 ASR 原文 / 中文</th><th>Rumble 候选 / 中文</th><th>原文相似度</th><th>中文表面相似度</th><th>系统建议</th></tr>"
            + candidate_body + "</table></section>"
        )
    tiles = [("音频时长", f"{metadata['duration']/60:.1f} 分钟"), ("字幕条数", str(len(cues))),
             ("异常/复核条目", str(len(issues))), ("重叠字幕对", str(len(overlaps))),
             ("静音区间", str(len(silences))), ("抽取音频片段", str(sum(1 for x in manifest if x.get('status') == 'ok')))]
    tile_html = "".join(f"<div class='tile'><b>{html.escape(v)}</b><span>{html.escape(k)}</span></div>" for k, v in tiles)
    auto_html = f"<p><b>确定性自动修复版（{html.escape(subtitle_names['auto'])}）：</b><code>{html.escape(str(auto_final_path))}</code></p>" if auto_final_path else "<p><b>自动候选版：因输入 SRT 存在无法解析的字幕块，未生成完整文件；请先修复 parse_issues.csv。</p>"
    final_html = f"<p><b>最终候选版（{html.escape(subtitle_names['final'])}）：</b><code>{html.escape(str(final_srt_path))}</code></p>" if final_srt_path else "<p><b>最终候选版：</b>未通过结构验证，因此未生成。</p>"
    verified_html = f"<p><b>抽样确认版（{html.escape(subtitle_names['verified'])}）：</b><code>{html.escape(str(final_path))}</code></p>" if final_path else "<p><b>抽样确认版：</b>本轮未生成。只有用户明确确认已试听样本，且不存在未处理的结构性 high 问题时才会生成。</p>"
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Audio-SRT QA 报告</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1250px;margin:28px auto;padding:0 18px;color:#1f2937;line-height:1.55}}h1{{font-size:26px}}h2{{margin-top:34px;border-bottom:1px solid #ddd;padding-bottom:8px}}.meta{{color:#5b6472;font-size:13px;overflow-wrap:anywhere}}.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}}.tile{{background:#f3f6f9;border-radius:10px;padding:16px;display:flex;flex-direction:column}}.tile b{{font-size:22px}}.tile span{{color:#657184;font-size:13px}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0}}th,td{{border:1px solid #d9dee5;padding:8px;text-align:left;vertical-align:top}}th{{background:#f3f6f9}}td{{overflow-wrap:anywhere}}audio{{width:250px;max-width:100%}}.note{{background:#fff7e6;padding:12px;border-left:4px solid #d97706}}.status{{background:#eaf7ee;border-left:4px solid #15803d;padding:14px;margin:16px 0;border-radius:6px}}.assessment{{background:#f3f7ff;border:1px solid #c9d8f2;padding:16px 18px;border-radius:10px;margin:18px 0}}.assessment h2{{margin-top:0}}.assessment h3{{margin-bottom:6px}}.nav a{{margin-right:14px}}.small{{font-size:12px;color:#5b6472}}code{{background:#f3f4f6;padding:2px 4px}}</style></head><body>
<h1>通用音频—SRT 质量检查报告</h1><p class='meta'>音频/媒体：{html.escape(str(audio))}<br>SRT：{html.escape(str(srt))}<br>音频格式：{html.escape(str(metadata['format'].get('format_name','')))}；编码识别：{html.escape(encoding)}<br>语言/文字策略：{html.escape(language_label)}<br>运行目录：{html.escape(str(run_dir))}</p>
<div class='tiles'>{tile_html}</div>
{validation_banner}
{assessment_html}
<p class='nav'><a href='#translations'>跳转到中文辅助翻译</a><a href='#review'>跳转到待复核清单</a><a href='#samples'>跳转到音频试听</a><a href='#asr'>跳转到 Rumble 交叉核对</a><a href='#consensus'>跳转到双 ASR 中文建议</a><a href='#cue-consensus'>跳转到字幕级修订</a><a href='rumble_status.txt'>Rumble 状态</a><a href='rumble_sampling_summary.txt'>Rumble 抽样摘要</a><a href='rumble_sampling_plan.csv'>Rumble 抽样计划 CSV</a><a href='rumble_server.log'>Rumble 日志</a><a href='AUTO_ASSESSMENT.txt'>自动判读摘要</a><a href='validation_summary.txt'>结构验证摘要</a><a href='review_required.csv'>下载复核 CSV</a><a href='START_HERE.txt'>打开本轮操作摘要</a></p>
<p class='note'><b>Rumble 抽样：</b>本轮复核窗口与覆盖比例见 <code>rumble_sampling_summary.txt</code>；VAD/时间戳缺口只是风险线索，不是漏词真值。低风险随机窗口用于监控抽样盲区，不能证明视频完全无漏听。</p><p class='note'><b>重要：</b>异常数量是规则命中次数，不等于错误字幕条数。<code>{html.escape(subtitle_names['final'])}</code> 是保守策略生成的最终候选；两套 ASR 分歧和中文译文用于辅助判断，不把任一模型当作真值。FFmpeg/静音检测不能单独判断说话内容。</p>
<section id='review'><h2>待复核清单（自动汇总）</h2><p>以下表格直接汇总 <code>review_required.csv</code>；不必再手动打开 CSV。按字幕编号去重，同一条字幕的多个问题合并显示。</p><table><tr><th>字幕</th><th>优先级</th><th>级别</th><th>时间</th><th>问题类型</th><th>原文</th><th>简体中文</th><th>原因</th><th>试听</th></tr>{review_html_rows or '<tr><td colspan=9>没有待复核字幕</td></tr>'}</table></section>
{translation_html}
{consensus_html}
{cue_consensus_html}
<section><h2>异常与待复核信号明细</h2><table><tr><th>级别</th><th>类型</th><th>字幕编号</th><th>时间</th><th>说明</th><th>文本</th></tr>{issue_html}</table></section>
<section><h2>重叠字幕对</h2><table><tr><th>字幕编号</th><th>重叠时长</th><th>A 文本</th><th>B 文本</th></tr>{overlap_html}</table></section>
<section id='samples'><h2>音频抽样与异常片段</h2><p>直接试听；片段包含字幕前后上下文，可用来判断语音内容和切分边界。</p><table><tr><th>片段</th><th>类型</th><th>音频时间</th><th>抽样原因</th><th>对应原文</th><th>简体中文参考</th><th>播放</th></tr>{''.join(clip_html)}</table></section>
{asr_html}
<section><h2>自动输出</h2>{auto_html}{final_html}{verified_html}</section>
<section><h2>本轮怎样完成检查</h2><ol><li>结构验证由程序自动执行，结果显示在页面顶部，同时写入 <code>validation_summary.txt</code>。</li><li>本页已嵌入全部成功提取的音频抽样和异常片段播放器；声音内容必须由人耳试听或独立 ASR 辅助判断，不能单凭时间/波形确认。</li><li>待复核清单已直接嵌入本页，并另存为 <code>review_required.csv</code>，不需要手动汇总。</li></ol><p class='small'>结构验证 PASS 只代表文件可解析、条数一致且时间轴合法，不等于逐词语义已验证。</p></section>
</body></html>"""


def build_issue_summaries(issues: list[Issue]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    counts = Counter((i.severity, i.code) for i in issues)
    count_rows = [{"severity": sev, "code": code, "count": n} for (sev, code), n in sorted(counts.items())]
    grouped: dict[int, dict[str, Any]] = {}
    for issue in issues:
        if issue.severity not in {"high", "review"}:
            continue
        try:
            ids = [int(x.strip()) for x in issue.cue_ids.split(",") if x.strip()]
        except ValueError:
            ids = []
        for idx in ids:
            row = grouped.setdefault(idx, {"cue_index": idx, "severity": "info", "codes": set(), "details": [], "start": seconds_to_srt(issue.start), "end": seconds_to_srt(issue.end), "text": issue.text.replace("\n", " | ")})
            row["codes"].add(issue.code)
            row["details"].append(issue.detail)
            if issue.severity == "high":
                row["severity"] = "high"
            elif row["severity"] != "high":
                row["severity"] = "review"
    rows = []
    priority_map = {"REPLACEMENT_CHARACTER": 1, "EMPTY_TEXT": 1, "INVALID_TIME": 1, "START_AFTER_MEDIA": 1, "END_AFTER_MEDIA": 1,
                    "OVERLAP": 2, "PUNCTUATION_ONLY": 2, "ASR_DISAGREEMENT": 2, "MOSTLY_SILENCE": 3,
                    "HIGH_TEXT_RATE": 3, "LONG_DURATION": 3, "VERY_SHORT_DURATION": 3}
    for idx, row in sorted(grouped.items()):
        codes = sorted(row["codes"])
        priority = min((priority_map.get(c, 4) for c in codes), default=4)
        rows.append({"cue_index": idx, "priority": priority, "severity": row["severity"], "codes": ";".join(codes),
                     "start": row["start"], "end": row["end"], "text": row["text"], "details": "；".join(dict.fromkeys(row["details"]))})
    return count_rows, rows


def validate_written_srt(path: Path, expected_count: int, media_duration: float) -> dict[str, Any]:
    parsed, errors, encoding = parse_srt(path)
    invalid_times = [c.index for c in parsed if c.start < 0 or c.end <= c.start or c.end > media_duration + 0.05]
    result = {"path": str(path), "expected_cues": expected_count, "parsed_cues": len(parsed), "parse_errors": len(errors),
              "invalid_time_count": len(invalid_times), "encoding": encoding,
              "status": "PASS" if len(parsed) == expected_count and not errors and not invalid_times else "PARTIAL_OR_REVIEW"}
    return result



def write_start_here(run_dir: Path, validation: dict[str, Any], review_rows: list[dict[str, Any]],
                     manifest: list[dict[str, Any]], auto_final_path: Path | None,
                     report_path: Path, assessment: dict[str, Any] | None = None,
                     subtitle_names: dict[str, str] | None = None) -> Path:
    """Create one concise, human-readable run result so users need not open several files."""
    counts = Counter()
    for row in review_rows:
        for code in str(row.get("codes", "")).split(";"):
            if code:
                counts[code] += 1
    clips_ok = sum(1 for x in manifest if x.get("status") == "ok")
    sample_ok = sum(1 for x in manifest if x.get("status") == "ok" and x.get("kind") == "random_sample")
    failed_clips = sum(1 for x in manifest if x.get("status") != "ok")
    subtitle_names = subtitle_names or {}
    lines = [
        "Audio-SRT QA：本轮自动检查结果", "=" * 64,
        f"自动候选字幕：{auto_final_path if auto_final_path else '未生成（请查看 parse_issues.csv）'}",
        f"结构验证：{validation.get('auto_output', {}).get('status', 'UNKNOWN')}",
        f"字幕数量：{validation.get('auto_output', {}).get('parsed_cues', 0)} / {validation.get('auto_output', {}).get('expected_cues', 0)}",
        f"解析错误：{validation.get('auto_output', {}).get('parse_errors', 0)}",
        f"无效或越界时间：{validation.get('auto_output', {}).get('invalid_time_count', 0)}",
        f"待复核字幕（去重后）：{len(review_rows)}",
        f"规则信号：high={validation.get('unresolved_high', 0)}；review={validation.get('review_signals', 0)}；info={validation.get('info_signals', 0)}",
        f"时间重叠对：{validation.get('overlap_pairs', 0)}",
        f"成功提取音频片段：{clips_ok}（全片分层抽样 {sample_ok}；提取失败 {failed_clips}）",
        f"本地 PLaMo 翻译：{validation.get('translation_mode', '未启用')}；成功 {validation.get('translation_summary', {}).get('translated', 0)}；疑似漏译 {validation.get('translation_summary', {}).get('suspected_untranslated', 0)}；失败 {validation.get('translation_summary', {}).get('failed', 0)}；目标 {validation.get('translation_target', 'zh-hans')}",
        f"第二套 ASR：{validation.get('asr_summary', {}).get('provider', '未启用')}；状态 {validation.get('asr_summary', {}).get('status', '未启用')}；成功 {validation.get('asr_summary', {}).get('clips_completed', 0)}；失败 {validation.get('asr_summary', {}).get('clips_failed', 0)}",
        "", "待复核类别（按涉及字幕数统计）：",
    ]
    lines.extend([f"  {code}: {n}" for code, n in counts.most_common()] or ["  无待复核条目"])
    lines += [
        "", "系统自动判读：",
        str((assessment or {}).get("status_label", "未生成")) + "。" + str((assessment or {}).get("headline", "")),
        *[f"{i}. {item}" for i, item in enumerate((assessment or {}).get("actions", []), 1)],
        "", "你不需要逐行阅读 report.html。先看页面顶部的‘系统自动判读’，只有系统指出的重点项目才需要进一步确认。",
        "重要边界：结构 PASS 只表示 SRT 可解析、条数一致且时间合法；中文翻译用于理解，不等于语音识别真值。没有启用第二套 ASR 时，程序不会声称逐词内容已交叉验证。",
        f"第二套 ASR 对照：{run_dir / 'asr_second_opinion.csv' if validation.get('asr_summary', {}).get('clips_selected', 0) else '未生成'}",
        f"第二套 ASR 状态：{run_dir / 'rumble_status.txt'}",
        f"自动判读摘要：{run_dir / 'AUTO_ASSESSMENT.txt'}",
        f"HTML 总报告：{report_path}",
        f"复核清单 CSV：{run_dir / 'review_required.csv'}",
        f"中文翻译状态：{run_dir / 'translation_status.txt'}",
        f"疑似漏译清单：{run_dir / 'translation_suspects.csv'}",
        f"原文最终字幕：{run_dir / subtitle_names.get('final', 'final.srt')}",
        f"逐条中文译文：{run_dir / subtitle_names.get('translation', 'translation_zh.srt') if validation.get('translation_summary', {}).get('translated', 0) else '未生成或未完成'}",
        f"双语字幕：{run_dir / subtitle_names.get('bilingual', 'bilingual_original_zh.srt') if validation.get('translation_summary', {}).get('translated', 0) else '未生成或未完成'}",
    ]
    out = run_dir / "START_HERE.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return out


def print_run_dashboard(validation: dict[str, Any], review_rows: list[dict[str, Any]],
                        manifest: list[dict[str, Any]], auto_final_path: Path | None,
                        report_path: Path, start_here_path: Path,
                        assessment: dict[str, Any] | None = None) -> None:
    """Print all three post-run checks in the console."""
    auto = validation.get("auto_output", {})
    clips_ok = sum(1 for x in manifest if x.get("status") == "ok")
    sample_ok = sum(1 for x in manifest if x.get("status") == "ok" and x.get("kind") == "random_sample")
    failed_clips = sum(1 for x in manifest if x.get("status") != "ok")
    status = auto.get("status", "UNKNOWN")
    print("\n" + "=" * 68)
    print("自动检查结果总览")
    print("=" * 68)
    print(f"结构验证：{status}")
    print(f"字幕数量：{auto.get('parsed_cues', 0)} / {auto.get('expected_cues', 0)}；解析错误：{auto.get('parse_errors', 0)}；无效时间：{auto.get('invalid_time_count', 0)}")
    print(f"自动候选字幕：{auto_final_path if auto_final_path else '未生成'}")
    print(f"待复核字幕：{len(review_rows)} 条（已按字幕汇总，不是规则命中次数）")
    print(f"重叠对：{validation.get('overlap_pairs', 0)}；成功提取片段：{clips_ok}；全片抽样：{sample_ok}；片段提取失败：{failed_clips}")
    tsummary = validation.get("translation_summary", {})
    print(f"本地中文翻译：{validation.get('translation_mode', '未启用')}；成功 {tsummary.get('translated', 0)}；失败 {tsummary.get('failed', 0)}；目标 {validation.get('translation_target', 'zh-hans')}")
    asr_summary = validation.get("asr_summary", {})
    print(f"第二套 ASR：{asr_summary.get('provider', '未启用')}；状态 {asr_summary.get('status', '未启用')}；成功 {asr_summary.get('clips_completed', 0)}；失败 {asr_summary.get('clips_failed', 0)}")
    if auto.get("status") == "PASS":
        print("结构检查通过：文件可重新解析、字幕条数一致且时间轴无结构性越界。")
    else:
        print("结构检查未完全通过：请查看报告中的解析错误或时间异常。")
    assessment = assessment or {}
    print(f"系统自动判读：{assessment.get('status_label', '未生成')}；{assessment.get('headline', '')}")
    for i, item in enumerate(assessment.get("actions", [])[:6], 1):
        print(f"  建议{i}：{item}")
    print(f"\n自动判读摘要：{report_path.parent / 'AUTO_ASSESSMENT.txt'}")
    print(f"一页式入口：{start_here_path}")
    print(f"HTML 报告（顶部有自动结论、中文对照和试听入口）：{report_path}")
    print("无需自己判断 report.html 应该先看什么；先按系统自动判读建议处理。")



def run_haas_batch_transcription(audio: Path, args: argparse.Namespace) -> Path:
    """Run the existing Haas V3.1 10-minute/3-second-overlap batch workflow."""
    script = Path(args.haas_script).expanduser().resolve()
    crispasr = Path(args.haas_crispasr_exe).expanduser().resolve()
    model = Path(args.haas_model).expanduser().resolve()
    postprocessor = Path(args.haas_postprocessor).expanduser().resolve()
    if not script.is_file():
        raise FileNotFoundError(f"找不到 Haas V3.1 批处理脚本：{script}")
    for label, path in (("CrispASR", crispasr), ("Haas 模型", model), ("JSON 转 SRT 后处理脚本", postprocessor)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} 文件不存在：{path}")
    out_dir = Path(args.haas_output_dir).expanduser().resolve() if args.haas_output_dir else (script.parent / "output" / f"{audio.stem}-batch-full")
    cmd = [
        sys.executable, str(script), str(audio),
        "--chunk-seconds", str(max(60, int(args.haas_chunk_seconds))),
        "--overlap-seconds", str(max(0.0, float(args.haas_overlap_seconds))),
        "--output-dir", str(out_dir),
        "--crispasr", str(crispasr),
        "--model", str(model),
        "--postprocessor", str(postprocessor),
        "--language", str(args.haas_language),
        "--threads", str(max(1, int(args.haas_threads))),
        "--device", str(max(0, int(args.haas_device))),
    ]
    if args.haas_force:
        cmd.append("--force")
    print("\n[阶段 1/5] 正在运行 Haas V3.1 初始语音识别")
    print("分段配置：核心时长 {} 秒；重叠 {} 秒".format(args.haas_chunk_seconds, args.haas_overlap_seconds))
    print("ASR 输出目录：{}".format(out_dir))
    proc = subprocess.Popen(
        cmd, cwd=str(script.parent), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
    return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError(f"Haas V3.1 初始识别失败，退出码 {return_code}。请检查 {out_dir / 'manifest.json'} 和分段日志。")
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Haas 批处理没有生成 manifest.json：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("status") != "completed" or not manifest.get("whole_video_complete"):
        raise RuntimeError(
            "Haas 批处理未证明整段媒体全部完成：status={}，whole_video_complete={}。"
            "请先解决失败分段，不要拿部分转录继续生成最终字幕。".format(
                manifest.get("status"), manifest.get("whole_video_complete")
            )
        )
    srt_value = manifest.get("final_srt") or str(out_dir / f"{safe_media_stem(audio)}.srt")
    generated_srt = Path(srt_value)
    if not generated_srt.is_absolute():
        generated_srt = (out_dir / generated_srt).resolve()
    if not generated_srt.is_file():
        fallback = out_dir / f"{safe_media_stem(audio)}.srt"
        if fallback.is_file():
            generated_srt = fallback
        else:
            raise FileNotFoundError(f"Haas 批处理显示完成，但未找到最终 SRT：{srt_value}")
    print(f"Haas 初始识别完成：{generated_srt}")
    print(f"总字幕数：{manifest.get('total_cues', '未知')}；分段数：{len(manifest.get('chunks', []))}")
    return generated_srt

def _resume_file_identity(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    try:
        st = path.stat()
        return {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        return {"path": str(path), "missing": True}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")
    temp.replace(path)


def _qa_resume_identity(audio: Path, srt: Path, args: argparse.Namespace) -> dict[str, Any]:
    here = Path(__file__).resolve().parent
    ffmpeg_path = locate_binary(args.ffmpeg, "ffmpeg")
    ffprobe_path = locate_binary(args.ffprobe, "ffprobe")
    return {
        "media": _resume_file_identity(audio),
        "srt": _resume_file_identity(srt),
        "qa_script": _resume_file_identity(Path(__file__)),
        "rumble_adapter": _resume_file_identity(here / "rumble_local.py") if args.verify_asr else None,
        "rumble_sampling_helper": _resume_file_identity(here / "rumble_smart_sampling.py") if args.verify_asr else None,
        "rumble_vad_model_file": _resume_file_identity(Path(args.rumble_vad_model)) if args.verify_asr and args.rumble_vad_model and Path(args.rumble_vad_model).is_file() else None,
        "plamo_adapter": _resume_file_identity(here / "plamo_local.py") if not args.no_translation else None,
        "consensus_adapter": _resume_file_identity(here / "consensus_review.py") if args.verify_asr and not args.no_consensus_review else None,
        "crispasr_exe": _resume_file_identity(Path(args.crispasr_exe)) if args.verify_asr else None,
        "llama_exe": _resume_file_identity(Path(args.llama_exe)) if not args.no_translation else None,
        "ffmpeg": _resume_file_identity(Path(ffmpeg_path)) if ffmpeg_path else None,
        "ffprobe": _resume_file_identity(Path(ffprobe_path)) if ffprobe_path else None,
        "audio_stream_index": int(args.audio_stream_index),
        "language": str(args.language),
        "sample_count": int(args.sample_count),
        "max_clips": int(args.max_clips),
        "context": float(args.context),
        "max_cps": args.max_cps,
        "max_words_per_second": args.max_words_per_second,
        "silence_noise": float(args.silence_noise),
        "silence_duration": float(args.silence_duration),
        "skip_silence_detect": bool(args.skip_silence_detect),
        "rumble_enabled": bool(args.verify_asr),
        "rumble_model": _resume_file_identity(Path(args.rumble_model)) if args.verify_asr else None,
        "rumble_gpu_backend": str(args.rumble_gpu_backend),
        "rumble_threads": int(args.rumble_threads),
        "rumble_max_clips": int(args.rumble_max_clips),
        "rumble_startup_timeout": float(args.rumble_startup_timeout),
        "rumble_request_timeout": float(args.rumble_request_timeout),
        "rumble_full_coverage": bool(args.rumble_full_coverage),
        "rumble_full_coverage_seconds": float(args.rumble_full_coverage_seconds),
        "rumble_full_coverage_overlap": float(args.rumble_full_coverage_overlap),
        "rumble_sampling_mode": str(args.rumble_sampling_mode),
        "rumble_vad_model": str(args.rumble_vad_model),
        "rumble_low_risk_stratum_seconds": float(args.rumble_low_risk_stratum_seconds),
        "rumble_low_risk_window_seconds": float(args.rumble_low_risk_window_seconds),
        "word_json": _resume_file_identity(Path(args.word_json)) if args.word_json else None,
        "translation_enabled": not bool(args.no_translation),
        "translation_model": _resume_file_identity(Path(args.translation_model)) if not args.no_translation else None,
        "translation_target": str(args.translation_target),
        "translation_context_cues": int(args.translation_context_cues),
        "translation_max_cues": int(args.translation_max_cues),
        "llama_context_size": int(args.llama_context_size),
        "llama_gpu_layers": int(args.llama_gpu_layers),
        "consensus_review": not bool(args.no_consensus_review),
        "consensus_context_cues": int(args.consensus_context_cues),
        "finalize": bool(args.finalize),
        "approve_samples": bool(args.approve_samples),
        "decisions": _resume_file_identity(Path(args.decisions)) if args.decisions else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="多语言通用本地音频/视频 + SRT 质量检查、抽样、自动安全修复和复核工具")
    ap.add_argument("--media", "--audio", dest="audio", required=True, help="音频或含音轨的视频；--audio 为兼容旧参数的别名")
    ap.add_argument("--srt", required=False, help="已有 ASR 初始 SRT；若省略，需指定 --transcribe-haas 自动先做 Haas V3.1 初始识别")
    ap.add_argument("--word-json", default=None, help="可选：Parakeet 原始 -ojf JSON；用于 VAD 与词级时间戳覆盖检查")
    ap.add_argument("--transcribe-haas", action="store_true", help="一条命令先用 Haas V3.1 完成长音频分段转录，再执行 QA/Rumble/PLaMo")
    ap.add_argument("--haas-script", default=r"C:\ASR\crispasr-vulkan\haas_batch_transcribe_v3_1.py", help="Haas V3.1 批处理脚本路径")
    ap.add_argument("--haas-crispasr-exe", default=r"C:\ASR\crispasr-vulkan\crispasr.exe", help="Haas 初始识别使用的 CrispASR 可执行文件")
    ap.add_argument("--haas-model", default=r"C:\ASR\crispasr-vulkan\models\haas-ja-v1.0-q8_0.gguf", help="Haas-ja 初始识别模型")
    ap.add_argument("--haas-postprocessor", default=r"C:\ASR\crispasr-vulkan\haas_json_to_srt_v2_1.py", help="Haas JSON 转 SRT 后处理脚本")
    ap.add_argument("--haas-output-dir", default=None, help="初始 ASR 输出目录；默认在 CrispASR 程序同级 output 目录创建媒体名-batch-full 文件夹")
    ap.add_argument("--haas-chunk-seconds", type=int, default=600, help="Haas 初始识别核心分段长度，默认 600 秒")
    ap.add_argument("--haas-overlap-seconds", type=float, default=3.0, help="Haas 相邻分段重叠，默认 3 秒")
    ap.add_argument("--haas-language", default="ja", help="Haas 初始识别语言，默认 ja")
    ap.add_argument("--haas-threads", type=int, default=8, help="Haas 初始识别 CPU 线程数")
    ap.add_argument("--haas-device", type=int, default=0, help="Haas Vulkan 设备编号")
    ap.add_argument("--haas-force", action="store_true", help="强制重新识别已完成的 Haas 分段；默认复用已完成分段")
    ap.add_argument("--outdir", default=None, help="QA 输出根目录；默认在 SRT 同目录创建 <stem>_qa_runs")
    ap.add_argument("--resume-run-dir", default=None,
                    help="V2.12：在指定的 QA run 目录中断点续跑；要求媒体/SRT/关键参数与上次一致")
    ap.add_argument("--ffmpeg", default=None, help="ffmpeg 可执行文件路径；默认从 PATH 查找")
    ap.add_argument("--ffprobe", default=None, help="ffprobe 可执行文件路径；默认从 PATH 查找")
    ap.add_argument("--audio-stream-index", type=int, default=0, help="选择第几条音频流，默认第 0 条")
    ap.add_argument("--language", default="auto", choices=["auto", "zh", "ja", "en", "ko", "fr", "de", "es", "it", "pt", "ru", "ar", "th", "und"], help="字幕语言；auto 根据文字系统推断，建议英语/法语等拉丁字母语言手动指定")
    ap.add_argument("--sample-count", type=int, default=20, help="全片分层抽样片段数，默认 20；抽样名额会被保留，不会被异常片段挤掉")
    ap.add_argument("--max-clips", type=int, default=100, help="最多提取的音频片段数，默认 100；设为 0 则不限制，提取全部异常/重叠片段和全片样本")
    ap.add_argument("--context", type=float, default=1.5, help="每个片段前后增加的上下文秒数，默认 1.5")
    ap.add_argument("--max-cps", type=float, default=None, help="覆盖中文/日文等字符型速率阈值；默认按语言配置")
    ap.add_argument("--max-words-per-second", type=float, default=None, help="覆盖英语等空格分词语言的词速阈值，默认 5 words/s")
    ap.add_argument("--silence-noise", type=float, default=-35.0, help="静音检测阈值 dB，默认 -35")
    ap.add_argument("--silence-duration", type=float, default=0.20, help="静音最短持续秒数，默认 0.20")
    ap.add_argument("--skip-silence-detect", action="store_true", help="跳过全音频静音扫描")
    ap.add_argument("--decisions", default=None, help="可选：上一轮 review_actions_template.csv 经人工填写后的修订文件")
    ap.add_argument("--finalize", action="store_true", help="在结构性 high 问题已解决后，尝试生成按媒体文件名命名的 verified SRT")
    ap.add_argument("--approve-samples", action="store_true", help="确认已试听本轮分层抽样片段；必须与 --finalize 一起使用")
    ap.add_argument("--verify-asr", dest="verify_asr", action="store_true", help="启用 Rumble-2-Flash 第二套 ASR（默认已启用）")
    ap.add_argument("--no-verify-asr", dest="verify_asr", action="store_false", help="关闭第二套 Rumble ASR")
    ap.set_defaults(verify_asr=True)
    ap.add_argument("--crispasr-exe", default=r"C:\ASR\crispasr-vulkan\crispasr.exe", help="本机 CrispASR 可执行文件路径")
    ap.add_argument("--rumble-model", default=r"C:\ASR\crispasr-vulkan\models\rumble-2-flash-q4_k.gguf", help="Rumble-2-Flash GGUF 模型路径")
    ap.add_argument("--rumble-gpu-backend", default="vulkan", choices=["auto", "vulkan", "cpu"], help="Rumble 推理设备后端，默认 Vulkan")
    ap.add_argument("--rumble-threads", type=int, default=4, help="Rumble CPU 线程数，默认 4")
    ap.add_argument("--rumble-max-clips", type=int, default=0, help="最多送交 Rumble 复核的片段数；0 表示所有成功提取的片段")
    ap.add_argument("--rumble-full-coverage", action="store_true", help="把整段媒体按固定时长分块送交 Rumble，形成全片第二套 ASR 对照；建议定稿时启用")
    ap.add_argument("--rumble-full-coverage-seconds", type=float, default=60.0, help="全片 Rumble 复核每段秒数，默认 60 秒")
    ap.add_argument("--rumble-full-coverage-overlap", type=float, default=3.0, help="全片 Rumble 分段重叠秒数，默认 3 秒")
    ap.add_argument("--rumble-sampling-mode", choices=["adaptive", "legacy", "full"], default="adaptive",
                    help="Rumble 复核模式：adaptive=风险窗口+分层随机；legacy=旧版字幕异常/抽样；full=全片覆盖")
    ap.add_argument("--rumble-vad-model", default=r"C:\ASR\crispasr-vulkan\models\ggml-silero-v6.2.0.bin",
                    help="CrispASR 独立 VAD 导出使用的 Silero 模型路径")
    ap.add_argument("--rumble-low-risk-stratum-seconds", type=float, default=300.0,
                    help="低风险随机抽样的时间分层长度，默认每 300 秒一个分层")
    ap.add_argument("--rumble-low-risk-window-seconds", type=float, default=25.0,
                    help="每个低风险分层抽样窗口长度，默认 25 秒")
    ap.add_argument("--rumble-startup-timeout", type=float, default=180.0, help="等待 CrispASR Rumble 服务启动的最长秒数")
    ap.add_argument("--rumble-request-timeout", type=float, default=180.0, help="单个音频片段的 Rumble 请求超时秒数")
    ap.add_argument("--no-translation", action="store_true", help="不启动本地 PLaMo 翻译模型")
    ap.add_argument("--llama-exe", default=r"C:\ASR\llama-vulkan-x64\llama.exe", help="llama.cpp 新版 llama.exe 路径")
    ap.add_argument("--translation-model", default=r"C:\ASR\crispasr-vulkan\models\plamo-3-translate-0.8b-Q4_K_M.gguf", help="PLaMo GGUF 翻译模型路径")
    ap.add_argument("--translation-target", default="zh-hans", help="翻译目标语言代码，默认 zh-hans（简体中文）")
    ap.add_argument("--translation-context-cues", type=int, default=2, help="翻译每条字幕时附带的前后文字幕数，默认各 2 条")
    ap.add_argument("--translation-max-cues", type=int, default=0, help="最多翻译多少条；0 表示全部字幕")
    ap.add_argument("--consensus-context-cues", type=int, default=2, help="翻译两套 ASR 片段时附带的 SRT 上下文字幕数，默认各 2 条")
    ap.add_argument("--no-consensus-review", action="store_true", help="关闭 Rumble 替代文本的 PLaMo 中文翻译与差异建议")
    ap.add_argument("--llama-context-size", type=int, default=8192, help="llama 服务上下文长度，默认 8192")
    ap.add_argument("--llama-gpu-layers", type=int, default=99, help="交给 Vulkan/GPU 的层数，默认 99；若 GPU 加载失败可改 0")
    ap.add_argument("--no-open-report", action="store_true", help="运行完成后不自动打开 HTML 总报告")
    args = ap.parse_args()
    if args.rumble_full_coverage or args.rumble_sampling_mode == "full":
        args.rumble_full_coverage = True
        args.rumble_sampling_mode = "full"

    audio = Path(args.audio).expanduser().resolve()
    subtitle_names = subtitle_output_names(audio)
    if not audio.is_file():
        ap.error(f"媒体文件不存在：{audio}")
    if args.transcribe_haas and args.srt:
        ap.error("--transcribe-haas 与 --srt 不能同时使用；要么从媒体自动做初始识别，要么提供现有 SRT。")
    if not args.transcribe_haas and not args.srt:
        ap.error("请提供 --srt，或使用 --transcribe-haas 让程序从音频开始自动转录。")
    if args.transcribe_haas:
        try:
            srt = run_haas_batch_transcription(audio, args)
        except Exception as exc:
            print(f"初始 ASR 阶段失败：{type(exc).__name__}: {exc}")
            return 2
    else:
        srt = Path(args.srt).expanduser().resolve()
    if not srt.is_file():
        ap.error(f"SRT 文件不存在：{srt}")
    ffmpeg = locate_binary(args.ffmpeg, "ffmpeg")
    ffprobe = locate_binary(args.ffprobe, "ffprobe")
    if not ffmpeg or not ffprobe:
        print("错误：没有找到 ffmpeg 或 ffprobe。请安装 FFmpeg 并将 bin 目录加入 PATH，或用 --ffmpeg/--ffprobe 指定完整路径。")
        return 2

    out_base = Path(args.outdir).expanduser().resolve() if args.outdir else srt.parent / f"{srt.stem}_qa_runs"
    if args.resume_run_dir:
        run_dir = Path(args.resume_run_dir).expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        resume_marker = run_dir / "qa_resume_manifest.json"
        resume_identity = _qa_resume_identity(audio, srt, args)
        if resume_marker.is_file():
            try:
                previous_marker = json.loads(resume_marker.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                raise RuntimeError(f"QA 续跑标记损坏，拒绝复用目录：{resume_marker}：{exc}")
            if previous_marker.get("identity") != resume_identity:
                raise RuntimeError(
                    "QA 续跑目录与当前媒体/SRT/参数不一致。为避免复用错误的音频片段、Rumble 或译文，已停止。\n"
                    f"目录：{run_dir}\n标记：{resume_marker}"
                )
            if previous_marker.get("status") == "completed":
                raise RuntimeError(f"该 QA run 已完成，不应再次作为未完成任务续跑：{run_dir}")
        else:
            _atomic_json(resume_marker, {"version": 1, "status": "running", "created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "identity": resume_identity})
        _atomic_json(resume_marker, {
            "version": 1, "status": "running", "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "identity": resume_identity, "run_dir": str(run_dir),
        })
        print("V2.12 QA 断点续跑：复用已有 run 目录和已完成的音频片段/Rumble/PLaMo 检查点。", flush=True)
    else:
        stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = out_base / stamp
        suffix = 1
        while run_dir.exists():
            run_dir = out_base / f"{stamp}_{suffix:02d}"
            suffix += 1
        run_dir.mkdir(parents=True, exist_ok=False)
        resume_marker = None
        resume_identity = None

    print("Audio-SRT QA Workbench 1.6 启动")
    print(f"媒体：{audio}\nSRT：{srt}\n输出：{run_dir}")
    try:
        metadata = probe_media(audio, ffprobe)
        cues, parse_errors, encoding = parse_srt(srt)
        if not cues:
            raise RuntimeError("没有解析出任何有效 SRT 字幕。请检查编码和 SRT 格式。")
        language, language_label = infer_language(cues, args.language)
        # Idempotent deterministic corrections: iterate until no more safe changes occur.
        current = [replace(c) for c in cues]
        safe_actions: list[dict[str, str]] = []
        for pass_no in range(1, 4):
            current, pass_actions = apply_safe_fixes(current, metadata["duration"])
            for act in pass_actions:
                act["pass"] = str(pass_no)
            safe_actions.extend(pass_actions)
            if not pass_actions:
                break
        decided_cues, decision_actions, reviewed_ids = apply_decisions(current, Path(args.decisions).expanduser().resolve() if args.decisions else None)

        if args.audio_stream_index < 0 or args.audio_stream_index >= len(metadata["audio_streams"]):
            raise ValueError(f"音频流索引无效：{args.audio_stream_index}；文件共 {len(metadata['audio_streams'])} 条音频流")
        if args.skip_silence_detect:
            silences, silence_log = [], "用户选择跳过静音检测。"
        else:
            silence_started = time.monotonic()
            print("正在扫描音频静音区间（需要完整解码音轨）……", flush=True)
            silences, silence_log = detect_silence(audio, ffmpeg, args.silence_noise, args.silence_duration, args.audio_stream_index)
            print(f"静音扫描完成：检测到 {len(silences)} 段；耗时 {time.monotonic()-silence_started:.1f}s。", flush=True)

        issues, overlaps = inspect_cues(decided_cues, metadata["duration"], silences, language, args.max_cps, args.max_words_per_second)
        full_coverage_jobs: list[dict[str, Any]] = []
        vad_result: dict[str, Any] = {"status": "not_run", "mode": "not_run", "intervals": [], "error": ""}
        word_intervals: list[tuple[float, float]] = []
        rumble_sampling_summary: dict[str, Any] = {"status": "not_run", "mode": args.rumble_sampling_mode}
        if args.rumble_sampling_mode == "adaptive" and args.verify_asr:
            print("\n正在执行全片轻量 VAD 覆盖扫描（不加载 Parakeet/Rumble 识别模型）……", flush=True)
            vad_result = export_vad(
                media=audio, stream_index=args.audio_stream_index, ffmpeg=ffmpeg,
                crispasr_exe=args.crispasr_exe, vad_model=args.rumble_vad_model,
                run_dir=run_dir, duration=metadata["duration"],
            )
            word_intervals = parse_word_intervals(args.word_json, metadata["duration"])
            vad_intervals = list(vad_result.get("intervals") or [])
            # When the installed CrispASR build lacks standalone VAD export, use the
            # existing FFmpeg silence scan only as a weaker non-silence sampling proxy.
            # We do NOT label this fallback as VAD and do not derive VAD-gap alerts from it.
            fallback_active: list[tuple[float, float]] = []
            if not vad_intervals and silences:
                cursor = 0.0
                for silence_start, silence_end in sorted(silences):
                    if silence_start > cursor:
                        fallback_active.append((cursor, min(metadata["duration"], silence_start)))
                    cursor = max(cursor, silence_end)
                if cursor < metadata["duration"]:
                    fallback_active.append((cursor, metadata["duration"]))
            jobs, rumble_sampling_summary = build_adaptive_jobs(
                cues=decided_cues, issues=issues, overlaps=overlaps,
                duration=metadata["duration"], vad_intervals=vad_intervals,
                word_intervals=word_intervals,
                silence_intervals=silences if not vad_intervals else [],
                stratum_seconds=max(60.0, args.rumble_low_risk_stratum_seconds),
                sample_seconds=max(8.0, args.rumble_low_risk_window_seconds),
                context_seconds=max(0.0, args.context),
                random_seed=int.from_bytes(hashlib.sha256(
                    (str(audio.resolve()) + "|" + str(audio.stat().st_size) + "|" + str(audio.stat().st_mtime_ns)
                     + "|" + f"{metadata['duration']:.3f}").encode("utf-8")
                ).digest()[:8], "big"),
            )
            if fallback_active and not vad_intervals:
                # The sampler selected with FFmpeg's active-time proxy; report this
                # explicitly instead of implying that a neural VAD was available.
                rumble_sampling_summary["vad_mode"] = "ffmpeg_non_silence_proxy"
            print("Rumble 智能抽样计划：高风险 {} 个窗口；低风险随机抽样 {} 个窗口；合计 {} 个窗口。".format(
                rumble_sampling_summary.get("high_risk_windows", 0),
                rumble_sampling_summary.get("low_risk_random_windows", 0),
                rumble_sampling_summary.get("total_rumble_windows", 0),
            ), flush=True)
            if vad_result.get("status") != "completed":
                print("注意：本机 CrispASR 未能导出 VAD；本轮将退化为 FFmpeg 非静音分层抽样+字幕异常窗口。详情见 rumble_sampling_summary.txt。", flush=True)
        elif args.rumble_sampling_mode == "full":
            jobs = []
            full_coverage_jobs = build_full_coverage_jobs(
                decided_cues, metadata["duration"],
                chunk_seconds=max(10.0, args.rumble_full_coverage_seconds),
                overlap_seconds=max(0.0, args.rumble_full_coverage_overlap),
            )
            jobs.extend(full_coverage_jobs)
            full_unique = merge_intervals([(float(x["start"]), float(x["end"])) for x in jobs])
            full_unique_seconds = sum(b - a for a, b in full_unique)
            full_window_seconds = sum(float(x["end"]) - float(x["start"]) for x in jobs)
            rumble_sampling_summary = {
                "status": "completed", "mode": "full", "high_risk_windows": 0,
                "low_risk_random_windows": 0, "total_rumble_windows": len(jobs),
                "sampled_seconds": round(full_unique_seconds, 3),
                "sampled_window_seconds_with_overlap": round(full_window_seconds, 3),
                "media_duration_seconds": round(metadata["duration"], 3), "sampling_fraction": round(full_unique_seconds / max(0.001, metadata["duration"]), 4),
                "vad_mode": "not_needed_for_full_mode",
            }
            print("已启用全片 Rumble 复核：{} 个分段，单段约 {:.0f}s，重叠 {:.1f}s。".format(
                len(full_coverage_jobs), args.rumble_full_coverage_seconds, args.rumble_full_coverage_overlap
            ))
        else:
            jobs = build_clip_jobs(decided_cues, issues, overlaps, metadata["duration"],
                                   max(0, args.sample_count), max(0, args.max_clips), max(0.0, args.context))
            legacy_unique = merge_intervals([(float(x["start"]), float(x["end"])) for x in jobs])
            legacy_unique_seconds = sum(b - a for a, b in legacy_unique)
            legacy_window_seconds = sum(float(x["end"]) - float(x["start"]) for x in jobs)
            rumble_sampling_summary = {
                "status": "completed", "mode": "legacy",
                "total_rumble_windows": len(jobs),
                "high_risk_windows": sum(1 for x in jobs if x.get("kind") in {"flagged", "overlap"}),
                "low_risk_random_windows": sum(1 for x in jobs if x.get("kind") == "random_sample"),
                "sampled_seconds": round(legacy_unique_seconds, 3),
                "sampled_window_seconds_with_overlap": round(legacy_window_seconds, 3),
                "media_duration_seconds": round(metadata["duration"], 3),
                "sampling_fraction": round(legacy_unique_seconds / max(0.001, metadata["duration"]), 4),
                "vad_mode": "not_used",
            }
        write_plan_csv(run_dir / "rumble_sampling_plan.csv", jobs)
        write_summary(run_dir / "rumble_sampling_summary.txt", rumble_sampling_summary, vad_result)
        (run_dir / "rumble_smart_vad_status.json").write_text(
            json.dumps({k: v for k, v in vad_result.items() if k != "intervals"}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8-sig",
        )
        manifest = extract_clips(jobs, run_dir / "clips", audio, ffmpeg, args.audio_stream_index)

        asr_rows: list[dict[str, str]] = []
        rumble_summary: dict[str, Any] = {"provider": "CrispASR Rumble-2-Flash", "status": "disabled", "clips_available": 0,
                                          "clips_selected": 0, "clips_completed": 0, "clips_failed": 0, "error": ""}
        if args.verify_asr:
            print("\n正在启动本机 CrispASR Rumble-2-Flash 第二套 ASR（模型只加载一次，完成后自动关闭）……")
            rumble_language = language if language not in {"latin", "und"} else "auto"
            try:
                from rumble_local import run_rumble_verification
                rumble_manifest = ([m for m in manifest if m.get("kind") == "full_coverage"]
                                   if args.rumble_full_coverage else manifest)
                if args.rumble_full_coverage:
                    print("Rumble 将复核整段音频的 {} 个 full_coverage 分块；不再只依赖局部抽样。".format(len(rumble_manifest)))
                asr_rows, rumble_summary = run_rumble_verification(
                    rumble_manifest, run_dir,
                    args.crispasr_exe, args.rumble_model,
                    language=rumble_language,
                    gpu_backend=args.rumble_gpu_backend,
                    threads=args.rumble_threads,
                    max_clips=args.rumble_max_clips,
                    startup_timeout=args.rumble_startup_timeout,
                    request_timeout=args.rumble_request_timeout,
                )
                rumble_summary["full_media_coverage_requested"] = bool(args.rumble_full_coverage)
                rumble_summary["full_coverage_clips_requested"] = len(rumble_manifest) if args.rumble_full_coverage else 0
                rumble_summary["sampling_mode"] = args.rumble_sampling_mode
                rumble_summary["sampling_plan"] = str(run_dir / "rumble_sampling_plan.csv")
                rumble_summary["sampling_summary"] = str(run_dir / "rumble_sampling_summary.txt")
                rumble_summary["sampling_fraction"] = rumble_sampling_summary.get("sampling_fraction", 0.0)
                rumble_summary["high_risk_windows_planned"] = rumble_sampling_summary.get("high_risk_windows", 0)
                rumble_summary["low_risk_random_windows_planned"] = rumble_sampling_summary.get("low_risk_random_windows", 0)
                rumble_summary["vad_mode"] = rumble_sampling_summary.get("vad_mode", "unknown")
                rumble_summary["full_coverage_clips_completed"] = sum(1 for r in asr_rows if r.get("status") == "completed" and r.get("kind") == "full_coverage")
                with (run_dir / "rumble_status.txt").open("a", encoding="utf-8-sig") as status_handle:
                    status_handle.write("\n复核模式：{}\nVAD 模式：{}\n计划窗口：{}（高风险 {}；低风险抽样 {}）\n计划音频占比：{:.1%}\n".format(
                        args.rumble_sampling_mode,
                        rumble_sampling_summary.get("vad_mode", "unknown"),
                        rumble_sampling_summary.get("total_rumble_windows", len(rumble_manifest)),
                        rumble_sampling_summary.get("high_risk_windows", 0),
                        rumble_sampling_summary.get("low_risk_random_windows", 0),
                        rumble_sampling_summary.get("sampling_fraction", 0.0),
                    ))
                    status_handle.write("全片覆盖模式：{}\n全片分段识别成功：{}/{}\n".format(
                        "启用" if args.rumble_full_coverage else "未启用（智能抽样/局部复核）",
                        rumble_summary.get("full_coverage_clips_completed", 0),
                        rumble_summary.get("full_coverage_clips_requested", 0),
                    ))
            except Exception as rumble_exc:
                rumble_summary.update({"status": "failed", "error": f"{type(rumble_exc).__name__}: {rumble_exc}"})
                (run_dir / "rumble_status.txt").write_text(
                    "Rumble-2-Flash 第二套 ASR 状态\n" + "=" * 60 + "\n" +
                    f"状态：failed\n错误：{rumble_summary['error']}\n" +
                    f"CrispASR：{args.crispasr_exe}\n模型：{args.rumble_model}\n",
                    encoding="utf-8-sig")
                print(f"Rumble 交叉验证未能启动；主 QA 流程继续：{rumble_summary['error']}")
            write_csv(run_dir / "asr_second_opinion.csv", asr_rows,
                      ["clip_id", "file", "kind", "cue_ids", "srt_expected_text", "clip_start", "clip_end",
                       "detected_language", "asr_text", "segments_json", "text_similarity_ratio", "status", "provider",
                       "latency_seconds", "error"])
            manifest_by_id = {str(x["clip_id"]): x for x in manifest}
            for row in asr_rows:
                if row.get("status") != "completed":
                    continue
                try:
                    ratio = float(row.get("text_similarity_ratio", "0"))
                except ValueError:
                    ratio = 0.0
                if ratio < 0.70:
                    clip_info = manifest_by_id.get(row["clip_id"], {})
                    try:
                        t0, t1 = time_to_seconds(clip_info.get("start", "00:00:00,000")), time_to_seconds(clip_info.get("end", "00:00:00,000"))
                    except ValueError:
                        t0, t1 = 0.0, 0.0
                    level = "较低" if ratio < 0.40 else "中等"
                    issues.append(Issue("review", "ASR_DISAGREEMENT", row.get("cue_ids", ""), t0, t1,
                                         f"Rumble 与初始 SRT 文本相似度{level}（{ratio:.0%}）；属于模型分歧线索，需结合中文语境判断，不自动改字",
                                         "SRT: " + row.get("srt_expected_text", "") + "\nRumble: " + row.get("asr_text", "")))
        else:
            (run_dir / "rumble_status.txt").write_text("Rumble 第二套 ASR：用户通过 --no-verify-asr 关闭。\n", encoding="utf-8-sig")

        # Optional local PLaMo translation. If configured files are missing or llama cannot start,
        # the QA run continues and records a clear translation status instead of failing the whole job.
        translation_rows: list[dict[str, str]] = []
        translation_map: dict[int, str] = {}
        translation_summary: dict[str, int] = {"total_cues": 0, "translated": 0, "failed": 0, "suspected_untranslated": 0, "retried_success": 0, "skipped": 0, "not_requested": 0}
        translation_error = ""
        translation_mode = "未启用"
        translation_model_path = str(Path(args.translation_model).expanduser())
        plamo_session = None
        plamo_stage_started = time.monotonic() if not args.no_translation else None
        plamo_stage_wall_seconds = 0.0
        consensus_rows: list[dict[str, str]] = []
        cue_candidate_rows: list[dict[str, Any]] = []
        final_decision_rows: list[dict[str, str]] = []
        consensus_summary: dict[str, Any] = {"status": "not_run", "clips_total": 0, "auto_repaired_corrupt_cues": 0}
        if not args.no_translation:
            from plamo_local import (start_server as start_plamo_server, stop_server as stop_plamo_server,
                                     translate_cues as plamo_translate_cues, translate_one as plamo_translate_one,
                                     translation_quality_issue as plamo_translation_quality_issue)
            llama_path = Path(args.llama_exe).expanduser()
            model_path = Path(args.translation_model).expanduser()
            if llama_path.is_file() and model_path.is_file():
                try:
                    print("\n正在自动启动本地 PLaMo 翻译模型（仅监听 127.0.0.1，不对外开放）……")
                    plamo_session = start_plamo_server(
                        llama_path, model_path, run_dir / "llama_server.log",
                        ctx_size=max(2048, args.llama_context_size), gpu_layers=max(0, args.llama_gpu_layers)
                    )
                    translation_mode = plamo_session.mode
                    print(f"PLaMo 服务已就绪：{plamo_session.base_url}")
                    print(f"开始逐条翻译字幕为简体中文，共 {len(decided_cues)} 条；相邻字幕作为语境参考。")
                    source_lang_for_model = language if language not in {"auto", "latin", "und"} else "auto"
                    translation_rows, translation_map = plamo_translate_cues(
                        decided_cues, plamo_session, run_dir,
                        target_lang=args.translation_target,
                        source_lang=source_lang_for_model,
                        context_cues=max(0, args.translation_context_cues),
                        max_cues=max(0, args.translation_max_cues),
                    )
                    if args.verify_asr and asr_rows and not args.no_consensus_review:
                        print("\n开始把 Haas/SRT 与 Rumble 两套识别文本分别翻译成中文，并生成差异与修订建议……")
                        try:
                            from consensus_review import run_consensus_review
                            consensus_rows, cue_candidate_rows, final_decision_rows, consensus_summary = run_consensus_review(
                                asr_rows, decided_cues, plamo_session, plamo_translate_one, run_dir,
                                source_lang=source_lang_for_model,
                                target_lang=args.translation_target,
                                context_cues=max(0, args.consensus_context_cues),
                                source_translation_map=translation_map,
                            )
                            from consensus_review import translate_final_repairs
                            repair_translation_map, repair_translation_rows = translate_final_repairs(
                                decided_cues, final_decision_rows, plamo_session, plamo_translate_one,
                                source_lang=source_lang_for_model, target_lang=args.translation_target,
                                context_cues=max(0, args.consensus_context_cues),
                            )
                            if repair_translation_rows:
                                for repair_row in repair_translation_rows:
                                    cue_id = int(repair_row["cue_index"])
                                    repair_text = str(repair_row.get("translation_zh", "") or "")
                                    quality_issue = plamo_translation_quality_issue(
                                        repair_row.get("source_text", ""), repair_text,
                                        source_lang_for_model, args.translation_target,
                                    ) if repair_text else "empty_translation"
                                    existing = next((r for r in translation_rows if str(r.get("cue_index")) == str(cue_id)), None)
                                    if not repair_text:
                                        repair_row["status"] = "failed_after_rumble_repair"
                                        if existing is not None:
                                            existing["source_text"] = repair_row["source_text"]
                                            existing["translation_zh"] = ""
                                            existing["status"] = "failed"
                                            existing["quality_check"] = "empty_repair_translation"
                                            existing["error"] = repair_row.get("error", "修复字幕的中文翻译为空。")
                                        translation_map.pop(cue_id, None)
                                    elif quality_issue:
                                        repair_row["status"] = "suspected_untranslated"
                                        repair_row["error"] = (str(repair_row.get("error", "")) +
                                            f"；修复译文质量检查未通过：{quality_issue}").strip("；")
                                        if existing is not None:
                                            existing["source_text"] = repair_row["source_text"]
                                            existing["translation_zh"] = repair_text
                                            existing["status"] = "suspected_untranslated"
                                            existing["quality_check"] = quality_issue
                                            existing["error"] = repair_row["error"]
                                        translation_map.pop(cue_id, None)
                                    else:
                                        if existing is not None:
                                            existing["source_text"] = repair_row["source_text"]
                                            existing["translation_zh"] = repair_text
                                            existing["status"] = "translated"
                                            existing["error"] = repair_row.get("error", "")
                                            existing["quality_check"] = "passed_after_rumble_repair"
                                        if cue_id in repair_translation_map:
                                            translation_map[cue_id] = repair_translation_map[cue_id]
                                write_csv(run_dir / "rumble_repair_translations.csv", repair_translation_rows,
                                          ["cue_index", "source_text", "translation_zh", "status", "error"])
                            consensus_summary["status"] = "completed"
                            print("交叉意见分析完成：片段高一致 {}；明显分歧 {}；字幕级 Rumble 对齐 {}；候选中文对照 {}；受损字幕自动恢复 {}。".format(
                                consensus_summary.get("high_agreement", 0),
                                consensus_summary.get("strong_disagreement", 0),
                                consensus_summary.get("timestamp_aligned_cues", 0),
                                consensus_summary.get("cue_alternative_translations", 0),
                                consensus_summary.get("auto_repaired_corrupt_cues", 0),
                            ))
                        except Exception as consensus_exc:
                            consensus_summary = {"status": "failed", "error": f"{type(consensus_exc).__name__}: {consensus_exc}"}
                            (run_dir / "consensus_status.txt").write_text(
                                "ASR 交叉比较与双版本中文翻译失败\n" + consensus_summary["error"] + "\n",
                                encoding="utf-8-sig")
                            print(f"交叉意见翻译失败；已有 SRT/Rumble/单版本中文翻译结果保留：{consensus_summary['error']}")
                    elif args.verify_asr and asr_rows and args.no_consensus_review:
                        consensus_summary = {"status": "disabled_by_user", "clips_total": len(asr_rows)}
                    elif not asr_rows:
                        consensus_summary = {"status": "no_rumble_rows", "clips_total": 0}
                    translated_ok = sum(1 for row in translation_rows if row.get("status") == "translated")
                    translated_failed = sum(1 for row in translation_rows if row.get("status") == "failed")
                    translated_suspected = sum(1 for row in translation_rows if row.get("status") == "suspected_untranslated")
                    if translation_rows:
                        write_translation_srt(run_dir / subtitle_names["translation"], decided_cues, translation_map, bilingual=False)
                        write_translation_srt(run_dir / subtitle_names["bilingual"], decided_cues, translation_map, bilingual=True)
                    translation_summary = write_translation_status(
                        run_dir / "translation_status.txt", translation_rows, args.translation_target,
                        str(model_path.resolve()), translation_mode,
                        f"llama 日志：{run_dir / 'llama_server.log'}" if translated_failed else ""
                    )
                    print(f"中文翻译完成：成功 {translated_ok} 条，疑似漏译 {translated_suspected} 条，失败 {translated_failed} 条。")
                except Exception as trans_exc:
                    translation_error = f"{type(trans_exc).__name__}: {trans_exc}"
                    translation_mode = "启动或调用失败"
                    write_translation_status(run_dir / "translation_status.txt", translation_rows,
                                              args.translation_target, translation_model_path,
                                              translation_mode, translation_error)
                    print(f"本地 PLaMo 翻译未完成，但字幕质量检查继续进行：{translation_error}")
                finally:
                    stop_plamo_server(plamo_session)
                    if plamo_stage_started is not None:
                        plamo_stage_wall_seconds = max(0.0, time.monotonic() - plamo_stage_started)
            else:
                missing = []
                if not llama_path.is_file():
                    missing.append(f"llama.exe 不存在：{llama_path}")
                if not model_path.is_file():
                    missing.append(f"翻译模型不存在：{model_path}")
                translation_error = "；".join(missing)
                translation_mode = "未启动（配置文件不存在）"
                write_translation_status(run_dir / "translation_status.txt", [], args.translation_target,
                                          translation_model_path, translation_mode, translation_error)
                print(f"未启动 PLaMo 翻译：{translation_error}")
        else:
            write_translation_status(run_dir / "translation_status.txt", [], args.translation_target,
                                      translation_model_path, "用户关闭", "运行参数包含 --no-translation")

        if plamo_stage_started is not None and plamo_stage_wall_seconds <= 0.0:
            plamo_stage_wall_seconds = max(0.0, time.monotonic() - plamo_stage_started)
        runtime_timing_path = write_runtime_timing(
            run_dir, rumble_summary, plamo_session, plamo_stage_wall_seconds,
            translation_enabled=not args.no_translation, translation_mode=translation_mode,
        )
        print(f"模型耗时记录已更新：{runtime_timing_path}", flush=True)

        if not (run_dir / "consensus_status.txt").exists():
            if args.no_translation:
                status_lines = ["ASR 文本交叉分析状态", "=" * 60,
                                f"状态：{consensus_summary.get('status', 'deferred')}",
                                "本轮 QA 使用 --no-translation：不调用 PLaMo，也不翻译 Parakeet/Rumble 对照文本。",
                                "Rumble 原始识别、时间戳候选和 V2.3 独立模型族证据门控仍保留；正式中文翻译在英文修复定稿后执行一次。"]
            else:
                status_lines = ["两套 ASR 中文交叉判读状态", "=" * 60,
                                f"状态：{consensus_summary.get('status', 'not_run')}",
                                f"说明：{consensus_summary.get('error', '没有额外错误信息。')}",
                                "Rumble 的识别文本和原 SRT 文本会分别交给 PLaMo 翻译；中文字符串相似度仅是辅助线索，不是语义真值。"]
            (run_dir / "consensus_status.txt").write_text("\n".join(status_lines) + "\n", encoding="utf-8-sig")

        translation_failure_rows = [r for r in translation_rows if r.get("status") in {"failed", "not_requested", "suspected_untranslated"}]
        write_csv(run_dir / "translation_failures.csv", translation_failure_rows,
                  ["cue_index", "start", "end", "source_text", "translation_zh", "status", "error", "attempts", "quality_check"])
        write_csv(run_dir / "translation_suspects.csv",
                  [r for r in translation_rows if r.get("status") == "suspected_untranslated"],
                  ["cue_index", "start", "end", "source_text", "translation_zh", "status", "error", "attempts", "quality_check"])

        if reviewed_ids:
            for issue in issues:
                ids = set()
                for part in issue.cue_ids.split(","):
                    try:
                        ids.add(int(part.strip()))
                    except ValueError:
                        pass
                if ids and ids.issubset(reviewed_ids):
                    issue.severity = "reviewed"
                    issue.detail += "（本轮 decisions 已确认处理/保留）"

        # Always emit an automatic best-effort SRT when the source parsed cleanly.
        candidate = run_dir / subtitle_names["candidate"]
        auto_final = run_dir / subtitle_names["auto"]
        write_srt(candidate, decided_cues)
        auto_validation = validate_written_srt(candidate, len(decided_cues), metadata["duration"])
        auto_final_path: Path | None = None
        if not parse_errors and auto_validation["status"] == "PASS":
            shutil.copy2(candidate, auto_final)
            auto_final_path = auto_final
        else:
            # Keep a best-effort candidate for diagnosis but do not label it a final auto output.
            auto_validation["status"] = "PARTIAL_OR_REVIEW"

        # Final output starts from safe deterministic fixes. Rumble may only repair a cue
        # whose original text is empty/corrupted and whose timestamped segment uniquely
        # covers that cue; other disagreements remain suggestions and never overwrite text.
        final_srt_path: Path | None = None
        final_cues_for_output = [replace(c) for c in decided_cues]
        final_validation: dict[str, Any] = {"status": "NOT_GENERATED", "parse_errors": 0, "invalid_time_count": 0}
        if auto_final_path is not None:
            final_cues = [replace(c) for c in decided_cues]
            if final_decision_rows and consensus_summary.get("status") == "completed":
                try:
                    from consensus_review import apply_final_changes
                    final_cues = apply_final_changes(decided_cues, final_decision_rows)
                except Exception as final_apply_exc:
                    print(f"Rumble 安全修订应用失败，退回自动候选字幕：{final_apply_exc}")
                    final_cues = [replace(c) for c in decided_cues]
            final_srt_path = run_dir / subtitle_names["final"]
            write_srt(final_srt_path, final_cues)
            applied_ids = {int(r["cue_index"]) for r in final_decision_rows
                           if r.get("action") == "AUTO_REPAIR_CORRUPT_CUE_FROM_RUMBLE"}
            if applied_ids:
                for issue in issues:
                    issue_ids = _issue_cue_ids(issue)
                    if issue_ids and issue_ids.issubset(applied_ids) and issue.code in {"REPLACEMENT_CHARACTER", "EMPTY_TEXT"}:
                        issue.severity = "reviewed"
                        issue.detail += "（已由高覆盖率 Rumble 时间戳候选恢复；原文与修改记录见 final_decisions.csv）"
                reviewed_ids.update(applied_ids)
                safe_actions.extend([
                    {"action": "RUMBLE_REPAIR_CORRUPT_TEXT", "cue_index": str(r["cue_index"]),
                     "old_text": r.get("original_text", ""), "new_text": r.get("final_text", ""),
                     "reason": r.get("reason", ""), "source": "Rumble verbose_json timestamp alignment"}
                    for r in final_decision_rows if r.get("action") == "AUTO_REPAIR_CORRUPT_CUE_FROM_RUMBLE"
                ])
            final_validation = validate_written_srt(final_srt_path, len(decided_cues), metadata["duration"])
            if final_validation.get("status") != "PASS":
                final_srt_path = None
            else:
                final_cues_for_output = final_cues
                if translation_rows:
                    write_translation_srt(run_dir / subtitle_names["final_translation"], final_cues_for_output, translation_map, bilingual=False)
                    write_translation_srt(run_dir / subtitle_names["final_bilingual"], final_cues_for_output, translation_map, bilingual=True)

        count_rows, review_rows = build_issue_summaries(issues)
        write_csv(run_dir / "parse_issues.csv", parse_errors, ["block", "reason", "raw"])
        write_csv(run_dir / "issues.csv", [vars(x) for x in issues], ["severity", "code", "cue_ids", "start", "end", "detail", "text"])
        write_csv(run_dir / "issue_counts.csv", count_rows, ["severity", "code", "count"])
        write_csv(run_dir / "review_required.csv", review_rows, ["cue_index", "priority", "severity", "codes", "start", "end", "text", "details"])
        write_csv(run_dir / "overlaps.csv", overlaps, ["cue_a", "cue_b", "start_a", "end_a", "start_b", "end_b", "overlap_ms", "overlap_fraction_shorter", "text_a", "text_b"])
        silence_rows = [{"start": seconds_to_srt(s), "end": seconds_to_srt(min(e, metadata['duration'])), "duration_seconds": f"{min(e, metadata['duration'])-s:.3f}"} for s, e in silences if s < metadata["duration"]]
        write_csv(run_dir / "silence_intervals.csv", silence_rows, ["start", "end", "duration_seconds"])
        write_csv(run_dir / "clip_manifest.csv", manifest)
        action_rows = safe_actions + decision_actions
        write_csv(run_dir / "automatic_and_manual_actions.csv", action_rows)
        template_rows: dict[int, dict[str, str]] = {}
        for issue in issues:
            if issue.severity not in {"high", "review"}:
                continue
            for part in issue.cue_ids.split(","):
                try:
                    idx = int(part.strip())
                except ValueError:
                    continue
                if idx not in template_rows:
                    template_rows[idx] = {"cue_index": str(idx), "action": "", "new_text": "", "new_start": "", "new_end": "", "reason": issue.detail}
                elif issue.detail not in template_rows[idx]["reason"]:
                    template_rows[idx]["reason"] += "；" + issue.detail
        write_csv(run_dir / "review_actions_template.csv", list(template_rows.values()), ["cue_index", "action", "new_text", "new_start", "new_end", "reason"])
        if asr_rows:
            write_csv(run_dir / "asr_second_opinion.csv", asr_rows,
                      ["clip_id", "file", "kind", "cue_ids", "srt_expected_text", "clip_start", "clip_end",
                       "detected_language", "asr_text", "segments_json", "text_similarity_ratio", "status", "provider",
                       "latency_seconds", "error"])

        high_unresolved = sum(1 for i in issues if i.severity == "high")
        review_total = sum(1 for i in issues if i.severity == "review")
        info_total = sum(1 for i in issues if i.severity == "info")
        final_verified: Path | None = None
        finalize_note = f"本轮仅生成 {subtitle_names['auto']}；抽样确认版尚未生成。"
        if args.finalize:
            if parse_errors:
                finalize_note = f"未生成 {subtitle_names['verified']}：SRT 有 {len(parse_errors)} 个无法解析的字幕块。"
            elif high_unresolved:
                finalize_note = f"未生成 {subtitle_names['verified']}：仍有 {high_unresolved} 个结构性 high 项，请检查 review_required.csv。"
            elif not args.approve_samples:
                finalize_note = f"未生成 {subtitle_names['verified']}：还需明确确认已经试听本轮分层样本（追加 --approve-samples）。"
            elif final_srt_path is None:
                finalize_note = f"未生成 {subtitle_names['verified']}：{subtitle_names['final']} 未通过写出后完整性检查。"
            else:
                final_verified = run_dir / subtitle_names["verified"]
                shutil.copy2(final_srt_path, final_verified)
                finalize_note = f"已根据用户的抽样确认生成 {subtitle_names['verified']}；仍需理解抽样不等于逐词证明全部正确。"

        validation = {"auto_output": auto_validation, "final_verified_created": bool(final_verified),
                      "parse_errors": len(parse_errors), "unresolved_high": high_unresolved,
                      "review_signals": review_total, "info_signals": info_total,
                      "review_cue_count": len(review_rows), "overlap_pairs": len(overlaps),
                      "clip_count": sum(1 for m in manifest if m.get("status") == "ok"),
                      "clip_failures": sum(1 for m in manifest if m.get("status") != "ok"),
                      "random_sample_clips_requested": rumble_sampling_summary.get("low_risk_random_windows", args.sample_count),
                      "random_sample_clips_extracted": sum(1 for m in manifest if m["status"] == "ok" and m["kind"] in {"random_sample", "adaptive_sample"}),
                      "rumble_sampling": rumble_sampling_summary,
                      "language_code": language, "language_label": language_label,
                      "translation_mode": translation_mode, "translation_summary": translation_summary,
                      "translation_error": translation_error, "translation_target": args.translation_target,
                      "asr_summary": rumble_summary, "consensus_summary": consensus_summary,
                      "final_srt_path": str(final_srt_path) if final_srt_path else "",
                      "final_srt_validation": final_validation}
        auto_assessment = build_auto_assessment(validation, issues, overlaps, review_rows, manifest,
                                                translation_rows, asr_rows, parse_errors, language_label, rumble_summary)
        if consensus_summary.get("status") == "completed":
            auto_assessment["actions"].append(
                "两套 ASR 的替代文本已分别翻译成中文；高一致片段保留原文，分歧片段已生成 revision_suggestions.csv。"
            )
            auto_assessment["actions"].append(
                f"Rumble 时间戳成功对齐到 {consensus_summary.get('timestamp_aligned_cues', 0)} 条字幕；其中 {consensus_summary.get('cue_alternative_translations', 0)} 条已将替代文本单独翻译成中文。仅对空白/乱码且覆盖率≥75%的字幕自动修复 {consensus_summary.get('auto_repaired_corrupt_cues', 0)} 条，其它分歧只给出双语建议。"
            )
            if args.rumble_full_coverage:
                auto_assessment["actions"].append(
                    f"已请求全片第二套 ASR 覆盖：{rumble_summary.get('full_coverage_clips_completed', 0)}/{rumble_summary.get('full_coverage_clips_requested', 0)} 个全片分块识别成功。"
                )
        elif consensus_summary.get("status") in {"failed", "disabled_by_user", "no_rumble_rows"}:
            auto_assessment["actions"].append(
                "本轮未完成双版本中文对照判读；请查看 consensus_status.txt 或 rumble_status.txt。"
            )
        validation["auto_assessment"] = auto_assessment
        auto_assessment["actions"].append(
            "Rumble 复核模式={}；计划窗口={}；高风险={}；低风险随机抽样={}；抽样时长占比={:.1%}。详情见 rumble_sampling_summary.txt / rumble_sampling_plan.csv。".format(
                args.rumble_sampling_mode,
                rumble_sampling_summary.get("total_rumble_windows", 0),
                rumble_sampling_summary.get("high_risk_windows", 0),
                rumble_sampling_summary.get("low_risk_random_windows", 0),
                rumble_sampling_summary.get("sampling_fraction", 0.0),
            )
        )
        validation["auto_assessment"] = auto_assessment
        (run_dir / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8-sig")
        auto_assessment_path = write_auto_assessment(run_dir, auto_assessment)
        validation_lines = ["输出完整性验证", "=" * 60,
                            f"候选字幕预期条数：{auto_validation['expected_cues']}", f"重新解析条数：{auto_validation['parsed_cues']}",
                            f"解析问题：{auto_validation['parse_errors']}", f"无效/越界时间：{auto_validation['invalid_time_count']}",
                            f"验证状态：{auto_validation['status']}",
                            f"待复核字幕（按字幕去重）：{len(review_rows)}",
                            f"时间重叠对：{len(overlaps)}",
                            f"音频片段提取成功：{validation['clip_count']}；失败：{validation['clip_failures']}",
                            f"全片分层样本提取：{validation['random_sample_clips_extracted']} / {args.sample_count}",
                            f"本地 PLaMo 翻译：{translation_mode}；成功 {translation_summary.get('translated',0)}；失败 {translation_summary.get('failed',0)}；目标 {args.translation_target}",
                            f"第二套 ASR：{rumble_summary.get('provider', 'Rumble-2-Flash')}；状态 {rumble_summary.get('status', 'unknown')}；成功 {rumble_summary.get('clips_completed',0)}；失败 {rumble_summary.get('clips_failed',0)}；全片覆盖 {rumble_summary.get('full_coverage_clips_completed',0)}/{rumble_summary.get('full_coverage_clips_requested',0)}",
                            f"两套 ASR 中文对照：{consensus_summary.get('status', '未运行')}；两版均成功翻译 {consensus_summary.get('clips_translated_both',0)}；明显分歧 {consensus_summary.get('strong_disagreement',0)}；字幕级替代中文翻译 {consensus_summary.get('cue_alternative_translations',0)}；Rumble 安全恢复受损字幕 {consensus_summary.get('auto_repaired_corrupt_cues',0)}",
                            f"最终候选 SRT：{final_srt_path or '未生成'}；验证状态：{final_validation.get('status', 'NOT_GENERATED')}",
                            f"自动判读状态：{auto_assessment['status_label']}；详细建议见 AUTO_ASSESSMENT.txt 和 report.html 顶部。",
                            "复核清单、中文辅助译文和音频片段已自动嵌入 report.html；无需手动逐个打开 CSV。",
                            "说明：PASS 只表示 SRT 文件可重新解析、条数一致且时间没有结构性越界；不代表语音逐字内容已人工验证。"]
        (run_dir / "validation_summary.txt").write_text("\n".join(validation_lines) + "\n", encoding="utf-8-sig")

        info_unique = len(review_rows)
        summary = [
            "Audio-SRT QA Workbench 1.6 检查摘要", "=" * 68,
            f"媒体：{audio}", f"SRT：{srt}", f"音频时长：{metadata['duration']:.3f}s",
            f"媒体格式：{metadata['format'].get('format_name', '')}", f"音频流索引：{args.audio_stream_index}",
            f"检测到的音频流：{json.dumps(metadata['audio_streams'], ensure_ascii=False)}",
            f"SRT 编码：{encoding}", f"语言/文字策略：{language_label}（{language}）",
            f"有效字幕：{len(decided_cues)}", f"无法解析的 SRT 块：{len(parse_errors)}", f"静音区间：{len(silences)}",
            f"异常信号总数：{len(issues)}（注意：信号次数不等于错误字幕数）",
            f"信号级别：high={high_unresolved}, review={review_total}, info={info_total}",
            f"带 high/review 信号的不同字幕：{len(review_rows)}", f"时间重叠对：{len(overlaps)}",
            f"成功提取音频片段：{sum(1 for m in manifest if m['status']=='ok')}（其中全片抽样 {sum(1 for m in manifest if m['status']=='ok' and m['kind']=='random_sample')}）",
            f"安全格式修复：{len(safe_actions)}", f"人工决策：{len(decision_actions)}", f"第二套 ASR：{rumble_summary.get('provider', 'Rumble-2-Flash')} / {rumble_summary.get('status', '未启用')}（成功 {rumble_summary.get('clips_completed',0)}，失败 {rumble_summary.get('clips_failed',0)}；全片覆盖 {rumble_summary.get('full_coverage_clips_completed',0)}/{rumble_summary.get('full_coverage_clips_requested',0)}）", "",
            "输出文件：", f"  自动候选版：{auto_final_path or '未生成（解析错误或写出验证未通过）'}",
            f"  最终候选版：{final_srt_path or '未生成（请查看验证状态）'}",
            f"  最终版结构验证：{final_validation.get('status', 'NOT_GENERATED')}",
            f"  原始候选文件：{candidate}", f"  抽样确认版：{final_verified or '本轮未生成'}",
            f"  HTML 报告：{run_dir / 'report.html'}", f"  复核清单：{run_dir / 'review_required.csv'}",
            f"  信号分类统计：{run_dir / 'issue_counts.csv'}", f"  所有信号：{run_dir / 'issues.csv'}",
            f"  重叠清单：{run_dir / 'overlaps.csv'}", f"  音频片段清单：{run_dir / 'clip_manifest.csv'}",
            f"  结构验证：{run_dir / 'validation_summary.txt'}",
            f"  Rumble 状态：{run_dir / 'rumble_status.txt'}",
            f"  第二套 ASR 对照：{run_dir / 'asr_second_opinion.csv' if args.verify_asr else '本轮关闭'}",
            f"  两套 ASR 中文对照：{run_dir / 'asr_consensus_review.csv' if consensus_summary.get('status') == 'completed' else '未生成'}",
            f"  自动修订建议：{run_dir / 'revision_suggestions.csv' if consensus_summary.get('status') == 'completed' else '未生成'}",
            f"  字幕级 Rumble 候选：{run_dir / 'cue_revision_candidates.csv' if consensus_summary.get('status') == 'completed' else '未生成'}",
            f"  最终版本修改记录：{run_dir / 'final_decisions.csv' if consensus_summary.get('status') == 'completed' else '未生成'}",
            f"  Rumble 服务日志：{run_dir / 'rumble_server.log' if args.verify_asr else '本轮关闭'}",
            f"  自动判读：{auto_assessment_path}",
            f"  翻译失败/未请求清单：{run_dir / 'translation_failures.csv'}",
            f"  本地翻译状态：{run_dir / 'translation_status.txt'}",
            f"  中文翻译 SRT：{run_dir / subtitle_names['translation'] if translation_rows else '未生成'}",
            f"  原始双语 SRT：{run_dir / subtitle_names['bilingual'] if translation_rows else '未生成'}",
            f"  最终候选中文 SRT：{run_dir / subtitle_names['final_translation'] if translation_rows and final_srt_path else '未生成'}",
            f"  最终候选双语 SRT：{run_dir / subtitle_names['final_bilingual'] if translation_rows and final_srt_path else '未生成'}",
            f"  中文翻译 CSV：{run_dir / 'translations_zh.csv' if translation_rows else '未生成'}", "",
            f"本地 PLaMo 翻译：{translation_mode}；成功 {translation_summary.get('translated',0)}；失败 {translation_summary.get('failed',0)}；目标 {args.translation_target}",
            f"处理原则：{subtitle_names['auto']} 是确定性安全修复候选；{subtitle_names['final']} 是本轮最终候选。Rumble 只对时间戳可唯一对齐且原文为空/乱码的字幕做自动恢复；其它分歧会把两版原文分别翻译成中文并结合上下文给出建议，不以二选一猜测覆盖原文。",
            f"两套 ASR 中文对照：{consensus_summary.get('status', '未运行')}；字幕级双语候选 {consensus_summary.get('cue_alternative_translations', 0)} 条；自动恢复 {consensus_summary.get('auto_repaired_corrupt_cues', 0)} 条受损字幕；详细见 asr_consensus_review.csv / cue_revision_candidates.csv / revision_suggestions.csv。",
            f"{subtitle_names['verified']} 需要用户明确确认抽听样本，且不存在未处理的结构性 high 项。抽样试听不等于逐词验证全部语音。",
            finalize_note,
        ]
        (run_dir / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8-sig")
        report_path = run_dir / "report.html"
        report = make_html(run_dir, audio, srt, metadata, decided_cues, issues, overlaps, manifest, encoding, silences,
                           asr_rows, final_verified, auto_final_path, language_label, review_rows, validation, translation_rows, auto_assessment,
                           consensus_rows, final_srt_path, consensus_summary, cue_candidate_rows)
        report_path.write_text(report, encoding="utf-8-sig")
        (run_dir / "ffmpeg_silence_detection.log").write_text(silence_log, encoding="utf-8-sig")
        start_here_path = write_start_here(run_dir, validation, review_rows, manifest, auto_final_path, report_path, auto_assessment, subtitle_names)
        with start_here_path.open("a", encoding="utf-8-sig") as handle:
            handle.write("\n最终候选 SRT：{}\n".format(final_srt_path or "未生成"))
            handle.write("最终 SRT 验证：{}\n".format(final_validation.get("status", "NOT_GENERATED")))
            handle.write("双 ASR 中文对照：{}\n".format(run_dir / "asr_consensus_review.csv" if consensus_summary.get("status") == "completed" else "未生成"))
            handle.write("修订建议：{}\n".format(run_dir / "revision_suggestions.csv" if consensus_summary.get("status") == "completed" else "未生成"))
            handle.write("最终修改记录：{}\n".format(run_dir / "final_decisions.csv" if consensus_summary.get("status") == "completed" else "未生成"))

        print("\n检查完成。")
        print_run_dashboard(validation, review_rows, manifest, auto_final_path, report_path, start_here_path, auto_assessment)
        print(f"最终候选 SRT：{final_srt_path or '未生成'}")
        print(f"ASR 对照与中文建议：{run_dir / 'asr_consensus_review.csv' if consensus_summary.get('status') == 'completed' else '未生成'}")
        if args.finalize:
            print(finalize_note)
        if not args.no_open_report:
            try:
                opened = webbrowser.open(report_path.resolve().as_uri())
                print("已请求打开 HTML 总报告。" if opened else "未能自动打开浏览器；请手动打开 report.html。")
            except Exception as open_exc:
                print(f"自动打开报告失败：{open_exc}；请手动打开 report.html。")
        if resume_marker is not None:
            _atomic_json(resume_marker, {
                "version": 1, "status": "completed", "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "identity": resume_identity, "run_dir": str(run_dir),
                "final_srt_path": str(final_srt_path) if final_srt_path else "",
                "report_path": str(report_path), "translation_status": translation_summary,
                "rumble_status": rumble_summary,
            })
        return 0
    except Exception as exc:
        (run_dir / "ERROR.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8-sig")
        if resume_marker is not None:
            try:
                _atomic_json(resume_marker, {
                    "version": 1, "status": "failed", "failed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "identity": resume_identity, "run_dir": str(run_dir), "error": f"{type(exc).__name__}: {exc}",
                })
            except Exception:
                pass
        print(f"运行失败：{exc}")
        print(f"错误记录：{run_dir / 'ERROR.txt'}")
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
