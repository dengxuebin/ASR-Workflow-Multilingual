#!/usr/bin/env python3
"""Batch transcribe a long video with CrispASR Haas-ja, overlapping chunks and resume.

Windows/Cmder example (10-minute preview):
  python haas_batch_transcribe_v2.py "input\\source.mp4" --chunk-seconds 600 --limit-seconds 600 --overlap-seconds 3 --output-dir "output\\source-batch-ovl3"

Full video:
  python haas_batch_transcribe_v2.py "input\\source.mp4" --chunk-seconds 600 --overlap-seconds 3 --output-dir "output\\source-batch-ovl3"

Each chunk has a core interval plus audio context on both sides. Candidate cues
from overlaps are reconciled after all chunks are processed. V3.1 also uses the
JSON word timestamps to trim a duplicated tail from an earlier cue when a later
chunk contains the same overlapping speech plus its continuation.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

TIME_RE = re.compile(r"^(\d{2,}):(\d{2}):(\d{2}),(\d{3})$")
RANGE_RE = re.compile(r"^(\d{2,}:\d{2}:\d{2},\d{3})\s+-->\s+(\d{2,}:\d{2}:\d{2},\d{3})$")


@dataclass
class Cue:
    start_ms: int
    end_ms: int
    text: str


@dataclass
class CandidateCue:
    chunk_index: int
    cue: Cue
    core_start_ms: int
    core_end_ms: int


@dataclass(frozen=True)
class TimedWord:
    start_ms: int
    end_ms: int
    text: str


def run_logged(cmd: list[str], log_path: Path, cwd: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("COMMAND: " + subprocess.list2cmdline(cmd) + "\n\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"命令失败（退出码 {proc.returncode}），请查看日志：{log_path}")


def probe_duration(ffprobe: str, input_file: Path, cwd: Path) -> float:
    cmd = [ffprobe, "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", str(input_file)]
    result = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError("ffprobe 无法读取输入文件：\n" + result.stderr.strip())
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"无法解析媒体时长：{result.stdout!r}") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"媒体时长无效：{duration}")
    return duration


def parse_srt_time(value: str) -> int:
    match = TIME_RE.match(value.strip())
    if not match:
        raise ValueError(f"无效 SRT 时间：{value}")
    h, m, s, ms = (int(x) for x in match.groups())
    if m >= 60 or s >= 60 or ms >= 1000:
        raise ValueError(f"无效 SRT 时间：{value}")
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def format_srt_time(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def read_srt(path: Path, offset_ms: int = 0) -> list[Cue]:
    raw = path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\s*\r?\n", raw.strip()) if raw.strip() else []
    cues: list[Cue] = []
    for block in blocks:
        lines = [line.rstrip("\r") for line in block.splitlines() if line.strip()]
        if len(lines) < 3:
            continue
        time_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_index is None:
            continue
        match = RANGE_RE.match(lines[time_index].strip())
        if not match:
            continue
        start = parse_srt_time(match.group(1)) + offset_ms
        end = parse_srt_time(match.group(2)) + offset_ms
        text = "\n".join(lines[time_index + 1:]).strip()
        if text and end > start:
            cues.append(Cue(start, end, text))
    return cues


def read_json_words(path: Path, offset_ms: int = 0) -> list[TimedWord]:
    """Read original Haas word timings and convert them to global milliseconds."""
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return []
    transcription = data.get("transcription", [])
    result: list[TimedWord] = []
    if not isinstance(transcription, list):
        return result
    for segment in transcription:
        if not isinstance(segment, dict):
            continue
        raw = segment.get("words")
        if not isinstance(raw, list) or not raw:
            raw = segment.get("tokens", [])
        if not isinstance(raw, list):
            continue
        for item in raw:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            offsets = item.get("offsets") if isinstance(item.get("offsets"), dict) else {}
            try:
                if offsets.get("from") is not None and offsets.get("to") is not None:
                    start = int(round(float(offsets["from"])))
                    end = int(round(float(offsets["to"])))
                elif item.get("t0") is not None and item.get("t1") is not None:
                    # CrispASR word t0/t1 are centiseconds when offsets are absent.
                    start = int(round(float(item["t0"]) * 10))
                    end = int(round(float(item["t1"]) * 10))
                else:
                    continue
            except (TypeError, ValueError):
                continue
            if text and end > start:
                result.append(TimedWord(offset_ms + start, offset_ms + end, text))
    result.sort(key=lambda item: (item.start_ms, item.end_ms))
    return result


def write_srt(path: Path, cues: Iterable[Cue]) -> None:
    lines: list[str] = []
    for index, cue in enumerate(cues, start=1):
        lines.extend([str(index), f"{format_srt_time(cue.start_ms)} --> {format_srt_time(cue.end_ms)}", cue.text, ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def tail_summary(log_path: Path) -> str:
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    wanted = [line.strip() for line in lines if "route=haas-longform" in line or "transcribed " in line]
    return " | ".join(wanted[-2:])


def normalize_cue_text(text: str) -> str:
    """Normalize text for boundary duplicate comparison, without rewriting output."""
    value = unicodedata.normalize("NFKC", text).casefold()
    # Ignore whitespace and common punctuation only for matching.
    return "".join(ch for ch in value if not ch.isspace() and ch not in "、。，．！？!?・…‥「」『』（）()［］[]")


def temporal_overlap_ratio(a: Cue, b: Cue) -> float:
    intersection = max(0, min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms))
    shorter = max(1, min(a.end_ms - a.start_ms, b.end_ms - b.start_ms))
    return intersection / shorter


def are_boundary_duplicates(a: CandidateCue, b: CandidateCue,
                            similarity_threshold: float = 0.68) -> tuple[bool, float, float]:
    """Compare only neighboring chunks; avoid merging unrelated simultaneous speech."""
    if abs(a.chunk_index - b.chunk_index) != 1:
        return False, 0.0, 0.0
    na = normalize_cue_text(a.cue.text)
    nb = normalize_cue_text(b.cue.text)
    if not na or not nb:
        return False, 0.0, 0.0
    sim = difflib.SequenceMatcher(None, na, nb, autojunk=False).ratio()
    overlap = temporal_overlap_ratio(a.cue, b.cue)
    contained = (min(len(na), len(nb)) >= 4 and (na in nb or nb in na))
    # Either the same utterance substantially occupies the same time, or it is
    # an almost-identical short cue whose aligner shifted one edge slightly.
    duplicate = (overlap >= 0.50 and (sim >= similarity_threshold or contained)) or (
        sim >= 0.90 and abs(a.cue.start_ms - b.cue.start_ms) <= 1500
        and abs(a.cue.end_ms - b.cue.end_ms) <= 1500
    )
    return duplicate, sim, overlap


def choose_boundary_candidate(a: CandidateCue, b: CandidateCue) -> CandidateCue:
    """Prefer the fuller transcript; keep its original timing and literal text."""
    ta = normalize_cue_text(a.cue.text)
    tb = normalize_cue_text(b.cue.text)
    # Prefer a longer non-empty transcription. On ties, prefer the cue with the
    # larger overlap with its own core; then prefer the earlier chunk for stability.
    if len(ta) != len(tb):
        return a if len(ta) > len(tb) else b
    def own_core_overlap(item: CandidateCue) -> int:
        return max(0, min(item.cue.end_ms, item.core_end_ms) - max(item.cue.start_ms, item.core_start_ms))
    oa, ob = own_core_overlap(a), own_core_overlap(b)
    if oa != ob:
        return a if oa > ob else b
    return a if a.chunk_index < b.chunk_index else b


def reconcile_boundary_candidates(candidates: list[CandidateCue]) -> tuple[list[CandidateCue], list[dict]]:
    """Keep candidates from overlap areas and reconcile near-duplicate neighboring-chunk cues.

    Unlike midpoint ownership, this does not discard a cue merely because two
    chunks place its midpoint on opposite sides of a core boundary. Candidate
    duplicates are compared by both timing overlap and normalized text. Different
    text is retained and recorded for review rather than silently discarded.
    """
    ordered = sorted(candidates, key=lambda item: (item.cue.start_ms, item.cue.end_ms, item.chunk_index))
    kept: list[CandidateCue] = []
    reviews: list[dict] = []
    for candidate in ordered:
        duplicate_at = None
        duplicate_info = None
        # Only a small trailing window can overlap in time; chunk ids must be adjacent.
        for idx in range(max(0, len(kept) - 12), len(kept)):
            prev = kept[idx]
            duplicate, sim, overlap = are_boundary_duplicates(candidate, prev)
            if duplicate:
                duplicate_at = idx
                duplicate_info = (prev, sim, overlap)
                break
        if duplicate_at is None:
            kept.append(candidate)
            continue
        prev, sim, overlap = duplicate_info
        chosen = choose_boundary_candidate(prev, candidate)
        discarded = candidate if chosen is prev else prev
        kept[duplicate_at] = chosen
        reviews.append({
            "action": "deduplicated_similar_overlap_cues",
            "kept_chunk_index": chosen.chunk_index,
            "discarded_chunk_index": discarded.chunk_index,
            "kept_start": format_srt_time(chosen.cue.start_ms),
            "kept_end": format_srt_time(chosen.cue.end_ms),
            "kept_text": chosen.cue.text,
            "discarded_start": format_srt_time(discarded.cue.start_ms),
            "discarded_end": format_srt_time(discarded.cue.end_ms),
            "discarded_text": discarded.cue.text,
            "text_similarity": round(sim, 3),
            "temporal_overlap_ratio": round(overlap, 3),
        })
    kept.sort(key=lambda item: (item.cue.start_ms, item.cue.end_ms))
    return kept, reviews


def reconcile_partial_overlap_tails(
    candidates: list[CandidateCue],
    words_by_chunk: dict[int, list[TimedWord]],
    similarity_threshold: float = 0.60,
    start_tolerance_ms: int = 150,
) -> list[dict]:
    """Trim a duplicated *tail* of an earlier cue when the next chunk has the same speech.

    This handles partial-cue duplication: e.g. chunk A has
    '...大丈夫ああじゃあ' while chunk B has 'はあじゃごちそうになります'.
    Whole-cue deduplication cannot safely remove A because its leading clause is
    unique. We retain A's word-timed prefix up to the last word before B starts,
    and let B carry the overlapping utterance and its continuation.

    The operation is deliberately conservative: only adjacent chunks, an actual
    cue-time overlap, closely aligned word starts, and similar overlap-tail text
    can trigger a trim. All changes are recorded in boundary_review.json.
    """
    ordered = sorted(candidates, key=lambda item: (item.cue.start_ms, item.cue.end_ms, item.chunk_index))
    reviews: list[dict] = []
    for left in ordered:
        # A left cue can only be trimmed in favor of a later chunk's cue.
        for right in ordered:
            if right.chunk_index != left.chunk_index + 1:
                continue
            if left.core_end_ms != right.core_start_ms:
                continue
            if not (left.cue.start_ms < right.cue.start_ms < left.cue.end_ms):
                continue
            overlap_ms = left.cue.end_ms - right.cue.start_ms
            if overlap_ms < 250:
                continue

            left_words = [w for w in words_by_chunk.get(left.chunk_index, [])
                          if w.start_ms >= left.cue.start_ms - 80 and w.end_ms <= left.cue.end_ms + 80]
            right_words = [w for w in words_by_chunk.get(right.chunk_index, [])
                           if w.start_ms >= right.cue.start_ms - start_tolerance_ms
                           and w.start_ms <= left.cue.end_ms + start_tolerance_ms]
            # Select the earlier chunk's timed tail beginning at the later cue's
            # start, and the later chunk's matching prefix in the overlapping time.
            left_tail = [w for w in left_words if w.start_ms >= right.cue.start_ms - start_tolerance_ms]
            right_prefix = [w for w in right_words if w.start_ms <= left.cue.end_ms]
            left_text = "".join(w.text for w in left_tail)
            right_text = "".join(w.text for w in right_prefix)
            norm_left = normalize_cue_text(left_text)
            norm_right = normalize_cue_text(right_text)
            if len(norm_left) < 2 or len(norm_right) < 2:
                continue
            similarity = difflib.SequenceMatcher(None, norm_left, norm_right, autojunk=False).ratio()
            if similarity < similarity_threshold:
                continue
            if not left_tail or not right_prefix:
                continue
            # The two chunk decodes should be anchored to the same acoustic event.
            if abs(left_tail[0].start_ms - right_prefix[0].start_ms) > start_tolerance_ms:
                continue

            # Keep only the unique, word-timed prefix from the earlier cue.
            unique_words = [w for w in left_words if w.end_ms <= right.cue.start_ms]
            if not unique_words:
                continue
            trimmed_text = "".join(w.text for w in unique_words).strip()
            normalized_trimmed = normalize_cue_text(trimmed_text)
            normalized_original = normalize_cue_text(left.cue.text)
            # Guard against JSON/SRT text mismatch; only trim if the reconstructed
            # prefix is actually a prefix of the emitted cue text.
            if not normalized_trimmed or not normalized_original.startswith(normalized_trimmed):
                continue
            new_end = max(w.end_ms for w in unique_words)
            if new_end <= left.cue.start_ms or new_end >= left.cue.end_ms:
                continue
            old_end = left.cue.end_ms
            old_text = left.cue.text
            left.cue = Cue(left.cue.start_ms, new_end, trimmed_text)
            reviews.append({
                "action": "trimmed_partial_overlap_tail",
                "earlier_chunk_index": left.chunk_index,
                "later_chunk_index": right.chunk_index,
                "original_start": format_srt_time(left.cue.start_ms),
                "original_end": format_srt_time(old_end),
                "trimmed_end": format_srt_time(new_end),
                "original_text": old_text,
                "kept_prefix_text": trimmed_text,
                "overlapping_tail_from_earlier_chunk": left_text,
                "overlapping_prefix_from_later_chunk": right_text,
                "text_similarity": round(similarity, 3),
                "cue_overlap_ms": overlap_ms,
            })
            # Do not trim the same cue more than once.
            break
    ordered.sort(key=lambda item: (item.cue.start_ms, item.cue.end_ms))
    return reviews


def audit_remaining_overlaps(candidates: list[CandidateCue]) -> list[dict]:
    """Report any residual SRT cue overlaps without deleting distinct text."""
    ordered = sorted(candidates, key=lambda item: (item.cue.start_ms, item.cue.end_ms))
    reports: list[dict] = []
    active: list[CandidateCue] = []
    for current in ordered:
        active = [item for item in active if item.cue.end_ms > current.cue.start_ms]
        for previous in active:
            overlap_ms = min(previous.cue.end_ms, current.cue.end_ms) - max(previous.cue.start_ms, current.cue.start_ms)
            if overlap_ms > 0:
                reports.append({
                    "action": "unresolved_temporal_overlap",
                    "chunk_a": previous.chunk_index,
                    "chunk_b": current.chunk_index,
                    "cue_a_start": format_srt_time(previous.cue.start_ms),
                    "cue_a_end": format_srt_time(previous.cue.end_ms),
                    "cue_a_text": previous.cue.text,
                    "cue_b_start": format_srt_time(current.cue.start_ms),
                    "cue_b_end": format_srt_time(current.cue.end_ms),
                    "cue_b_text": current.cue.text,
                    "overlap_ms": overlap_ms,
                    "note": "不同字幕仍有时间重叠；为避免误删真实对话，脚本保留两条并交由复核。",
                })
        active.append(current)
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="按固定核心时长+重叠上下文运行 Haas-ja，并对账边界字幕生成完整时间轴 SRT。")
    parser.add_argument("input", help="输入视频，例如 input\\source.mp4")
    parser.add_argument("--chunk-seconds", type=int, default=600, help="每个核心分段秒数，默认 600（10 分钟）")
    parser.add_argument("--overlap-seconds", type=float, default=3.0,
                        help="每段在前后额外读取的上下文秒数，默认 3；相邻分段候选字幕在最后统一对账")
    parser.add_argument("--limit-seconds", type=float, default=0,
                        help="仅处理开头指定秒数；0 表示完整文件。预览时末尾仍会读取 overlap 上下文")
    parser.add_argument("--output-dir", default="", help="输出目录；默认 output\\<视频名>-batch-v2")
    parser.add_argument("--crispasr", default="crispasr.exe", help="crispasr 可执行文件路径")
    parser.add_argument("--model", default=r"models\haas-ja-v1.0-q8_0.gguf", help="Haas-ja GGUF 模型路径")
    parser.add_argument("--postprocessor", default="haas_json_to_srt_v2_1.py", help="V2.1 字幕后处理脚本路径")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg 可执行文件或 PATH 命令")
    parser.add_argument("--ffprobe", default="ffprobe", help="ffprobe 可执行文件或 PATH 命令")
    parser.add_argument("--language", default="ja", help="识别语言，默认 ja")
    parser.add_argument("--threads", type=int, default=8, help="ASR 线程数，默认 8")
    parser.add_argument("--device", type=int, default=0, help="Vulkan 设备编号，默认 0")
    parser.add_argument("--gap-ms", type=int, default=650)
    parser.add_argument("--max-duration", type=float, default=8.0)
    parser.add_argument("--max-chars", type=int, default=32)
    parser.add_argument("--short-ms", type=int, default=700)
    parser.add_argument("--short-chars", type=int, default=1)
    parser.add_argument("--merge-gap-ms", type=int, default=1000)
    parser.add_argument("--hard-gap-ms", type=int, default=1200)
    parser.add_argument("--boundary-join-ms", type=int, default=250)
    parser.add_argument("--tokenizer", choices=["tinysegmenter", "none", "sudachi"], default="tinysegmenter")
    parser.add_argument("--force", action="store_true", help="强制重新处理所有分段；默认复用已完成文件")
    args = parser.parse_args()

    if args.chunk_seconds <= 0 or args.threads <= 0 or args.max_duration <= 0 or args.max_chars <= 0:
        parser.error("chunk-seconds、threads、max-duration、max-chars 必须大于 0")
    if not math.isfinite(args.overlap_seconds) or args.overlap_seconds < 0:
        parser.error("overlap-seconds 必须是大于或等于 0 的有限数值")
    if args.overlap_seconds >= args.chunk_seconds:
        parser.error("overlap-seconds 必须小于 chunk-seconds")
    if args.limit_seconds < 0:
        parser.error("limit-seconds 不能小于 0")

    tool_dir = Path(__file__).resolve().parent
    input_file = Path(args.input).expanduser().resolve()
    if not input_file.is_file():
        print(f"找不到输入视频：{input_file}", file=sys.stderr)
        return 2

    def resolve_tool_path(value: str) -> str:
        p = Path(value)
        if p.is_absolute():
            return str(p)
        local = (tool_dir / p).resolve()
        return str(local) if local.exists() else value

    crispasr = resolve_tool_path(args.crispasr)
    model = Path(resolve_tool_path(args.model))
    postprocessor = Path(resolve_tool_path(args.postprocessor))
    for label, path in [("crispasr", Path(crispasr)), ("Haas-ja 模型", model), ("字幕后处理脚本", postprocessor)]:
        if not path.is_file():
            print(f"找不到{label}：{path}", file=sys.stderr)
            return 2

    try:
        duration = probe_duration(args.ffprobe, input_file, tool_dir)
    except Exception as exc:
        print(f"读取视频时长失败：{exc}", file=sys.stderr)
        return 2

    work_duration = min(duration, args.limit_seconds) if args.limit_seconds > 0 else duration
    if work_duration <= 0:
        print("处理时长为 0。", file=sys.stderr)
        return 2

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser()
        if not output_dir.is_absolute():
            output_dir = (Path.cwd() / output_dir).resolve()
    else:
        output_dir = (Path.cwd() / "output" / f"{input_file.stem}-batch-v3").resolve()
    chunks_dir = output_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    total_chunks = math.ceil(work_duration / args.chunk_seconds)
    print(f"输入：{input_file}")
    print(f"视频总时长：{duration:.3f} 秒；本次核心处理范围：0–{work_duration:.3f} 秒")
    print(f"核心分段：{args.chunk_seconds} 秒/段；前后重叠上下文：{args.overlap_seconds:g} 秒；共 {total_chunks} 段")
    print(f"输出目录：{output_dir}")
    print("去重策略：收集重叠区全部字幕候选，结束后按相邻分段的时间重合与文本相似度去重。")

    manifest_path = output_dir / "manifest.json"
    all_candidates: list[CandidateCue] = []
    words_by_chunk: dict[int, list[TimedWord]] = {}
    failures: list[str] = []
    chunk_records: list[dict] = []

    for idx in range(total_chunks):
        core_start = idx * args.chunk_seconds
        core_end = min(work_duration, (idx + 1) * args.chunk_seconds)
        media_start = max(0.0, core_start - args.overlap_seconds)
        # Use the actual media duration, not preview limit, to give the last preview chunk right-side context.
        media_end = min(duration, core_end + args.overlap_seconds)
        media_duration = media_end - media_start
        tag = (f"part_{idx:03d}_core_{int(core_start):06d}-{int(math.ceil(core_end)):06d}"
               f"_ovl_{int(round(args.overlap_seconds * 1000)):04d}ms")
        wav_path = chunks_dir / f"{tag}.wav"
        prefix = chunks_dir / tag
        json_path = Path(str(prefix) + ".json")
        asr_srt_path = Path(str(prefix) + ".srt")
        asr_log = Path(str(prefix) + ".asr.log")
        readable_srt = Path(str(prefix) + "_readable.srt")
        post_log = Path(str(prefix) + ".post.log")
        core_start_ms = int(round(core_start * 1000))
        core_end_ms = int(round(core_end * 1000))

        print(f"\n[{idx + 1}/{total_chunks}] 核心 {core_start:.0f}–{core_end:.0f} 秒；实际识别音频 {media_start:.0f}–{media_end:.0f} 秒")
        try:
            if not args.force and readable_srt.is_file() and readable_srt.stat().st_size > 0:
                print("  已有后处理字幕，跳过提取和识别（断点续跑）。")
            else:
                if args.force or not wav_path.is_file() or wav_path.stat().st_size == 0:
                    ffmpeg_cmd = [args.ffmpeg, "-hide_banner", "-y", "-ss", f"{media_start:.3f}",
                                  "-i", str(input_file), "-t", f"{media_duration:.3f}",
                                  "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                                  "-c:a", "pcm_s16le", str(wav_path)]
                    run_logged(ffmpeg_cmd, Path(str(prefix) + ".ffmpeg.log"), tool_dir)
                if args.force or not json_path.is_file() or json_path.stat().st_size == 0:
                    crisp_cmd = [crispasr, "--gpu-backend", "vulkan", "-dev", str(args.device),
                                 "--backend", "haas", "-m", str(model), "-f", str(wav_path),
                                 "-l", args.language, "-t", str(args.threads),
                                 "-ojf", "-osrt", "-v", "-of", str(prefix)]
                    run_logged(crisp_cmd, asr_log, tool_dir)
                    if not json_path.is_file() or json_path.stat().st_size == 0:
                        raise RuntimeError(f"CrispASR 命令结束，但没有生成 JSON：{json_path}")
                    print("  ASR：" + (tail_summary(asr_log) or "完成"))
                if args.force or not readable_srt.is_file() or readable_srt.stat().st_size == 0:
                    post_cmd = [sys.executable, str(postprocessor), str(json_path),
                                "--tokenizer", args.tokenizer,
                                "--gap-ms", str(args.gap_ms),
                                "--max-duration", str(args.max_duration),
                                "--max-chars", str(args.max_chars),
                                "--short-ms", str(args.short_ms),
                                "--short-chars", str(args.short_chars),
                                "--merge-gap-ms", str(args.merge_gap_ms),
                                "--hard-gap-ms", str(args.hard_gap_ms),
                                "--boundary-join-ms", str(args.boundary_join_ms),
                                "-o", str(readable_srt)]
                    run_logged(post_cmd, post_log, tool_dir)
                    if not readable_srt.is_file() or readable_srt.stat().st_size == 0:
                        raise RuntimeError(f"后处理结束，但没有生成字幕：{readable_srt}")
                    print("  后处理字幕：完成")

            # SRT cue times are relative to the overlapped media start. Keep all
            # candidates for boundary reconciliation; do not midpoint-filter yet.
            media_offset_ms = int(round(media_start * 1000))
            global_cues = read_srt(readable_srt, media_offset_ms)
            words_by_chunk[idx] = read_json_words(json_path, media_offset_ms)
            candidates = [CandidateCue(idx, cue, core_start_ms, core_end_ms) for cue in global_cues]
            all_candidates.extend(candidates)
            record = {
                "index": idx,
                "core_start_seconds": core_start,
                "core_end_seconds": core_end,
                "media_start_seconds": media_start,
                "media_end_seconds": media_end,
                "media_duration_seconds": media_duration,
                "overlap_seconds": args.overlap_seconds,
                "status": "done",
                "json": str(json_path),
                "readable_srt": str(readable_srt),
                "asr_log": str(asr_log),
                "candidate_cues_for_boundary_reconciliation": len(global_cues),
            }
            chunk_records.append(record)
            print(f"  识别字幕 {len(global_cues)} 条；暂时全部保留为边界候选")
        except Exception as exc:
            failure = f"{tag}: {exc}"
            failures.append(failure)
            chunk_records.append({
                "index": idx, "core_start_seconds": core_start,
                "core_end_seconds": core_end, "media_start_seconds": media_start,
                "media_end_seconds": media_end, "status": "failed", "error": str(exc)
            })
            print(f"  失败：{exc}", file=sys.stderr)
            # Stop at first failure. Existing completed chunk files remain for resume.
            manifest = {
                "input": str(input_file), "duration_seconds": duration,
                "processed_core_seconds": work_duration, "chunk_seconds": args.chunk_seconds,
                "overlap_seconds": args.overlap_seconds, "language": args.language,
                "model": str(model), "postprocessor": str(postprocessor),
                "whole_video_complete": False, "status": "failed", "chunks": chunk_records,
            }
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            break

        manifest = {
            "input": str(input_file), "duration_seconds": duration,
            "processed_core_seconds": work_duration, "chunk_seconds": args.chunk_seconds,
            "overlap_seconds": args.overlap_seconds, "language": args.language,
            "model": str(model), "postprocessor": str(postprocessor),
            "whole_video_complete": False, "status": "running", "chunks": chunk_records,
            "completed_core_seconds": min(work_duration, core_end),
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if failures:
        print("\n批处理未全部完成。已完成分段文件保留；修复问题后用相同命令重新运行即可续跑。", file=sys.stderr)
        for item in failures:
            print(" - " + item, file=sys.stderr)
        return 1

    reconciled_candidates, boundary_reviews = reconcile_boundary_candidates(all_candidates)
    partial_reviews = reconcile_partial_overlap_tails(reconciled_candidates, words_by_chunk)
    boundary_reviews.extend(partial_reviews)
    unresolved_reviews = audit_remaining_overlaps(reconciled_candidates)
    boundary_reviews.extend(unresolved_reviews)
    all_cues = [item.cue for item in reconciled_candidates]
    all_cues.sort(key=lambda cue: (cue.start_ms, cue.end_ms))
    final_srt = output_dir / f"{input_file.stem}_full.srt"
    write_srt(final_srt, all_cues)
    boundary_report = output_dir / "boundary_review.json"
    boundary_report.write_text(json.dumps(boundary_reviews, ensure_ascii=False, indent=2), encoding="utf-8")
    whole_video_complete = work_duration >= duration - 0.001
    full_duplicate_count = sum(1 for item in boundary_reviews if item.get("action") == "deduplicated_similar_overlap_cues")
    partial_trim_count = sum(1 for item in boundary_reviews if item.get("action") == "trimmed_partial_overlap_tail")
    unresolved_overlap_count = sum(1 for item in boundary_reviews if item.get("action") == "unresolved_temporal_overlap")
    manifest = {
        "input": str(input_file), "duration_seconds": duration,
        "processed_core_seconds": work_duration, "chunk_seconds": args.chunk_seconds,
        "overlap_seconds": args.overlap_seconds, "language": args.language,
        "model": str(model), "postprocessor": str(postprocessor),
        "chunks": chunk_records, "final_srt": str(final_srt),
        "total_cues": len(all_cues), "status": "completed",
        "whole_video_complete": whole_video_complete,
        "boundary_review": str(boundary_report),
        "boundary_duplicate_groups": full_duplicate_count,
        "boundary_partial_trim_count": partial_trim_count,
        "boundary_unresolved_overlap_count": unresolved_overlap_count,
        "boundary_review_items": len(boundary_reviews),
        "note": "status=completed 表示本次指定范围完成；whole_video_complete 才表示整个输入视频完成。",
        "cue_assignment": "先收集重叠片段全部候选字幕；先去除高度相似的重复整条字幕，再利用 JSON 逐词时间戳裁掉前一片段字幕中与后一片段重复的尾部；不同且无法确认重复的文本保留供复核。",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n本次指定范围处理完成。")
    print(f"总字幕条数：{len(all_cues)}")
    print(f"完整 SRT：{final_srt}")
    print(f"分段记录：{manifest_path}")
    print(f"边界处理记录：{boundary_report}（{len(boundary_reviews)} 项）")
    print(f"整部视频是否完成：{'是' if whole_video_complete else '否（本次为预览/部分处理）'}")
    print("提示：重叠上下文可降低切片边界漏词风险；相似候选会自动去重，不同文本候选会保留供复核。请检查边界报告。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
