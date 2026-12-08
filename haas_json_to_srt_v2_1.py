#!/usr/bin/env python3
"""Create readable Japanese SRT subtitles from CrispASR -ojf JSON.

Version 2.1 adds safe processing across adjacent CrispASR transcription
segments when their boundary is continuous. This helps avoid splitting a word
exactly at a long-form chunk boundary. Recognized text is never rewritten.

Lightweight option (no large dictionary download):
    python -m pip install tinysegmenter==0.4

Run with --tokenizer tinysegmenter. SudachiPy remains an optional, more
resource-intensive alternative.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SENTENCE_END = re.compile(r"[。！？!?…]+$")


@dataclass(frozen=True)
class Unit:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    text: str
    segment_index: int


def get_ms(item: dict[str, Any], key: str) -> int | None:
    offsets = item.get("offsets")
    if isinstance(offsets, dict) and offsets.get(key) is not None:
        try:
            return int(round(float(offsets[key])))
        except (TypeError, ValueError):
            pass

    # CrispASR t0/t1 are centiseconds when offsets are absent.
    t_key = "t0" if key == "from" else "t1"
    if item.get(t_key) is not None:
        try:
            return int(round(float(item[t_key]) * 10))
        except (TypeError, ValueError):
            return None
    return None


def clean_text(value: Any) -> str:
    # Do not normalize Japanese characters or alter recognized content.
    return str(value if value is not None else "").strip()


def collect_segments(data: dict[str, Any]) -> list[list[Unit]]:
    transcription = data.get("transcription")
    if not isinstance(transcription, list):
        raise ValueError("JSON 中没有有效的 transcription 数组。")

    segments: list[list[Unit]] = []
    for segment in transcription:
        if not isinstance(segment, dict):
            continue

        raw = segment.get("words")
        if not isinstance(raw, list) or not raw:
            raw = segment.get("tokens", [])
        if not isinstance(raw, list):
            continue

        units: list[Unit] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            text = clean_text(item.get("text", ""))
            start = get_ms(item, "from")
            end = get_ms(item, "to")
            if not text or start is None or end is None or end <= start:
                continue
            # Ignore empty tokenizer artefacts such as whitespace-only tokens.
            if not text.strip():
                continue
            units.append(Unit(start, end, text))

        units.sort(key=lambda x: (x.start, x.end))
        if units:
            segments.append(units)

    if not segments:
        raise ValueError("没有找到带有效时间戳的 words[] 或 tokens[]。请确认使用 -ojf 输出。")
    return segments


def split_asr_units_by_morpheme(
    units: list[Unit],
    tokenizer_obj: Any | None,
    tokenizer_kind: str | None,
    split_mode: Any | None,
    hard_gap_ms: int,
) -> list[Unit]:
    """Split ASR text into Sudachi morphemes and map them back to time.

    If a morpheme spans multiple ASR units (e.g. 勉 + 強 -> 勉強), those
    fragments are joined. If one ASR unit contains several morphemes (e.g.
    "大学もうまくやって..." in one timed item), its time span is divided
    proportionally by character position. Such intra-item timings are
    estimates because the ASR JSON did not provide internal boundaries.

    Large gaps are treated as block boundaries before tokenization, so text
    on opposite sides of a long silence is never merged into one word.
    """
    if not tokenizer_obj or not tokenizer_kind:
        return units

    # Split into acoustic blocks first. Do not tokenize across long pauses.
    blocks: list[list[Unit]] = []
    block: list[Unit] = []
    for unit in units:
        if block and unit.start - block[-1].end >= hard_gap_ms:
            blocks.append(block)
            block = []
        block.append(unit)
    if block:
        blocks.append(block)

    output: list[Unit] = []
    for block in blocks:
        text = "".join(u.text for u in block)
        try:
            if tokenizer_kind == "sudachi":
                morphemes = tokenizer_obj.tokenize(text, split_mode)
                surfaces = [m.surface() for m in morphemes]
            elif tokenizer_kind == "tinysegmenter":
                surfaces = tokenizer_obj.tokenize(text)
            else:
                surfaces = []
        except Exception:
            output.extend(block)
            continue

        # Verify that tokenizer surfaces reproduce the exact ASR string.
        cursor = 0
        spans: list[tuple[int, int, str]] = []
        aligned = True
        for surface in surfaces:
            if not surface or not text.startswith(surface, cursor):
                aligned = False
                break
            end = cursor + len(surface)
            spans.append((cursor, end, surface))
            cursor = end
        if not aligned or cursor != len(text) or not spans:
            output.extend(block)
            continue

        # Build character ranges for the original timed ASR units.
        char_ranges: list[tuple[int, int, Unit]] = []
        char_cursor = 0
        for unit in block:
            next_cursor = char_cursor + len(unit.text)
            char_ranges.append((char_cursor, next_cursor, unit))
            char_cursor = next_cursor

        def time_at(char_pos: int, as_start: bool) -> int:
            if char_pos <= 0:
                return block[0].start
            if char_pos >= len(text):
                return block[-1].end
            for idx, (char_start, char_end, unit) in enumerate(char_ranges):
                if char_start < char_pos < char_end:
                    fraction = (char_pos - char_start) / max(1, char_end - char_start)
                    return int(round(unit.start + fraction * (unit.end - unit.start)))
                if char_pos == char_start:
                    return unit.start
                if char_pos == char_end:
                    if as_start and idx + 1 < len(char_ranges):
                        return char_ranges[idx + 1][2].start
                    return unit.end
            return block[-1].end

        for char_start, char_end, surface in spans:
            start_ms = time_at(char_start, as_start=True)
            end_ms = time_at(char_end, as_start=False)
            if end_ms <= start_ms:
                # Fall back to the covering ASR item's span if interpolation
                # collapses a very short morpheme to zero milliseconds.
                covering = [u for a, b, u in char_ranges if a < char_end and b > char_start]
                if covering:
                    start_ms = min(u.start for u in covering)
                    end_ms = max(u.end for u in covering)
            if end_ms > start_ms:
                output.append(Unit(start_ms, end_ms, surface))

    return output or units

def group_contiguous_segments(
    segments: list[list[Unit]],
    boundary_join_ms: int,
) -> list[list[Unit]]:
    """Join adjacent ASR segments only when their audio boundary is continuous.

    CrispASR long-form chunks can occasionally split a spoken word at a chunk
    boundary. Join segments only when the next segment starts 0..N ms after the
    previous one ends, and the previous unit does not already end in sentence
    punctuation. Real pauses and overlapping segments remain separate.
    """
    groups: list[list[Unit]] = []
    for segment in segments:
        if not segment:
            continue
        if not groups:
            groups.append(list(segment))
            continue

        previous = groups[-1][-1]
        current = segment[0]
        gap = current.start - previous.end
        previous_has_sentence_end = bool(SENTENCE_END.search(previous.text.strip()))

        if 0 <= gap <= boundary_join_ms and not previous_has_sentence_end:
            groups[-1].extend(segment)
        else:
            groups.append(list(segment))
    return groups


def make_cues(
    units: list[Unit],
    segment_index: int,
    gap_ms: int,
    max_duration_ms: int,
    max_chars: int,
) -> list[Cue]:
    cues: list[Cue] = []
    group: list[Unit] = []

    def flush() -> None:
        nonlocal group
        if group:
            cues.append(Cue(group[0].start, group[-1].end, "".join(x.text for x in group), segment_index))
            group = []

    for unit in units:
        if group:
            group_text = "".join(x.text for x in group)
            gap = unit.start - group[-1].end
            duration_if_added = unit.end - group[0].start
            should_split = (
                gap >= gap_ms
                or len(group_text) + len(unit.text) > max_chars
                or duration_if_added > max_duration_ms
            )
            if should_split:
                flush()

        group.append(unit)
        if SENTENCE_END.search(unit.text.strip()):
            flush()

    flush()
    return cues


def visible_length(text: str) -> int:
    # Count visible non-space characters; punctuation still counts as display text.
    return sum(1 for ch in text if not ch.isspace())


def ends_sentence(text: str) -> bool:
    return bool(SENTENCE_END.search(text.rstrip()))


def merge_short_cues(
    cues: list[Cue],
    short_ms: int,
    short_chars: int,
    merge_gap_ms: int,
    max_duration_ms: int,
    max_chars: int,
) -> list[Cue]:
    """Conservatively merge tiny cues with the nearest adjacent cue.

    Never merge across source transcription segments or an explicit sentence
    ending. Never exceed the configured maximum duration or character count.
    """
    result = list(cues)
    i = 0
    while i < len(result):
        current = result[i]
        is_short = (current.end - current.start <= short_ms) or (visible_length(current.text) <= short_chars)
        if not is_short:
            i += 1
            continue

        candidates: list[tuple[int, int, Cue]] = []  # (gap, neighbor index, merged cue)

        # Merge with previous cue, preserving sentence boundaries.
        if i > 0:
            prev = result[i - 1]
            gap = max(0, current.start - prev.end)
            combined_text = prev.text + current.text
            combined_start = min(prev.start, current.start)
            combined_end = max(prev.end, current.end)
            if (
                prev.segment_index == current.segment_index
                and gap <= merge_gap_ms
                and not ends_sentence(prev.text)
                and visible_length(combined_text) <= max_chars
                and combined_end - combined_start <= max_duration_ms
            ):
                candidates.append((gap, i - 1, Cue(combined_start, combined_end, combined_text, current.segment_index)))

        # Merge with next cue, preserving sentence boundaries.
        if i + 1 < len(result):
            nxt = result[i + 1]
            gap = max(0, nxt.start - current.end)
            combined_text = current.text + nxt.text
            combined_start = min(current.start, nxt.start)
            combined_end = max(current.end, nxt.end)
            if (
                nxt.segment_index == current.segment_index
                and gap <= merge_gap_ms
                and not ends_sentence(current.text)
                and visible_length(combined_text) <= max_chars
                and combined_end - combined_start <= max_duration_ms
            ):
                candidates.append((gap, i + 1, Cue(combined_start, combined_end, combined_text, current.segment_index)))

        if not candidates:
            i += 1
            continue

        # Prefer the closest neighbor; on equal gaps, prefer the next cue.
        _, neighbor_index, merged = min(candidates, key=lambda x: (x[0], 0 if x[1] > i else 1))
        if neighbor_index < i:
            result[neighbor_index] = merged
            del result[i]
            i = max(0, neighbor_index - 1)
        else:
            result[i] = merged
            del result[neighbor_index]
            i = max(0, i - 1)

    return result


def clean_overlaps(cues: list[Cue]) -> list[Cue]:
    ordered = sorted(cues, key=lambda c: (c.start, c.end))
    cleaned: list[Cue] = []
    for index, cue in enumerate(ordered):
        end = cue.end
        if index + 1 < len(ordered) and end > ordered[index + 1].start:
            end = max(cue.start + 1, ordered[index + 1].start)
        if end > cue.start:
            cleaned.append(Cue(cue.start, end, cue.text, cue.segment_index))
    return cleaned


def srt_time(ms: int) -> str:
    ms = max(0, int(ms))
    hours, remainder = divmod(ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="从 CrispASR JSON 生成日语 SRT：形态素边界、短字幕合并和时间轴整理。"
    )
    parser.add_argument("input_json", help="CrispASR -ojf 生成的 JSON 文件")
    parser.add_argument("-o", "--output", help="输出 SRT 路径；默认添加 _readable.srt")
    parser.add_argument("--gap-ms", type=int, default=650, help="相邻单元停顿达到多少毫秒时切分，默认 650")
    parser.add_argument("--max-duration", type=float, default=5.0, help="单条字幕最长秒数，默认 5")
    parser.add_argument("--max-chars", type=int, default=28, help="单条字幕最多字符数，默认 28")
    parser.add_argument("--short-ms", type=int, default=700, help="短于或等于此时长的字幕尝试合并，默认 700")
    parser.add_argument("--short-chars", type=int, default=1, help="字符数不超过此值的字幕尝试合并，默认 1")
    parser.add_argument("--merge-gap-ms", type=int, default=1000, help="短字幕与相邻字幕允许合并的最大间隔，默认 1000")
    parser.add_argument("--hard-gap-ms", type=int, default=1200, help="日语分词时不跨越的长停顿，默认 1200")
    parser.add_argument("--boundary-join-ms", type=int, default=250, help="跨 ASR 片段合并的最大边界间隔；只合并无重叠、无句末标点的连续片段，默认 250")
    parser.add_argument("--tokenizer", choices=["auto", "sudachi", "tinysegmenter", "none"], default="auto", help="日语分词：auto 优先 Sudachi，其次 TinySegmenter；也可指定其中一种或 none")
    parser.add_argument("--split-mode", choices=["A", "B", "C"], default="B", help="Sudachi 分词粒度，默认 B（中等粒度）")
    args = parser.parse_args()

    if args.gap_ms < 0 or args.max_duration <= 0 or args.max_chars < 1:
        print("参数无效：gap-ms 不能小于 0；max-duration 和 max-chars 必须大于 0。", file=sys.stderr)
        return 2
    if min(args.short_ms, args.short_chars, args.merge_gap_ms, args.hard_gap_ms, args.boundary_join_ms) < 0:
        print("参数无效：短字幕和合并间隔参数不能小于 0。", file=sys.stderr)
        return 2

    source = Path(args.input_json)
    if not source.is_file():
        print(f"找不到 JSON 文件：{source}", file=sys.stderr)
        return 2

    tokenizer_obj = None
    tokenizer_kind = None
    split_mode = None
    tokenizer_status = "未启用"

    def try_sudachi() -> tuple[Any | None, Any | None, str | None]:
        try:
            from sudachipy import dictionary, tokenizer  # type: ignore
            obj = dictionary.Dictionary().create()
            mode = getattr(tokenizer.Tokenizer.SplitMode, args.split_mode)
            try:
                import importlib.metadata
                version = importlib.metadata.version("SudachiPy")
            except Exception:
                version = "unknown"
            return obj, mode, f"SudachiPy {version} / SplitMode.{args.split_mode}"
        except Exception as exc:
            return None, None, str(exc)

    def try_tinysegmenter() -> tuple[Any | None, str | None]:
        try:
            import tinysegmenter  # type: ignore
            obj = tinysegmenter.TinySegmenter()
            try:
                import importlib.metadata
                version = importlib.metadata.version("tinysegmenter")
            except Exception:
                version = "unknown"
            return obj, f"TinySegmenter {version}（轻量统计分词，无大型词典）"
        except Exception as exc:
            return None, str(exc)

    if args.tokenizer == "sudachi":
        tokenizer_obj, split_mode, status = try_sudachi()
        if tokenizer_obj is None:
            print(f"无法加载 SudachiPy：{status}", file=sys.stderr)
            print('需要安装 SudachiPy 和日语词典；网络较慢时建议改用 --tokenizer tinysegmenter。', file=sys.stderr)
            return 1
        tokenizer_kind = "sudachi"
        tokenizer_status = status or "SudachiPy"
    elif args.tokenizer == "tinysegmenter":
        tokenizer_obj, status = try_tinysegmenter()
        if tokenizer_obj is None:
            print(f"无法加载 TinySegmenter：{status}", file=sys.stderr)
            print("请执行：python -m pip install tinysegmenter==0.4", file=sys.stderr)
            return 1
        tokenizer_kind = "tinysegmenter"
        tokenizer_status = status or "TinySegmenter"
    elif args.tokenizer == "auto":
        tokenizer_obj, split_mode, status = try_sudachi()
        if tokenizer_obj is not None:
            tokenizer_kind = "sudachi"
            tokenizer_status = status or "SudachiPy"
        else:
            tokenizer_obj, tiny_status = try_tinysegmenter()
            if tokenizer_obj is not None:
                tokenizer_kind = "tinysegmenter"
                tokenizer_status = tiny_status or "TinySegmenter"
            else:
                tokenizer_status = "未安装 SudachiPy/TinySegmenter，使用原始 ASR 单元（未做形态素重组）"

    try:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
        segments = collect_segments(data)
        raw_count = sum(len(s) for s in segments)
        continuous_groups = group_contiguous_segments(segments, args.boundary_join_ms)
        all_cues: list[Cue] = []
        morph_count = 0
        for group_index, group in enumerate(continuous_groups):
            morpheme_units = split_asr_units_by_morpheme(group, tokenizer_obj, tokenizer_kind, split_mode, args.hard_gap_ms)
            morph_count += len(morpheme_units)
            all_cues.extend(
                make_cues(
                    morpheme_units,
                    group_index,
                    gap_ms=args.gap_ms,
                    max_duration_ms=int(args.max_duration * 1000),
                    max_chars=args.max_chars,
                )
            )
        before_merge = len(all_cues)
        all_cues = merge_short_cues(
            all_cues,
            short_ms=args.short_ms,
            short_chars=args.short_chars,
            merge_gap_ms=args.merge_gap_ms,
            max_duration_ms=int(args.max_duration * 1000),
            max_chars=args.max_chars,
        )
        all_cues = clean_overlaps(all_cues)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"处理失败：{exc}", file=sys.stderr)
        return 1

    output = Path(args.output) if args.output else source.with_name(source.stem + "_readable.srt")
    lines: list[str] = []
    for index, cue in enumerate(all_cues, start=1):
        lines.extend([str(index), f"{srt_time(cue.start)} --> {srt_time(cue.end)}", cue.text, ""])

    try:
        output.write_text("\n".join(lines), encoding="utf-8-sig")
    except OSError as exc:
        print(f"无法写入 SRT：{exc}", file=sys.stderr)
        return 1

    print(f"完成：{raw_count} 个原始 ASR 时间单元 -> {morph_count} 个日语形态素/时间单元")
    print(f"字幕：{before_merge} 条 -> 短字幕合并后 {len(all_cues)} 条")
    print(f"分词器：{tokenizer_status}")
    print(f"规则：词间停顿 >= {args.gap_ms} ms 切分；每条 <= {args.max_chars} 字；最长 {args.max_duration:.1f} 秒")
    print(f"ASR 片段边界：仅当间隔为 0–{args.boundary_join_ms} ms、无重叠且前一单元无句末标点时允许连接")
    print(f"短字幕：时长 <= {args.short_ms} ms 或字符数 <= {args.short_chars}，与相邻字幕间隔 <= {args.merge_gap_ms} ms 时尝试合并")
    print(f"输出：{output}")
    if not tokenizer_obj and args.tokenizer == "auto":
        print('提示：当前没有启用日语分词。可安装 tinysegmenter（约 16.9 KB 源码包）或 SudachiPy + 词典。')
    elif tokenizer_kind == "tinysegmenter":
        print("提示：TinySegmenter 是轻量统计分词器，不依赖大型词典；专有名词和复杂语法的切分准确度通常不如 Sudachi。")
    print("注意：脚本不纠正 ASR 错字，也不会补写漏识别内容；单个 ASR 时间单元内部的分词时间是按字符位置估算的。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
