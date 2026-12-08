#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""English ASR V2.3.2 multi-source repair, focus-padding and regression-guard helpers.

This module does not train ASR weights. It builds auditable pseudo-label memory
from consensus-supported repairs, while keeping uncertain disagreements separate.
"""
from __future__ import annotations

import csv
import json
import re
import wave
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

TIME_RE = re.compile(r"(\d{1,}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,}:\d{2}:\d{2}[,.]\d{1,3})")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.I)


def _time(value: str) -> float:
    value = value.replace('.', ',')
    hms, ms = value.split(',', 1)
    h, m, s = (int(x) for x in hms.split(':'))
    return h * 3600 + m * 60 + s + int(ms.ljust(3, '0')[:3]) / 1000.0


def _fmt(value: float) -> str:
    total = max(0, int(round(value * 1000)))
    h, rem = divmod(total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _norm(text: str) -> str:
    return ' '.join(TOKEN_RE.findall(str(text or '').lower().replace('’', "'")))


def parse_srt(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    raw = path.read_text(encoding='utf-8-sig', errors='replace').replace('\r\n', '\n').strip()
    rows: list[dict[str, Any]] = []
    for block in re.split(r'\n\s*\n', raw):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        ti = next((i for i, line in enumerate(lines) if '-->' in line), None)
        if ti is None:
            continue
        match = TIME_RE.search(lines[ti])
        if not match:
            continue
        start, end = _time(match.group(1)), _time(match.group(2))
        text = ' '.join(lines[ti + 1:]).strip()
        if text and end > start >= 0:
            rows.append({'start': start, 'end': end, 'text': text})
    return rows


def write_srt(rows: list[dict[str, Any]], path: Path) -> None:
    clean = [r for r in rows if str(r.get('text', '')).strip() and float(r.get('end', 0)) > float(r.get('start', 0)) >= 0]
    clean.sort(key=lambda r: (float(r['start']), float(r['end'])))
    text = '\n\n'.join(
        f"{i}\n{_fmt(float(row['start']))} --> {_fmt(float(row['end']))}\n{str(row['text']).strip()}"
        for i, row in enumerate(clean, 1)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + ('\n' if text else ''), encoding='utf-8-sig')


def _overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
    return max(0.0, min(float(a['end']), float(b['end'])) - max(float(a['start']), float(b['start'])))


def _shorter_overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
    shorter = max(0.001, min(float(a['end']) - float(a['start']), float(b['end']) - float(b['start'])))
    return _overlap(a, b) / shorter


def _sim(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb, autojunk=False).ratio()


def _family(label: str) -> str:
    name = label.lower()
    if 'whisper' in name:
        return 'whisper'
    if 'rumble' in name:
        return 'rumble'
    if 'parakeet' in name or 'phone' in name or 'channel' in name:
        return 'parakeet'
    return name.split('_', 1)[0]


def _is_subsequence(short_tokens: list[str], long_tokens: list[str]) -> bool:
    if not short_tokens or len(short_tokens) >= len(long_tokens):
        return False
    pos = 0
    for token in long_tokens:
        if pos < len(short_tokens) and token == short_tokens[pos]:
            pos += 1
    return pos == len(short_tokens)


def rumble_csv_to_srt(csv_path: Path, output_srt: Path) -> dict[str, int]:
    """Convert timestamped Rumble candidate windows (full, adaptive, or legacy) to media time."""
    if not csv_path.is_file():
        write_srt([], output_srt)
        return {'rows_read': 0, 'segments_written': 0, 'rows_without_segments': 0}
    rows_read = segments_written = rows_without_segments = 0
    segments: list[dict[str, Any]] = []
    with csv_path.open('r', encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            if (row.get('status') or '').lower() != 'completed':
                continue
            row_kind = (row.get('kind') or '').strip()
            accepted_kinds = {"full_coverage", "adaptive_high", "adaptive_sample", "flagged", "overlap", "random_sample"}
            if row_kind not in accepted_kinds:
                continue
            rows_read += 1
            try:
                raw_clip_start = str(row.get('clip_start') or '0').strip()
                clip_start = float(raw_clip_start) if re.fullmatch(r'-?\d+(?:\.\d+)?', raw_clip_start) else _time(raw_clip_start)
            except (TypeError, ValueError):
                continue
            try:
                payload = json.loads(row.get('segments_json') or '[]')
            except json.JSONDecodeError:
                payload = []
            valid = 0
            for seg in payload if isinstance(payload, list) else []:
                if not isinstance(seg, dict):
                    continue
                try:
                    start = clip_start + float(seg.get('start'))
                    end = clip_start + float(seg.get('end'))
                except (TypeError, ValueError):
                    continue
                text = str(seg.get('text') or '').strip()
                # Avoid treating an entire 60-second coarse chunk as one timed cue.
                if text and end > start >= clip_start and end - start <= 18.0:
                    segments.append({'start': start, 'end': end, 'text': text, 'source': 'rumble'})
                    valid += 1
            if not valid:
                rows_without_segments += 1
    segments.sort(key=lambda x: (x['start'], x['end']))
    deduped: list[dict[str, Any]] = []
    for item in segments:
        dup_index = None
        for i in range(max(0, len(deduped) - 8), len(deduped)):
            prior = deduped[i]
            if _shorter_overlap(item, prior) >= 0.50 and _sim(item['text'], prior['text']) >= 0.82:
                dup_index = i
                break
        if dup_index is None:
            deduped.append(item)
        else:
            prior = deduped[dup_index]
            # Prefer the richer transcript when overlapping 60s chunks repeat the same segment.
            if len(_norm(item['text']).split()) > len(_norm(prior['text']).split()):
                deduped[dup_index] = item
    write_srt(deduped, output_srt)
    return {'rows_read': rows_read, 'segments_written': len(deduped), 'rows_without_segments': rows_without_segments}


def extract_primary_overlap_subset(
    primary_srt: Path, candidate_srt: Path, output_srt: Path, *, padding_seconds: float = 0.65
) -> dict[str, int]:
    """Keep only primary cues near timestamped Rumble candidates.

    This lets the existing distinct-family consensus compare Parakeet's actual
    cue with Rumble's timestamped alternative without feeding the entire primary
    transcript into the cross-match loop. It never edits the primary text.
    """
    primary = parse_srt(primary_srt)
    candidates = parse_srt(candidate_srt)
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    for candidate in candidates:
        a = float(candidate["start"]) - max(0.0, padding_seconds)
        b = float(candidate["end"]) + max(0.0, padding_seconds)
        for idx, cue in enumerate(primary):
            if idx in seen:
                continue
            if float(cue["start"]) < b and float(cue["end"]) > a:
                selected.append(cue)
                seen.add(idx)
    write_srt(selected, output_srt)
    return {"primary_cues_total": len(primary), "rumble_candidates": len(candidates),
            "primary_cues_selected": len(selected)}


def multi_model_auto_repair(
    primary_srt: Path,
    candidate_sources: list[tuple[str, Path]],
    output_srt: Path,
    report_csv: Path,
    summary_txt: Path,
    *,
    min_gap_seconds: float = 0.18,
    min_similarity: float = 0.84,
) -> dict[str, Any]:
    """Repair only when at least two distinct ASR families agree in text and time.

    Handles wholly missing cues and sentence-internal omissions where a
    consensus candidate contains the primary cue's words plus omitted words.
    Strongly conflicting candidate phrases are review-only to avoid deleting correct text.
    Same-family variants (e.g. Parakeet left/right/channel/enhanced) do not count
    as independent votes.
    """
    primary = parse_srt(primary_srt)
    source_rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    for label, path in candidate_sources:
        cues = parse_srt(path)
        family = _family(label)
        source_counts[label] = len(cues)
        for idx, cue in enumerate(cues):
            source_rows.append({**cue, 'label': label, 'family': family, 'source_index': idx})

    report: list[dict[str, str]] = []
    events: list[dict[str, Any]] = []
    for idx, seed in enumerate(source_rows):
        matches: list[dict[str, Any]] = [seed]
        used_families = {seed['family']}
        for family in sorted({r['family'] for r in source_rows} - used_families):
            possible = []
            for other in source_rows:
                if other['family'] != family:
                    continue
                overlap = _shorter_overlap(seed, other)
                start_delta = abs(float(seed['start']) - float(other['start']))
                end_delta = abs(float(seed['end']) - float(other['end']))
                sim = _sim(seed['text'], other['text'])
                temporal = overlap >= 0.45 or (start_delta <= 0.85 and end_delta <= 1.15)
                token_n = max(len(_norm(seed['text']).split()), len(_norm(other['text']).split()))
                threshold = 1.0 if token_n <= 2 else min_similarity
                if temporal and sim >= threshold:
                    score = 0.60 * sim + 0.40 * overlap - 0.02 * (start_delta + end_delta)
                    possible.append((score, other))
            if possible:
                possible.sort(key=lambda x: x[0], reverse=True)
                matches.append(possible[0][1])
                used_families.add(family)
        if len(used_families) < 2:
            # Keep single-model candidates visible for the final user-only omission check.
            already = any(_shorter_overlap(seed, x) > 0.55 and _sim(seed['text'], x['text']) > 0.85 for x in events)
            if not already:
                events.append(seed)
            continue

        # Choose a transcript medoid rather than always preferring one ASR provider.
        medoid_scores = []
        for candidate in matches:
            score = sum(_sim(candidate['text'], other['text']) for other in matches)
            # Slight tie-break in favour of a fuller phrase, useful for omitted function words.
            score += min(0.04, 0.002 * len(_norm(candidate['text']).split()))
            medoid_scores.append((score, candidate))
        medoid_scores.sort(key=lambda x: x[0], reverse=True)
        chosen = medoid_scores[0][1]
        pair_sims = [_sim(a['text'], b['text']) for i, a in enumerate(matches) for b in matches[i + 1:]]
        min_pair_sim = min(pair_sims) if pair_sims else 0.0
        start = sum(float(x['start']) for x in matches) / len(matches)
        end = sum(float(x['end']) for x in matches) / len(matches)
        event = {
            'start': start, 'end': end, 'text': chosen['text'],
            'families': sorted(used_families),
            'sources': sorted({x['label'] for x in matches}),
            'votes': len(used_families), 'agreement': min_pair_sim,
        }
        # Collapse the same event seeded from multiple model transcripts.
        duplicate = False
        for old in events:
            if old.get('votes', 0) >= 2 and _shorter_overlap(event, old) >= 0.55 and _sim(event['text'], old['text']) >= 0.86:
                duplicate = True
                if len(_norm(event['text']).split()) > len(_norm(old['text']).split()):
                    old['text'] = event['text']
                    old['sources'] = sorted(set(old.get('sources', [])) | set(event['sources']))
                    old['families'] = sorted(set(old.get('families', [])) | set(event['families']))
                    old['votes'] = len(old['families'])
                break
        if not duplicate:
            events.append(event)

    accepted_insertions: list[dict[str, Any]] = []
    accepted_replacements = 0
    auto_actions: list[dict[str, Any]] = []
    # Prioritise events with consensus evidence, but keep single-model candidates as review rows.
    events.sort(key=lambda x: (float(x['start']), float(x['end'])))
    for event in events:
        if event.get('votes', 0) < 2:
            report.append({
                'action': 'SINGLE_MODEL_ONLY_REVIEW', 'start': f"{event['start']:.3f}", 'end': f"{event['end']:.3f}",
                'models': ','.join(event.get('sources', [event.get('label', 'unknown')])),
                'model_families': event.get('family', ''), 'agreement': '', 'primary_cue': '',
                'primary_text': '', 'candidate_text': event['text'], 'result_text': '',
                'reason': '只有一个 ASR 模型族识别到该片段；记录为待检查线索，不自动插入。',
            })
            continue

        candidate = {'start': event['start'], 'end': event['end'], 'text': event['text']}
        overlaps = []
        for pidx, base in enumerate(primary):
            ov = _shorter_overlap(candidate, base)
            if ov > 0.12:
                overlaps.append((ov, pidx, base))
        overlaps.sort(key=lambda x: x[0], reverse=True)
        action = 'REVIEW_CONSENSUS_NOT_SAFELY_ALIGNED'
        reason = '多个模型一致，但与主字幕的时间/文本关系不满足安全自动修改条件。'
        primary_id = ''
        primary_text = ''
        result_text = ''
        if not overlaps:
            gaps = [max(0.0, max(float(base['start']) - float(candidate['end']), float(candidate['start']) - float(base['end']))) for base in primary]
            nearest_gap = min(gaps, default=float('inf'))
            if candidate['end'] - candidate['start'] > 18.0 or candidate['end'] <= candidate['start']:
                action = 'REVIEW_IMPLAUSIBLE_CUE_DURATION'
                reason = '候选字幕的时长不合理，保留复核。'
            elif nearest_gap < min_gap_seconds:
                action = 'REVIEW_INSERTION_TOO_CLOSE'
                reason = f'候选与相邻主字幕距离不足 {min_gap_seconds:.2f}s，可能是切分差异。'
            else:
                action = 'AUTO_INSERT_MULTI_MODEL_CONSENSUS'
                reason = '至少两个独立 ASR 模型族在文字和时间上吻合，主字幕没有覆盖该语音区间；自动补入。'
                result_text = candidate['text']
                accepted_insertions.append(candidate)
                auto_actions.append({**candidate, 'action': action, 'sources': event['sources'], 'families': event['families'], 'agreement': event['agreement']})
        elif len(overlaps) == 1:
            _, pidx, base = overlaps[0]
            primary_id = str(pidx + 1)
            primary_text = base['text']
            base_tokens = _norm(base['text']).split()
            candidate_tokens = _norm(candidate['text']).split()
            base_sim = _sim(base['text'], candidate['text'])
            same_speech = _shorter_overlap(candidate, base) >= 0.55
            partial_omission = _is_subsequence(base_tokens, candidate_tokens) and len(candidate_tokens) >= len(base_tokens) + 1
            severe_mismatch = base_sim < 0.38 and _shorter_overlap(candidate, base) >= 0.80
            if same_speech and partial_omission and event['agreement'] >= 0.88:
                action = 'AUTO_REPAIR_PARTIAL_OMISSION'
                reason = '多个独立模型一致，候选包含主字幕词序并补全缺失词；只修复对应字幕文本。'
                result_text = candidate['text']
                base['text'] = result_text
                accepted_replacements += 1
                auto_actions.append({**candidate, 'action': action, 'sources': event['sources'], 'families': event['families'], 'agreement': event['agreement'], 'wrong_text': primary_text})
            elif same_speech and severe_mismatch and event['agreement'] >= 0.92:
                action = 'REVIEW_STRONG_TEXT_CONFLICT'
                reason = '多模型候选与主字幕严重冲突；为避免删除原本正确的词，本版只报告，不自动替换。'
            elif base_sim >= 0.88:
                action = 'KEEP_PRIMARY_AGREES'
                reason = '主字幕与多个模型的识别基本一致，无需修改。'
            else:
                action = 'REVIEW_PARTIAL_OR_TEXT_DISAGREEMENT'
                reason = '可能存在句内漏词或文字分歧，但证据不足以安全自动替换。'
        else:
            action = 'REVIEW_OVERLAPS_MULTIPLE_PRIMARY_CUES'
            primary_id = ','.join(str(x[1] + 1) for x in overlaps[:5])
            primary_text = ' | '.join(x[2]['text'] for x in overlaps[:5])
            reason = '候选同时覆盖多条主字幕，可能是切分方式不同，避免自动合并。'

        report.append({
            'action': action, 'start': f"{candidate['start']:.3f}", 'end': f"{candidate['end']:.3f}",
            'models': ','.join(event['sources']), 'model_families': ','.join(event['families']),
            'agreement': f"{event['agreement']:.3f}", 'primary_cue': primary_id,
            'primary_text': primary_text, 'candidate_text': candidate['text'], 'result_text': result_text,
            'reason': reason,
        })

    # Preserve the original timeline and add only accepted insertions.
    final = [{'start': x['start'], 'end': x['end'], 'text': x['text']} for x in primary]
    final.extend(accepted_insertions)
    write_srt(final, output_srt)

    fields = ['action', 'start', 'end', 'models', 'model_families', 'agreement', 'primary_cue',
              'primary_text', 'candidate_text', 'result_text', 'reason']
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    with report_csv.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report)
    counts: dict[str, int] = {}
    for row in report:
        counts[row['action']] = counts.get(row['action'], 0) + 1
    review_rows = sum(1 for row in report if row['action'].startswith('REVIEW_') or row['action'].endswith('_REVIEW'))
    summary = {
        'primary_cues': len(primary), 'candidate_counts': source_counts,
        'auto_inserted': len(accepted_insertions), 'auto_replaced': accepted_replacements,
        'review_rows': review_rows, 'actions': counts, 'output_srt': str(output_srt),
        'report_csv': str(report_csv), 'auto_actions': auto_actions,
    }
    summary_txt.parent.mkdir(parents=True, exist_ok=True)
    summary_txt.write_text(
        'English ASR V2.3 多模型自动补漏摘要\n' + '=' * 64 + '\n' +
        f"原始字幕：{len(primary)} 条\n" +
        ''.join(f"候选 {k}：{v} 条\n" for k, v in source_counts.items()) +
        f"多模型自动补入：{len(accepted_insertions)} 条\n" +
        f"句内漏词（候选严格包含原词序）自动修复：{accepted_replacements} 条\n" +
        f"需要你最后检查的可疑项目：{review_rows} 条\n" +
        '安全规则：必须至少两个独立 ASR 模型族在时间和文本上支持；同一 Parakeet 的左右声道/滤波版本不算独立模型。\n' +
        '主字幕与候选严重冲突时只报告，不自动替换；句内补词必须保留原词序。\n' +
        '该自动结果属于多模型一致性伪标签，不是人工确认的真值，也不会训练/修改模型权重。\n' +
        f"字幕：{output_srt}\n报告：{report_csv}\n",
        encoding='utf-8-sig',
    )
    return summary


def load_focus_ranges(csv_path: Path, media_name: str, media_duration: float) -> list[dict[str, Any]]:
    """Read optional known difficult windows matched by media basename or '*'."""
    if not csv_path.is_file():
        return []
    result: list[dict[str, Any]] = []
    with csv_path.open('r', encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            expected = (row.get('media_name') or '').strip()
            if expected != '*' and expected.lower() != media_name.lower():
                continue
            try:
                start = float(row.get('start_seconds') or 0)
                end = float(row.get('end_seconds') or 0)
            except ValueError:
                continue
            try:
                padding = float(row.get('padding_seconds') or 1.5)
            except (TypeError, ValueError):
                padding = 1.5
            padding = min(10.0, max(0.0, padding))
            if end > start >= 0 and start < media_duration:
                clipped = {'start': max(0.0, start), 'end': min(media_duration, end),
                           'tag': row.get('tag') or 'focus', 'padding_seconds': padding,
                           'source_ranges': [{'start': max(0.0, start), 'end': min(media_duration, end),
                                              'tag': row.get('tag') or 'focus', 'padding_seconds': padding}]}
                result.append(clipped)

    # Merge windows whose CONTEXT-EXPANDED intervals overlap. This prevents
    # duplicate clips when neighboring hard cases each request wider context.
    # Preserve every original test point and its own padding in source_ranges.
    result.sort(key=lambda x: (float(x['start']), float(x['end'])))
    merged: list[dict[str, Any]] = []
    for item in result:
        if merged and (float(item['start']) - float(item.get('padding_seconds', padding)) <=
                          float(merged[-1]['end']) + float(merged[-1].get('padding_seconds', padding)) + 0.20):
            previous = merged[-1]
            previous['end'] = max(float(previous['end']), float(item['end']))
            previous['padding_seconds'] = max(float(previous['padding_seconds']), float(item['padding_seconds']))
            previous['source_ranges'].extend(item['source_ranges'])
            tags = [x for x in str(previous['tag']).split('|') if x]
            if item['tag'] not in tags:
                tags.append(str(item['tag']))
            previous['tag'] = '|'.join(tags)
        else:
            merged.append(item)
    return merged


def make_focus_batch(media: Path, stream_index: int, ranges: list[dict[str, Any]], ffmpeg: str,
                     work_dir: Path, *, padding: float = 1.5, gap_seconds: float = 1.25,
                     phone_processing: bool = True, channel_index: int | None = None,
                     normalization_only: bool = False, playback_rate: float = 1.0) -> tuple[Path | None, list[dict[str, Any]], str]:
    """Extract difficult windows as separate raw, enhanced, normalized or slowed batches.

    playback_rate=0.90 performs pitch-preserving slow-down via FFmpeg atempo.
    The returned mapping stores source_time_scale so SRT times map back to the
    original media timeline. Filtering and normalization are independent paths;
    neither replaces the raw-source candidate.
    """
    import subprocess
    import wave
    if not (0.50 <= float(playback_rate) <= 2.0):
        return None, [], 'playback_rate must be between 0.50 and 2.00'
    work_dir.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    mapping: list[dict[str, Any]] = []
    batch_offset = 0.0
    sample_rate = 16000
    for index, item in enumerate(ranges, 1):
        item_padding = float(item.get('padding_seconds', padding))
        item_padding = min(10.0, max(0.0, item_padding))
        source_start = max(0.0, float(item['start']) - item_padding)
        source_end = float(item['end']) + item_padding
        duration = max(0.25, source_end - source_start)
        channel_tag = f"_ch{channel_index + 1}" if channel_index is not None else ""
        if phone_processing:
            filter_tag = '_phone'
        elif normalization_only:
            filter_tag = '_normalized'
        else:
            filter_tag = '_raw'
        tempo_tag = f'_slow{int(round(playback_rate * 100)):02d}' if abs(playback_rate - 1.0) > 1e-6 else ''
        clip = work_dir / f"focus_{index:03d}{channel_tag}{filter_tag}{tempo_tag}.wav"
        # -ss/-t are input options: trim the original-duration source segment first.
        # atempo then lengthens the output without pitch-shifting and without truncating its tail.
        cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-ss', f'{source_start:.3f}',
               '-t', f'{duration:.3f}', '-i', str(media), '-map', f'0:a:{stream_index}']
        filters = []
        if channel_index is not None:
            filters.append(f'pan=mono|c0=c{channel_index}')
        if phone_processing:
            filters.append('highpass=f=180,lowpass=f=4200,dynaudnorm=f=100:g=10:p=0.9')
        elif normalization_only:
            filters.append('dynaudnorm=f=100:g=10:p=0.9')
        if abs(playback_rate - 1.0) > 1e-6:
            filters.append(f'atempo={playback_rate:.3f}')
        if filters:
            cmd += ['-af', ','.join(filters)]
        cmd += ['-ac', '1', '-ar', str(sample_rate), '-c:a', 'pcm_s16le', str(clip)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if phone_processing and (proc.returncode != 0 or not clip.is_file() or clip.stat().st_size < 1000):
            # Fallback without dynamic normalization for FFmpeg builds lacking dynaudnorm.
            fallback_filters = []
            if channel_index is not None:
                fallback_filters.append(f'pan=mono|c0=c{channel_index}')
            fallback_filters.append('highpass=f=180,lowpass=f=4200')
            if abs(playback_rate - 1.0) > 1e-6:
                fallback_filters.append(f'atempo={playback_rate:.3f}')
            cmd[cmd.index('-af') + 1] = ','.join(fallback_filters)
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or not clip.is_file() or clip.stat().st_size < 1000:
            return None, [], f"focus clip {index} extraction failed: {proc.stderr.decode('utf-8', 'replace')[-600:]}"
        with wave.open(str(clip), 'rb') as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
        if rate != sample_rate or channels != 1 or width != 2:
            return None, [], f'focus clip {index} has unexpected WAV format: rate={rate}, channels={channels}, width={width}'
        clip_duration = frames / rate
        mapping.append({'batch_start': batch_offset, 'clip_duration': clip_duration,
                        'source_start': source_start, 'focus_start': float(item['start']),
                        'focus_end': float(item['end']), 'padding_seconds': item_padding,
                        'channel_index': channel_index, 'tag': str(item.get('tag', 'focus')),
                        'source_time_scale': float(playback_rate),
                        'source_ranges': item.get('source_ranges', [])})
        batch_offset += clip_duration + gap_seconds
        clips.append(clip)
    if not clips:
        return None, [], 'no focus ranges'
    batch_path = work_dir / 'v26_focus_batch.wav'
    silence_frames = int(gap_seconds * sample_rate)
    silence = b'\x00\x00' * silence_frames
    with wave.open(str(batch_path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        for i, clip in enumerate(clips):
            with wave.open(str(clip), 'rb') as inp:
                out.writeframes(inp.readframes(inp.getnframes()))
            if i < len(clips) - 1:
                out.writeframes(silence)
    return batch_path, mapping, ''


def map_focus_srt(local_srt: Path, mapping: list[dict[str, Any]], output_srt: Path) -> int:
    local = parse_srt(local_srt)
    mapped: list[dict[str, Any]] = []
    for cue in local:
        hits = []
        for item in mapping:
            batch_start = float(item['batch_start'])
            batch_end = batch_start + float(item['clip_duration'])
            start = max(float(cue['start']), batch_start)
            end = min(float(cue['end']), batch_end)
            if end - start >= 0.10:
                hits.append((end - start, item, start, end))
        # A cue crossing the synthetic silence between two source windows cannot be
        # mapped reliably; leave it for the final review instead of assigning wrong time.
        if len(hits) != 1:
            continue
        _, item, start, end = hits[0]
        batch_start = float(item['batch_start'])
        scale = float(item.get('source_time_scale', 1.0))
        orig_start = float(item['source_start']) + (start - batch_start) * scale
        orig_end = float(item['source_start']) + (end - batch_start) * scale
        mapped.append({'start': orig_start, 'end': orig_end, 'text': cue['text']})
    write_srt(mapped, output_srt)
    return len(mapped)



def find_prior_run_transcripts(output_parent: Path, current_run_dir: Path, media_path: Path,
                               media_duration: float, *, limit: int = 8) -> list[Path]:
    """Find final SRTs from prior runs of the exact same media path.

    These are historical candidates, not ground truth. They are used only to
    prevent a newer run from silently dropping captions that an older run had.
    """
    import os
    wanted = os.path.normcase(str(media_path.expanduser().resolve()))
    found: list[tuple[float, Path]] = []
    if not output_parent.is_dir():
        return []
    for run_dir in output_parent.glob('run_*'):
        if not run_dir.is_dir() or run_dir.resolve() == current_run_dir.resolve():
            continue
        manifest_path = run_dir / 'english_workflow_manifest.json'
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
            prior_media = os.path.normcase(str(Path(manifest.get('media', '')).expanduser().resolve()))
            prior_duration = float((manifest.get('media_info') or {}).get('duration_seconds', -1))
        except Exception:
            continue
        if prior_media != wanted or prior_duration < 0 or abs(prior_duration - media_duration) > 2.0:
            continue
        candidates: list[Path] = []
        for pattern in (
            'qa_runs_regression_guard/run_*/final.srt',
            'qa_runs_v23_final/run_*/final.srt',
            'qa_runs/run_*/final.srt',
        ):
            candidates.extend(run_dir.glob(pattern))
        if not candidates:
            candidates.extend(run_dir.glob('*_v23_rumble_consensus.srt'))
        if not candidates:
            candidates.extend(run_dir.glob('*_parakeet_en_gapfilled.srt'))
        if not candidates:
            candidates.extend(run_dir.glob('*_parakeet_en_vad.srt'))
        candidates = [p for p in candidates if p.is_file() and p.stat().st_size > 0]
        if not candidates:
            continue
        best = max(candidates, key=lambda p: p.stat().st_mtime)
        found.append((run_dir.stat().st_mtime, best))
    found.sort(key=lambda x: x[0], reverse=True)
    return [path for _, path in found[:max(1, limit)]]


def regression_guard_merge(current_srt: Path, prior_srt_paths: list[Path], output_srt: Path,
                           report_csv: Path, summary_txt: Path) -> dict[str, Any]:
    """Preserve non-conflicting captions found in prior runs but absent now.

    This is a regression safety net, not truth validation. Prior-only cues are
    tagged in the report and should remain visible as historical candidates.
    Conflicting old/new phrases are not silently merged; they are reported.
    """
    current = parse_srt(current_srt)
    merged = [dict(x) for x in current]
    report: list[dict[str, str]] = []
    restored = 0
    conflicts = 0
    matched = 0
    for prior_path in prior_srt_paths:
        prior_rows = parse_srt(prior_path)
        for old in prior_rows:
            exact_or_equivalent = False
            overlapped: list[tuple[float, dict[str, Any]]] = []
            for now in merged:
                overlap = _shorter_overlap(old, now)
                sim = _sim(old['text'], now['text'])
                if overlap >= 0.45 and sim >= 0.68:
                    exact_or_equivalent = True
                    break
                if overlap >= 0.30:
                    overlapped.append((overlap, now))
            if exact_or_equivalent:
                matched += 1
                continue
            if overlapped:
                overlapped.sort(key=lambda x: x[0], reverse=True)
                now = overlapped[0][1]
                # If current text is an exact token subsequence of a richer prior
                # cue, preserve the fuller historical phrase as the candidate.
                now_tokens = _norm(now['text']).split()
                old_tokens = _norm(old['text']).split()
                if _is_subsequence(now_tokens, old_tokens) and len(old_tokens) >= len(now_tokens) + 1:
                    previous_current_text = now['text']
                    now['text'] = old['text']
                    now['start'] = min(float(now['start']), float(old['start']))
                    now['end'] = max(float(now['end']), float(old['end']))
                    restored += 1
                    report.append({
                        'action': 'RESTORED_RICHER_PRIOR_CUE', 'start': f"{old['start']:.3f}",
                        'end': f"{old['end']:.3f}", 'prior_source': str(prior_path),
                        'prior_text': old['text'], 'current_text': previous_current_text,
                        'reason': '当前字幕是旧版本较完整字幕的词序子集；保留旧版本的较完整候选。',
                    })
                else:
                    conflicts += 1
                    report.append({
                        'action': 'PRIOR_CURRENT_TEXT_CONFLICT', 'start': f"{old['start']:.3f}",
                        'end': f"{old['end']:.3f}", 'prior_source': str(prior_path),
                        'prior_text': old['text'], 'current_text': now['text'],
                        'reason': '旧版本与本轮字幕在相近时间出现不同文本；不自动覆盖，保留冲突记录。',
                    })
                continue

            # If a current cue is very close but poorly aligned, do not create a
            # second overlapping subtitle; record the near-conflict for inspection.
            nearest = min((max(0.0, max(float(now['start']) - float(old['end']),
                                         float(old['start']) - float(now['end']))) for now in merged),
                          default=float('inf'))
            if nearest < 0.45:
                conflicts += 1
                report.append({
                    'action': 'PRIOR_NEAR_CURRENT_CUE_REVIEW', 'start': f"{old['start']:.3f}",
                    'end': f"{old['end']:.3f}", 'prior_source': str(prior_path),
                    'prior_text': old['text'], 'current_text': '',
                    'reason': '旧字幕与当前字幕时间很近但没有可靠对齐；不重复插入，列为回归检查。',
                })
                continue

            # No meaningful current cue covers the old timestamp: keep the prior
            # caption as a historical safety-net candidate so it is not lost.
            duration = float(old['end']) - float(old['start'])
            if duration < 0.20 or duration > 20.0:
                report.append({
                    'action': 'PRIOR_CUE_IMPLAUSIBLE_NOT_RESTORED', 'start': f"{old['start']:.3f}",
                    'end': f"{old['end']:.3f}", 'prior_source': str(prior_path),
                    'prior_text': old['text'], 'current_text': '',
                    'reason': '旧字幕时长异常，不自动恢复。',
                })
                continue
            duplicate = False
            for item in merged:
                if _shorter_overlap(old, item) >= 0.40 and _sim(old['text'], item['text']) >= 0.55:
                    duplicate = True
                    break
            if duplicate:
                matched += 1
                continue
            merged.append(dict(old))
            restored += 1
            report.append({
                'action': 'PRESERVED_FROM_PRIOR_RUN', 'start': f"{old['start']:.3f}",
                'end': f"{old['end']:.3f}", 'prior_source': str(prior_path),
                'prior_text': old['text'], 'current_text': '',
                'reason': '本轮没有对应字幕；从同一视频的先前运行中保留该候选，防止版本回退。它仍是历史模型候选，并非人工确认真值。',
            })
    write_srt(merged, output_srt)
    fields = ['action', 'start', 'end', 'prior_source', 'prior_text', 'current_text', 'reason']
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    with report_csv.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report)
    summary = {
        'current_cues': len(current), 'prior_runs_checked': len(prior_srt_paths),
        'preserved_or_restored': restored, 'prior_current_conflicts': conflicts,
        'already_present': matched, 'output_srt': str(output_srt), 'report_csv': str(report_csv),
    }
    summary_txt.parent.mkdir(parents=True, exist_ok=True)
    summary_txt.write_text(
        'ASR 回归保护摘要\n' + '=' * 56 + '\n' +
        f"本轮字幕：{len(current)} 条\n" +
        f"检查先前运行：{len(prior_srt_paths)} 轮\n" +
        f"保留/恢复旧版本独有字幕：{restored} 条\n" +
        f"旧版/新版文本冲突：{conflicts} 条\n" +
        f"已被本轮字幕覆盖：{matched} 条\n\n" +
        '说明：历史字幕不是人工确认真值。本机制优先防止新版静默丢失旧版内容；冲突文本不静默覆盖，需检查报告。\n' +
        f"回归保护字幕：{output_srt}\n详细报告：{report_csv}\n",
        encoding='utf-8-sig',
    )
    return summary
