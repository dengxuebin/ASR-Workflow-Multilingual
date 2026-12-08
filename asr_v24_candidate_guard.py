#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.4 candidate ledger and no-silent-regression evidence layer.

This module does not declare ASR hypotheses to be ground truth. It preserves
all distinct timestamped candidates from the current run and prior runs,
compares them with the selected final SRT, and emits a compact review list.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from asr_v23_repair import parse_srt, write_srt, _shorter_overlap, _sim, _norm


def _distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    return max(0.0, max(float(a['start']) - float(b['end']), float(b['start']) - float(a['end'])))


def _family(label: str) -> str:
    value = label.lower()
    if 'whisper' in value:
        return 'whisper'
    if 'rumble' in value:
        return 'rumble'
    if 'prior' in value or 'history' in value:
        return 'historical_final'
    if 'final' in value or 'qa' in value:
        return 'qa_final'
    if 'parakeet' in value or 'phone' in value or 'channel' in value or 'focus' in value:
        return 'parakeet'
    return 'other'


def _add_source(sources: list[dict[str, Any]], label: str, path: Path | None, role: str) -> None:
    if path is None or not path.is_file() or path.stat().st_size == 0:
        return
    resolved = path.resolve()
    if any(x['path'] == resolved for x in sources):
        return
    cues = parse_srt(resolved)
    if not cues:
        return
    sources.append({
        'label': label,
        'path': resolved,
        'role': role,
        'family': _family(label),
        'cues': cues,
    })


def build_candidate_evidence(
    *,
    output_root: Path,
    current_srt: Path,
    qa_input_srt: Path,
    latest_final_srt: Path | None,
    rescue_candidates: list[tuple[str, Path]],
    rumble_srt: Path | None,
    prior_srt_paths: list[Path],
) -> dict[str, Any]:
    """Build a complete, auditable candidate inventory for one run.

    Outputs:
      V24_CANDIDATE_LEDGER.csv       every cue with source and relation to final
      V24_ALTERNATE_CANDIDATES.srt   distinct alternatives not represented by final
      V24_PATH_SCORECARD.csv         candidate coverage/difference counts per path
      V24_CANDIDATE_EVIDENCE.txt     compact operator-facing summary

    The selected final subtitle is never overwritten by this module.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    sources: list[dict[str, Any]] = []
    _add_source(sources, 'current_parakeet_vad', current_srt, 'current_primary')
    _add_source(sources, 'current_qa_input', qa_input_srt, 'current_qa_input')
    for label, path in rescue_candidates:
        _add_source(sources, label, path, 'current_rescue')
    _add_source(sources, 'current_rumble_timestamps', rumble_srt, 'current_rumble')
    _add_source(sources, 'current_final', latest_final_srt, 'current_final')
    for index, path in enumerate(prior_srt_paths, 1):
        _add_source(sources, f'history_{index:02d}_prior_final', path, 'prior_final')

    final_cues = parse_srt(latest_final_srt) if latest_final_srt and latest_final_srt.is_file() else []
    ledger_rows: list[dict[str, str]] = []
    alt_rows: list[dict[str, Any]] = []
    source_stats: dict[str, dict[str, int]] = defaultdict(lambda: {
        'cue_count': 0, 'matched_to_final': 0, 'different_from_final': 0,
        'unmatched_to_final': 0, 'prior_only': 0,
    })
    attention: list[dict[str, str]] = []

    for source in sources:
        label = source['label']
        stats = source_stats[label]
        for cue_index, cue in enumerate(source['cues'], 1):
            stats['cue_count'] += 1
            best = None
            best_score = -1.0
            for final_index, final in enumerate(final_cues, 1):
                overlap = _shorter_overlap(cue, final)
                distance = _distance(cue, final)
                similarity = _sim(cue['text'], final['text'])
                # A shared time span is stronger than text similarity because
                # one side may have dropped exactly the word we need to find.
                score = overlap * 2.0 + max(0.0, 0.35 - distance) * 0.8 + similarity * 0.25
                if (overlap >= 0.30 or (distance <= 0.20 and similarity >= 0.35)) and score > best_score:
                    best_score = score
                    best = (final_index, final, overlap, distance, similarity)

            if best is None:
                relation = 'NO_FINAL_TIME_MATCH'
                final_index = ''
                final_text = ''
                similarity = 0.0
                stats['unmatched_to_final'] += 1
                if source['role'] == 'prior_final':
                    stats['prior_only'] += 1
                alt_rows.append({**cue, 'source': label, 'family': source['family'],
                                 'reason': 'no matching cue in current final'})
                attention.append({
                    'start': f"{float(cue['start']):.3f}", 'end': f"{float(cue['end']):.3f}",
                    'source': label, 'candidate': str(cue['text']),
                    'reason': '该候选在当前最终字幕附近没有对应条目',
                })
            else:
                final_index, final, overlap, distance, similarity = best
                final_text = str(final['text'])
                # Exact normalized token comparison is intentional: a single
                # missing function word (e.g. 'the', 'a', 'to') can have a very
                # high sentence-level similarity but is still a real ASR variant.
                if _norm(cue['text']) == _norm(final['text']):
                    relation = 'SAME_NORMALIZED_TEXT'
                    stats['matched_to_final'] += 1
                else:
                    relation = 'TIME_ALIGNED_TEXT_VARIANT'
                    stats['different_from_final'] += 1
                    if source['role'] == 'prior_final':
                        stats['prior_only'] += 1
                    alt_rows.append({**cue, 'source': label, 'family': source['family'],
                                     'reason': f'time-aligned alternative to final cue {final_index}'})
                    attention.append({
                        'start': f"{float(cue['start']):.3f}", 'end': f"{float(cue['end']):.3f}",
                        'source': label, 'candidate': str(cue['text']),
                        'reason': f'同一时间段存在不同文本；当前最终字幕为：{final_text}',
                    })

            ledger_rows.append({
                'source': label,
                'family': source['family'],
                'role': source['role'],
                'source_cue_index': str(cue_index),
                'start': f"{float(cue['start']):.3f}",
                'end': f"{float(cue['end']):.3f}",
                'text': str(cue['text']),
                'relation_to_current_final': relation,
                'matched_final_cue_index': str(final_index),
                'similarity_to_final': f"{similarity:.3f}",
                'final_text': final_text,
                'source_file': str(source['path']),
            })

    # Deduplicate alternative rows only when time and wording are effectively
    # the same. Keep variants from different models if the wording differs.
    deduped_alts: list[dict[str, Any]] = []
    for row in sorted(alt_rows, key=lambda x: (float(x['start']), float(x['end']), str(x['source']))):
        duplicate = False
        for prior in reversed(deduped_alts[-12:]):
            overlap = _shorter_overlap(row, prior)
            if overlap >= 0.55 and _sim(str(row['text']), str(prior['text'])) >= 0.90:
                prior_sources = set(str(prior.get('source', '')).split(';'))
                prior_sources.add(str(row.get('source', '')))
                prior['source'] = ';'.join(sorted(x for x in prior_sources if x))
                duplicate = True
                break
        if not duplicate:
            deduped_alts.append(dict(row))

    ledger_path = output_root / 'V24_CANDIDATE_LEDGER.csv'
    ledger_fields = [
        'source', 'family', 'role', 'source_cue_index', 'start', 'end', 'text',
        'relation_to_current_final', 'matched_final_cue_index', 'similarity_to_final',
        'final_text', 'source_file',
    ]
    with ledger_path.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=ledger_fields)
        writer.writeheader()
        writer.writerows(ledger_rows)

    alternates_srt = output_root / 'V24_ALTERNATE_CANDIDATES.srt'
    write_srt(deduped_alts, alternates_srt)

    scorecard_path = output_root / 'V24_PATH_SCORECARD.csv'
    score_fields = ['source', 'family', 'cue_count', 'matched_to_final', 'different_from_final', 'unmatched_to_final', 'prior_only']
    with scorecard_path.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=score_fields)
        writer.writeheader()
        for source in sources:
            st = source_stats[source['label']]
            writer.writerow({'source': source['label'], 'family': source['family'], **st})

    # Compact attention list grouped by nearby time. It is intentionally a
    # review aid, not a claim that any candidate text is correct.
    attention.sort(key=lambda x: (float(x['start']), float(x['end'])))
    compact: list[dict[str, Any]] = []
    for row in attention:
        if compact and float(row['start']) <= float(compact[-1]['end']) + 0.35:
            existing = compact[-1]
            existing['end'] = f"{max(float(existing['end']), float(row['end'])):.3f}"
            existing['items'].append(row)
        else:
            compact.append({'start': row['start'], 'end': row['end'], 'items': [row]})

    summary_path = output_root / 'V24_CANDIDATE_EVIDENCE.txt'
    lines = [
        'English ASR V2.4 - CANDIDATE EVIDENCE SUMMARY', '=' * 68,
        f'Candidate sources: {len(sources)}',
        f'Candidate subtitle cues inventoried: {len(ledger_rows)}',
        f'Alternate cue hypotheses retained: {len(deduped_alts)}',
        f'Time/text attention windows: {len(compact)}',
        '', 'Important: ASR candidates and historical captions are hypotheses, not ground truth.',
        'The selected final SRT was NOT overwritten by this evidence pass.',
        'Open V24_ALTERNATE_CANDIDATES.srt only as a review track; it may contain overlapping alternative captions.',
        '', 'PATH COVERAGE (candidate differences are not accuracy scores):',
    ]
    for source in sources:
        st = source_stats[source['label']]
        lines.append('{} | cues={} | different={} | unmatched={} | prior-only={}'.format(
            source['label'], st['cue_count'], st['different_from_final'], st['unmatched_to_final'], st['prior_only']))
    lines += ['', 'TIME WINDOWS TO CHECK:']
    if compact:
        for index, group in enumerate(compact, 1):
            lines.append(f"{index}. {group['start']} - {group['end']}")
            shown = set()
            for item in group['items']:
                key = (item['source'], item['candidate'], item['reason'])
                if key in shown:
                    continue
                shown.add(key)
                lines.append(f"   [{item['source']}] {item['candidate']} | {item['reason']}")
    else:
        lines.append('No candidate differences or unrepresented cues were found. This does not prove that no speech was missed.')
    lines += [
        '', 'FILES:',
        f'Ledger: {ledger_path}',
        f'Alternate candidates SRT: {alternates_srt}',
        f'Path scorecard: {scorecard_path}',
    ]
    summary_path.write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')

    return {
        'status': 'completed',
        'source_count': len(sources),
        'ledger_rows': len(ledger_rows),
        'alternate_cues': len(deduped_alts),
        'attention_windows': len(compact),
        'ledger_csv': str(ledger_path),
        'alternate_srt': str(alternates_srt),
        'scorecard_csv': str(scorecard_path),
        'summary_txt': str(summary_path),
        'attention': [
            {'start': g['start'], 'end': g['end'], 'count': len(g['items'])}
            for g in compact
        ],
    }
