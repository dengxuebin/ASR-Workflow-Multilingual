#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.9 subtitle integrity guard.

Audits and conservatively proposes fixes for:
- duplicated text across adjacent/overlapping subtitle cues;
- cues that end early when current word-level/segment-level JSON supports a later end;
- historical short phrases missing from the current final subtitle.

It never overwrites the Workbench final.srt. A separate V29_SUBTITLE_INTEGRITY_CANDIDATE.srt
is produced only when there is sufficiently strong structural/timestamp evidence.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from asr_v27_short_phrase_guard import (
    find_prior_english_srts, fmt_time, norm, parse_srt, tokens, write_srt,
)
from asr_v28_alignment_guard import _collect_timed_units

TOKEN_SPAN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?", re.I)


def _token_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0).lower().replace("’", "'"), m.start(), m.end()) for m in TOKEN_SPAN_RE.finditer(text or "")]


def _trim_prefix_tokens(text: str, count: int) -> str:
    spans = _token_spans(text)
    if count <= 0 or len(spans) < count:
        return text.strip()
    cut = spans[count - 1][2]
    return text[cut:].lstrip(" \t,.;:!?—–-…")


def _tail_after_tokens(text: str, count: int) -> str:
    """Return the source segment tail after N tokens, preserving original case."""
    spans = _token_spans(text)
    if count <= 0 or len(spans) <= count:
        return ""
    cut = spans[count - 1][2]
    return text[cut:].lstrip(" \t,.;:!?—–-…")


def _prior_run_root(srt_path: Path) -> Path:
    """Resolve an SRT nested under qa_runs back to its outer run directory."""
    for parent in srt_path.parents:
        if parent.name.lower().startswith("qa_runs"):
            return parent.parent
    for parent in srt_path.parents:
        if parent.name.startswith("run_"):
            return parent
    return srt_path.parent


def _read_focus_targets(path: Path, media_name: str, duration: float) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not path.is_file():
        return result
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            name = str(row.get("media_name") or "").strip()
            if name not in {"", "*", media_name} and name.lower() != media_name.lower():
                continue
            try:
                start = float(row.get("start_seconds") or 0)
                end = float(row.get("end_seconds") or 0)
                pad = float(row.get("padding_seconds") or 2)
            except (TypeError, ValueError):
                continue
            if 0 <= start < end and start < duration:
                result.append({
                    "start": start, "end": min(duration, end),
                    "padding": min(12.0, max(0.0, pad)),
                    "tag": str(row.get("tag") or "focus"),
                    "hint": str(row.get("reported_hint") or "").strip(),
                    "issue_type": str(row.get("issue_type") or "missed_speech").strip(),
                })
    return result


def _collect_json_units(search_roots: list[Path], duration: float, *, max_files: int = 120) -> tuple[list[dict[str, Any]], list[str]]:
    paths: list[Path] = []
    seen_paths: set[str] = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.json"):
            nm = path.name.lower()
            if any(x in nm for x in ("manifest", "assessment", "memory", "diagnostic", "status", "summary")):
                continue
            # Focus local JSON carries batch-relative timestamps. Use only mapped outputs.
            if "_focus_" in nm and "mapped" not in nm:
                continue
            try:
                if path.stat().st_size <= 0 or path.stat().st_size > 250_000_000:
                    continue
            except OSError:
                continue
            key = str(path.resolve()).lower()
            if key not in seen_paths:
                seen_paths.add(key)
                paths.append(path)
    paths.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    units: list[dict[str, Any]] = []
    used: set[tuple[float, float, str, str]] = set()
    scanned: list[str] = []
    for path in paths[:max_files]:
        # Only likely ASR outputs: avoid unrelated QA JSON and caches.
        nm = path.name.lower()
        if not any(k in nm for k in ("parakeet", "whisper", "rumble", "asr", "transcription", "focus")):
            continue
        parsed = _collect_timed_units(path, duration)
        if not parsed:
            continue
        scanned.append(str(path))
        source = path.name
        for item in parsed:
            key = (round(float(item["start"]), 3), round(float(item["end"]), 3), norm(item["text"]), str(item.get("granularity", "")))
            if key in used:
                continue
            used.add(key)
            units.append({**item, "source": source, "source_path": str(path)})
    units.sort(key=lambda x: (float(x["start"]), float(x["end"]), norm(x["text"])))
    return units, scanned


def _word_stream(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    words = [u for u in units if int(u.get("word_count", 0)) == 1 and tokens(u.get("text", ""))]
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int, str]] = set()
    for u in sorted(words, key=lambda x: (str(x.get("source_path", "")), float(x["start"]), float(x["end"]))):
        t = tokens(u["text"])[0]
        source_path = str(u.get("source_path", u.get("source", "")))
        key = (source_path, round(float(u["start"]) * 1000), round(float(u["end"]) * 1000), t)
        if key in seen:
            continue
        seen.add(key)
        out.append({"token": t, "start": float(u["start"]), "end": float(u["end"]),
                    "source": u.get("source", ""), "source_path": source_path})
    return out


def _find_phrase_occurrences(words: list[dict[str, Any]], phrase_tokens: list[str], start: float, end: float, margin: float = 1.5) -> list[dict[str, Any]]:
    if not phrase_tokens:
        return []
    # Never concatenate words from different ASR JSON files: model timestamps
    # differ slightly and interleaving them can hide a valid phrase sequence.
    by_source: dict[str, list[dict[str, Any]]] = {}
    for word in words:
        by_source.setdefault(str(word.get("source_path", word.get("source", ""))), []).append(word)
    hits: list[dict[str, Any]] = []
    n = len(phrase_tokens)
    for source, source_words in by_source.items():
        near = [w for w in sorted(source_words, key=lambda x: float(x["start"]))
                if float(w["end"]) >= start - margin and float(w["start"]) <= end + margin]
        for i in range(0, len(near) - n + 1):
            seq = near[i:i+n]
            if [x["token"] for x in seq] == phrase_tokens:
                if all(float(seq[j]["start"]) - float(seq[j-1]["end"]) <= 0.9 for j in range(1, len(seq))):
                    hits.append({"start": float(seq[0]["start"]), "end": float(seq[-1]["end"]),
                                 "words": seq, "source_path": source})
    # Collapse model duplicates with nearly identical timing while preserving
    # separate occurrences spoken at different times.
    result: list[dict[str, Any]] = []
    for h in sorted(hits, key=lambda x: (x["start"], x["end"])):
        if not any(abs(h["start"] - x["start"]) <= 0.25 and abs(h["end"] - x["end"]) <= 0.35 for x in result):
            result.append(h)
    return result

def _contains_tokens(outer: list[str], inner: list[str]) -> bool:
    if not inner or len(inner) > len(outer):
        return False
    return any(outer[i:i+len(inner)] == inner for i in range(len(outer)-len(inner)+1))


def _parse_historical_phrase_srt(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return parse_srt(path)


def run_v29_subtitle_integrity(*, output_root: Path, output_parent: Path, current_run_dir: Path,
                               media_path: Path, media_duration: float, focus_csv: Path,
                               current_final_srt: Path | None) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    current = parse_srt(current_final_srt)
    base_cues = [dict(c) for c in current]
    prior_runs = find_prior_english_srts(output_parent, current_run_dir, media_path, media_duration, max_runs=50, max_files_per_run=60)
    targets = _read_focus_targets(focus_csv, media_path.name, media_duration)
    # Structural duplicate/truncation decisions must use CURRENT-run JSON only.
    # Historical runs are used for recovery hypotheses, never to count how many
    # times a phrase was spoken in the current audio.
    units, json_paths = _collect_json_units([output_root], media_duration)
    word_stream = _word_stream(units)

    duplicate_rows: list[dict[str, str]] = []
    trunc_rows: list[dict[str, str]] = []
    recovery_rows: list[dict[str, str]] = []
    history_candidates: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    candidate_cues = [dict(c) for c in current]

    # A) Detect duplicated prefix/suffix across adjacent cues. Auto-trim only when
    # the current ASR word timeline contains the repeated phrase exactly once.
    for i in range(len(candidate_cues) - 1):
        a, b = candidate_cues[i], candidate_cues[i+1]
        ta, tb = tokens(a.get("text", "")), tokens(b.get("text", ""))
        if len(ta) < 2 or len(tb) < 2:
            continue
        overlap = min(float(a["end"]), float(b["end"])) - max(float(a["start"]), float(b["start"]))
        near_start = float(b["start"]) <= float(a["end"]) + 0.20
        if not near_start or overlap < 0.10:
            continue
        # Find the longest prefix of B duplicated from the end of A.
        dup_n = 0
        for n in range(min(len(ta), len(tb)), 1, -1):
            if ta[-n:] == tb[:n]:
                dup_n = n
                break
        if dup_n < 2:
            continue
        dup_phrase = ta[-dup_n:]
        phrase_times = _find_phrase_occurrences(word_stream, dup_phrase, float(a["start"]), float(b["end"]), margin=1.0)
        action = "REPORT_ONLY_INSUFFICIENT_WORD_EVIDENCE"
        proposed_b_text = b["text"]
        if len(phrase_times) == 1:
            proposed_b_text = _trim_prefix_tokens(str(b["text"]), dup_n)
            if proposed_b_text:
                proposed_start = max(float(b["start"]), min(float(b["end"])-0.02, float(a["end"])-0.01))
                if proposed_start < float(b["end"]):
                    candidate_cues[i+1]["text"] = proposed_b_text
                    candidate_cues[i+1]["start"] = proposed_start
                    action = "TRIM_DUPLICATE_PREFIX_IN_CANDIDATE"
                else:
                    action = "REPORT_ONLY_NO_VALID_REMAINDER_TIMING"
            else:
                candidate_cues[i+1]["text"] = ""
                action = "REMOVE_DUPLICATE_CUE_IN_CANDIDATE"
            changes.append({"kind": "duplicate", "cue_index": i+1, "action": action})
        elif len(phrase_times) >= 2:
            action = "KEEP_POSSIBLE_SPOKEN_REPETITION"
        duplicate_rows.append({
            "cue_a_start": f"{float(a['start']):.3f}", "cue_a_end": f"{float(a['end']):.3f}",
            "cue_a_text": str(a["text"]), "cue_b_start": f"{float(b['start']):.3f}", "cue_b_end": f"{float(b['end']):.3f}",
            "cue_b_text": str(b["text"]), "repeated_tokens": " ".join(dup_phrase),
            "word_timeline_occurrences": str(len(phrase_times)), "action": action,
        })

    # B) Detect prematurely short cues. First use exact word-level phrase timing;
    # then use a parent segment only if the cue phrase is its exact prefix and
    # the remaining words are not already present in adjacent SRT cues.
    for i, cue in enumerate(candidate_cues):
        cue_tokens = tokens(cue.get("text", ""))
        if len(cue_tokens) < 2:
            continue
        cstart, cend = float(cue["start"]), float(cue["end"])
        cue_duration = cend - cstart
        if cue_duration > 1.8:
            continue
        word_hits = _find_phrase_occurrences(word_stream, cue_tokens, cstart, cend, margin=1.8)
        extension_end = None
        extension_text = None
        evidence = ""
        if word_hits:
            closest = min(word_hits, key=lambda h: abs(h["start"] - cstart))
            if abs(closest["start"] - cstart) <= 1.25 and closest["end"] > cend + 0.25:
                extension_end = closest["end"]
                evidence = "exact_word_level_phrase_end"

        # Segment-level fallback: segment starts with the cue tokens and extends past the cue.
        if extension_end is None:
            seg_candidates = [u for u in units if u.get("granularity") == "segment_or_phrase"
                              and float(u["start"]) <= cstart + 0.8 and float(u["end"]) > cend + 0.35
                              and float(u["end"]) - cstart <= 4.5]
            for seg in seg_candidates:
                seg_tokens = tokens(seg.get("text", ""))
                if len(seg_tokens) <= len(cue_tokens) or seg_tokens[:len(cue_tokens)] != cue_tokens:
                    continue
                tail = seg_tokens[len(cue_tokens):]
                tail_text = _tail_after_tokens(str(seg.get("text", "")), len(cue_tokens))
                nearby_other = []
                for j, other in enumerate(candidate_cues):
                    if j == i:
                        continue
                    if float(other["end"]) >= cstart - 0.5 and float(other["start"]) <= float(seg["end"]) + 0.3:
                        nearby_other.extend(tokens(other.get("text", "")))
                # If any of the proposed tail tokens already appear in adjacent
                # captions, leave the cue untouched rather than risk duplication.
                if set(tail) & set(nearby_other):
                    continue
                extension_end = float(seg["end"])
                extension_text = tail_text or " ".join(tail)
                evidence = "segment_prefix_with_uncovered_tail"
                break

        if extension_end is not None:
            next_start = min((float(x["start"]) for j, x in enumerate(candidate_cues) if j != i and float(x["start"]) > cstart + 0.01), default=media_duration)
            safe_end = min(float(extension_end), cend + 2.5, next_start - 0.03)
            if safe_end > cend + 0.20:
                old_text = str(cue["text"])
                if extension_text:
                    candidate_cues[i]["text"] = old_text.rstrip() + " " + extension_text
                candidate_cues[i]["end"] = safe_end
                changes.append({"kind": "truncation", "cue_index": i, "action": "EXTEND_CUE_FROM_ASR_TIMING_OR_SEGMENT"})
                trunc_rows.append({
                    "start": f"{cstart:.3f}", "old_end": f"{cend:.3f}", "proposed_end": f"{safe_end:.3f}",
                    "old_text": old_text, "proposed_text": str(candidate_cues[i]["text"]),
                    "evidence": evidence, "action": "EXTEND_IN_CANDIDATE",
                })

    # Explicitly report a user-flagged short phrase even when no reliable timing
    # evidence exists to extend it. This avoids silently skipping the problem.
    for target in targets:
        if target["issue_type"] != "cue_truncation" or not target["hint"]:
            continue
        hint_tokens = tokens(target["hint"])
        nearby = [c for c in current if float(c["end"]) >= target["start"] - max(2.0, target["padding"])
                  and float(c["start"]) <= target["end"] + max(2.0, target["padding"])]
        for cue in nearby:
            cue_tokens = tokens(cue.get("text", ""))
            if not hint_tokens or not _contains_tokens(cue_tokens, hint_tokens):
                continue
            if any(abs(float(r["start"]) - float(cue["start"])) < 0.01 for r in trunc_rows):
                continue
            trunc_rows.append({
                "start": f"{float(cue['start']):.3f}", "old_end": f"{float(cue['end']):.3f}",
                "proposed_end": f"{float(cue['end']):.3f}", "old_text": str(cue["text"]),
                "proposed_text": str(cue["text"]), "evidence": "no_reliable_later_word_or_segment_time_found",
                "action": "REPORT_ONLY_NO_TIMING_EVIDENCE",
            })

    # C) Historical recovery diagnostics for user-reported short phrases/fillers.
    phrase_targets = [t for t in targets if t["issue_type"] in {"historical_phrase", "cue_truncation", "timing_alignment", "duplicate_check"} and t["hint"]]
    for target in phrase_targets:
        hint_tokens = tokens(target["hint"].replace("?", ""))
        left = max(0.0, target["start"] - max(2.0, target["padding"]))
        right = min(media_duration, target["end"] + max(2.0, target["padding"]))
        cur_text = " ".join(c["text"] for c in current if float(c["end"]) >= left and float(c["start"]) <= right)
        current_has = _contains_tokens(tokens(cur_text), hint_tokens)
        history_hits: list[dict[str, Any]] = []
        for source in prior_runs:
            for cue in parse_srt(source["path"]):
                if float(cue["end"]) < left or float(cue["start"]) > right:
                    continue
                source_tokens = tokens(cue["text"])
                if _contains_tokens(source_tokens, hint_tokens):
                    history_hits.append({**cue, "run_id": source["run_id"], "source": str(source["path"])})
        run_ids = sorted({h["run_id"] for h in history_hits})
        status = "PRESENT_CURRENT" if current_has else ("HISTORICAL_CANDIDATE_MISSING_NOW" if history_hits else "HINT_NOT_FOUND_IN_HISTORY")
        recovery_rows.append({
            "start": f"{target['start']:.3f}", "end": f"{target['end']:.3f}", "phrase": target["hint"],
            "issue_type": target["issue_type"], "present_current": str(current_has),
            "historical_runs": str(len(run_ids)), "status": status,
            "historical_sources": " || ".join(sorted({h["source"] for h in history_hits})),
        })
        if not current_has and history_hits:
            best = min(history_hits, key=lambda h: abs((float(h["start"]) + float(h["end"])) / 2 - (target["start"] + target["end"]) / 2))
            history_candidates.append({"start": float(best["start"]), "end": float(best["end"]),
                                       "text": f"[historical candidate; unverified] {target['hint']}"})

    # Merge exact historical candidates in close time ranges.
    merged_hist: list[dict[str, Any]] = []
    for item in sorted(history_candidates, key=lambda x: (x["start"], x["end"], x["text"])):
        if merged_hist and norm(merged_hist[-1]["text"]) == norm(item["text"]) and abs(merged_hist[-1]["start"] - item["start"]) <= 1.0:
            merged_hist[-1]["start"] = min(merged_hist[-1]["start"], item["start"])
            merged_hist[-1]["end"] = max(merged_hist[-1]["end"], item["end"])
        else:
            merged_hist.append(dict(item))

    # Outputs
    duplicate_csv = output_root / "V29_DUPLICATE_SUBTITLE_REPORT.csv"
    duplicate_fields = list(duplicate_rows[0]) if duplicate_rows else ["cue_a_start", "cue_a_end", "cue_a_text", "cue_b_start", "cue_b_end", "cue_b_text", "repeated_tokens", "word_timeline_occurrences", "action"]
    with duplicate_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=duplicate_fields); w.writeheader(); w.writerows(duplicate_rows)

    trunc_csv = output_root / "V29_EARLY_END_REPORT.csv"
    trunc_fields = list(trunc_rows[0]) if trunc_rows else ["start", "old_end", "proposed_end", "old_text", "proposed_text", "evidence", "action"]
    with trunc_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=trunc_fields); w.writeheader(); w.writerows(trunc_rows)

    recovery_csv = output_root / "V29_HISTORICAL_PHRASE_REPORT.csv"
    recovery_fields = list(recovery_rows[0]) if recovery_rows else ["start", "end", "phrase", "issue_type", "present_current", "historical_runs", "status", "historical_sources"]
    with recovery_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=recovery_fields); w.writeheader(); w.writerows(recovery_rows)

    candidate_path = output_root / "V29_SUBTITLE_INTEGRITY_CANDIDATE.srt"
    if changes:
        write_srt([c for c in candidate_cues if str(c.get("text", "")).strip()], candidate_path)
    else:
        candidate_path.write_text("", encoding="utf-8-sig")
    history_srt = output_root / "V29_HISTORICAL_PHRASE_RECOVERY_CANDIDATE.srt"
    write_srt(merged_hist, history_srt)

    report_lines = [
        "English ASR V2.9 - SUBTITLE INTEGRITY AUDIT", "=" * 72,
        f"Current final SRT: {current_final_srt or 'not available'}",
        f"Previous runs inspected: {len({x['run_id'] for x in prior_runs})}",
        f"ASR JSON files with timed units: {len(json_paths)}",
        f"Adjacent-cue duplicate candidates: {len(duplicate_rows)}",
        f"Automatic duplicate corrections proposed: {sum(1 for x in duplicate_rows if x['action'] in {'TRIM_DUPLICATE_PREFIX_IN_CANDIDATE', 'REMOVE_DUPLICATE_CUE_IN_CANDIDATE'})}",
        f"Premature cue-end candidates: {len(trunc_rows)}",
        f"Historical phrase targets: {len(recovery_rows)}",
        f"Historical phrase candidates missing now: {sum(1 for x in recovery_rows if x['status'] == 'HISTORICAL_CANDIDATE_MISSING_NOW')}",
        "", "DUPLICATE SUBTITLES:",
    ]
    for row in duplicate_rows:
        report_lines.append(f"{row['cue_a_start']}-{row['cue_a_end']} -> {row['cue_b_start']}-{row['cue_b_end']} | repeated={row['repeated_tokens']} | word occurrences={row['word_timeline_occurrences']} | {row['action']}")
    report_lines += ["", "PREMATURE CUE ENDS:"]
    for row in trunc_rows:
        report_lines.append(f"{row['start']} old_end={row['old_end']} proposed_end={row['proposed_end']} | {row['old_text']} => {row['proposed_text']} | {row['evidence']}")
    report_lines += ["", "HISTORICAL PHRASE REGRESSIONS:"]
    for row in recovery_rows:
        if row["status"] != "PRESENT_CURRENT":
            report_lines.append(f"{row['start']}-{row['end']} | {row['phrase']} | {row['status']} | historical runs={row['historical_runs']}")
    report_lines += ["", "Important: all historical hypotheses remain unverified; no ASR model weights were trained.",
                     "The official final.srt is never overwritten. Any automatic edits are only in the separate candidate SRT.",
                     "A report cannot prove that an audio interval contains speech when no model produced a word candidate.",
                     "", f"Duplicate report: {duplicate_csv}", f"Early-end report: {trunc_csv}",
                     f"Historical phrase report: {recovery_csv}", f"Integrity candidate SRT: {candidate_path}",
                     f"Historical phrase recovery SRT: {history_srt}"]
    report_path = output_root / "V29_SUBTITLE_INTEGRITY_REPORT.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8-sig")
    return {
        "status": "completed", "prior_runs": len({x["run_id"] for x in prior_runs}),
        "json_files": len(json_paths), "duplicate_candidates": len(duplicate_rows),
        "duplicate_changes": sum(1 for x in duplicate_rows if x["action"] in {"TRIM_DUPLICATE_PREFIX_IN_CANDIDATE", "REMOVE_DUPLICATE_CUE_IN_CANDIDATE"}),
        "early_end_candidates": len(trunc_rows),
        "historical_missing": sum(1 for x in recovery_rows if x["status"] == "HISTORICAL_CANDIDATE_MISSING_NOW"),
        "duplicate_csv": str(duplicate_csv), "early_end_csv": str(trunc_csv),
        "recovery_csv": str(recovery_csv), "candidate_srt": str(candidate_path),
        "history_srt": str(history_srt), "report_txt": str(report_path),
        "duplicate_rows": duplicate_rows, "truncation_rows": trunc_rows, "recovery_rows": recovery_rows,
    }
