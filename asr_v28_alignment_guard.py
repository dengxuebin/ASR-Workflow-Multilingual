#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.8 historical phrase recovery and subtitle timing alignment audit.

This module is deliberately conservative: it never overwrites final.srt. It
compares current subtitle cues, historical SRT hypotheses and word/segment
timestamps found in ASR JSON files. A timing correction is only proposed in a
separate review SRT when the exact phrase is a standalone cue and at least two
independent historical runs agree on its earlier timing.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from asr_v27_short_phrase_guard import (
    find_prior_english_srts, parse_srt, tokens, norm, fmt_time, write_srt,
)

TIME_KEYS_START = ("start", "start_time", "start_seconds", "from", "t0", "begin")
TIME_KEYS_END = ("end", "end_time", "end_seconds", "to", "t1", "finish")
TEXT_KEYS = ("text", "word", "token", "content", "piece")


def _numeric_time(value: Any, key: str, duration: float) -> float | None:
    if isinstance(value, dict):
        for k in ("seconds", "sec", "value", "timestamp"):
            if k in value:
                return _numeric_time(value[k], k, duration)
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    # Whisper-style t0/t1 can be centiseconds; from/to is commonly ms.
    if key in {"from", "to"}:
        if number > duration * 4:
            number /= 1000.0
    elif key in {"t0", "t1"}:
        if number > duration * 4:
            number /= 100.0 if number < duration * 100 else 1000.0
    elif number > duration * 4 and number > 1000:
        number /= 1000.0
    return number if number >= 0 else None


def _collect_timed_units(json_path: Path, duration: float) -> list[dict[str, Any]]:
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return []
    found: list[dict[str, Any]] = []
    seen: set[tuple[float, float, str]] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            text_value = None
            text_key = None
            for key in TEXT_KEYS:
                if key in node and isinstance(node[key], (str, int, float)):
                    text_value = str(node[key]).strip()
                    text_key = key
                    if text_value:
                        break
            start = end = None
            sk = ek = ""
            for key in TIME_KEYS_START:
                if key in node:
                    start = _numeric_time(node[key], key, duration)
                    sk = key
                    if start is not None:
                        break
            for key in TIME_KEYS_END:
                if key in node:
                    end = _numeric_time(node[key], key, duration)
                    ek = key
                    if end is not None:
                        break
            if text_value and start is not None and end is not None and end > start and start <= duration + 2:
                if end > duration + max(5.0, duration * 0.01):
                    # Avoid interpreting frame indices or malformed units as seconds.
                    pass
                else:
                    key = (round(start, 4), round(end, 4), text_value.lower())
                    if key not in seen:
                        seen.add(key)
                        word_count = len(tokens(text_value))
                        explicit_word = text_key in {"word", "token", "piece"}
                        found.append({
                            "start": start, "end": end, "text": text_value,
                            "word_count": word_count,
                            "granularity": "word_or_token" if explicit_word or word_count == 1 else "segment_or_phrase",
                            "time_keys": f"{sk}/{ek}",
                        })
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(payload)
    found.sort(key=lambda x: (x["start"], x["end"]))
    return found


def _phrase_match_in_cues(cues: list[dict[str, Any]], phrase: str, start: float, end: float,
                          margin: float = 5.0) -> list[dict[str, Any]]:
    needle = tokens(phrase)
    if not needle:
        return []
    near = [c for c in cues if float(c["end"]) >= max(0, start - margin)
            and float(c["start"]) <= end + margin]
    hits: list[dict[str, Any]] = []
    for cue in near:
        ct = tokens(cue["text"])
        width = len(needle)
        if any(ct[i:i + width] == needle for i in range(max(0, len(ct) - width + 1))):
            hits.append(cue)
    # Phrase can be split over adjacent subtitle cues.
    for i in range(len(near)):
        joined: list[str] = []
        group = []
        for j in range(i, min(len(near), i + 4)):
            if group and float(near[j]["start"]) - float(group[-1]["end"]) > 1.4:
                break
            group.append(near[j])
            joined.extend(tokens(near[j]["text"]))
            width = len(needle)
            if any(joined[k:k + width] == needle for k in range(max(0, len(joined) - width + 1))):
                hits.append({"start": float(group[0]["start"]), "end": float(group[-1]["end"]),
                             "text": " ".join(x["text"] for x in group), "grouped_cues": len(group)})
                break
    # Deduplicate approximate same cue spans.
    out = []
    seen = set()
    for hit in hits:
        key = (round(float(hit["start"]), 2), round(float(hit["end"]), 2), norm(hit["text"]))
        if key not in seen:
            seen.add(key)
            out.append(hit)
    return out


def _phrase_match_in_units(units: list[dict[str, Any]], phrase: str, start: float, end: float,
                           margin: float = 5.0) -> list[dict[str, Any]]:
    needle = tokens(phrase)
    if not needle:
        return []
    near = [u for u in units if float(u["end"]) >= max(0, start - margin)
            and float(u["start"]) <= end + margin]
    # Prefer actual word/token units; parent phrase/segment items are fallback only.
    words = [u for u in near if u["word_count"] == 1]
    for source, granularity in ((words, "word_level"), (near, "segment_level")):
        flattened: list[tuple[str, dict[str, Any]]] = []
        for unit in source:
            ut = tokens(unit["text"])
            for token in ut:
                flattened.append((token, unit))
        for i in range(len(flattened) - len(needle) + 1):
            if [x[0] for x in flattened[i:i + len(needle)]] == needle:
                selected = [x[1] for x in flattened[i:i + len(needle)]]
                return [{
                    "start": min(float(x["start"]) for x in selected),
                    "end": max(float(x["end"]) for x in selected),
                    "text": phrase, "granularity": granularity,
                    "time_keys": ";".join(sorted({str(x.get("time_keys", "")) for x in selected})),
                }]
    return []


def _read_focus_ranges(path: Path, media_name: str, duration: float) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    result = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("media_name") or "").strip()
            if name not in {"*", media_name} and name.lower() != media_name.lower():
                continue
            try:
                start = float(row.get("start_seconds") or 0)
                end = float(row.get("end_seconds") or 0)
                padding = float(row.get("padding_seconds") or 3)
            except ValueError:
                continue
            if end <= start or start < 0 or start >= duration:
                continue
            result.append({
                "start": start, "end": min(duration, end),
                "padding": max(0.0, min(12.0, padding)),
                "tag": row.get("tag", "focus"),
                "hint": (row.get("reported_hint") or "").strip(),
                "issue_type": (row.get("issue_type") or "missed_speech").strip(),
            })
    # Several versions deliberately recorded the same user-reported window.
    # Merge exact same interval/type/hint rows while preserving all tag labels.
    merged: dict[tuple[float, float, str, str], dict[str, Any]] = {}
    for item in result:
        key = (round(item["start"], 3), round(item["end"], 3), item["issue_type"], norm(item["hint"]))
        if key not in merged:
            merged[key] = dict(item)
        else:
            merged[key]["padding"] = max(merged[key]["padding"], item["padding"])
            tags = [x for x in str(merged[key]["tag"]).split("|") if x]
            if item["tag"] not in tags:
                tags.append(item["tag"])
            merged[key]["tag"] = "|".join(tags)
    return sorted(merged.values(), key=lambda x: (x["start"], x["end"], x["issue_type"]))


def _find_prior_runs(output_parent: Path, current_run_dir: Path, media_path: Path,
                     duration: float, max_runs: int = 12) -> list[Path]:
    wanted = str(media_path.expanduser().resolve()).lower()
    runs: list[tuple[float, Path]] = []
    if not output_parent.is_dir():
        return []
    for run_dir in output_parent.glob("run_*"):
        if not run_dir.is_dir() or run_dir.resolve() == current_run_dir.resolve():
            continue
        manifest = run_dir / "english_workflow_manifest.json"
        if not manifest.is_file():
            continue
        try:
            data = json.loads(manifest.read_text(encoding="utf-8-sig"))
            source = str(Path(data.get("media", "")).expanduser().resolve()).lower()
            mdur = float((data.get("media_info") or {}).get("duration_seconds", -1))
        except Exception:
            continue
        if source == wanted and mdur >= 0 and abs(mdur - duration) <= 2:
            runs.append((run_dir.stat().st_mtime, run_dir))
    return [p for _, p in sorted(runs, reverse=True)[:max_runs]]


def audit_v28_alignment_and_recovery(*, output_root: Path, output_parent: Path,
                                    current_run_dir: Path, media_path: Path,
                                    media_duration: float, focus_csv: Path,
                                    current_final_srt: Path | None,
                                    v27_phrase_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    targets = _read_focus_ranges(focus_csv, media_path.name, media_duration)
    current_cues = parse_srt(current_final_srt)
    prior_runs = _find_prior_runs(output_parent, current_run_dir, media_path, media_duration)
    prior_srt_index: list[tuple[str, Path, list[dict[str, Any]]]] = []
    prior_json_index: list[tuple[str, Path, list[dict[str, Any]]]] = []
    for run_dir in prior_runs:
        for srt in run_dir.rglob("*.srt"):
            nm = srt.name.lower()
            if any(x in nm for x in ("translation_zh", "_zh.srt", "chinese", "translated")):
                continue
            if nm.startswith(("v27_historical_short_phrase_candidates", "v28_historical_phrase_candidates", "v28_timing_review_candidate", "v29_historical_phrase_recovery_candidate", "v29_subtitle_integrity_candidate")):
                # Do not treat our own previous reports as independent ASR evidence.
                continue
            if "_focus_" in nm and "mapped" not in nm:
                continue
            cues = parse_srt(srt)
            if cues:
                prior_srt_index.append((run_dir.name, srt, cues))
        json_candidates = []
        for js in run_dir.rglob("*.json"):
            nm = js.name.lower()
            if any(x in nm for x in ("manifest", "assessment", "memory", "diagnostic")):
                continue
            if not any(x in nm for x in ("parakeet", "whisper", "focus")):
                continue
            if js.stat().st_size > 250_000_000:
                continue
            json_candidates.append(js)
        for js in sorted(json_candidates, key=lambda x: x.stat().st_mtime, reverse=True)[:12]:
            units = _collect_timed_units(js, media_duration)
            if units:
                prior_json_index.append((run_dir.name, js, units))

    current_json_index: list[tuple[Path, list[dict[str, Any]]]] = []
    for js in output_root.rglob("*.json"):
        nm = js.name.lower()
        if any(x in nm for x in ("manifest", "assessment", "memory", "diagnostic")):
            continue
        if not any(x in nm for x in ("parakeet", "whisper", "focus")):
            continue
        if js.stat().st_size > 250_000_000:
            continue
        units = _collect_timed_units(js, media_duration)
        if units:
            current_json_index.append((js, units))

    timing_rows: list[dict[str, str]] = []
    recovery_rows: list[dict[str, str]] = []
    recovery_srt: list[dict[str, Any]] = []
    timing_review_srt = list(current_cues)
    timing_adjustments = 0
    missed_target_rows: list[dict[str, str]] = []

    for target in targets:
        start, end = target["start"], target["end"]
        hint = target["hint"]
        issue_type = target["issue_type"]
        margin = max(2.0, target["padding"])
        current_phrase_hits = _phrase_match_in_cues(current_cues, hint, start, end, margin) if hint else []
        prior_srt_hits: list[dict[str, Any]] = []
        prior_json_hits: list[dict[str, Any]] = []
        for run_id, path, cues in prior_srt_index:
            hits = _phrase_match_in_cues(cues, hint, start, end, margin) if hint else []
            if hits:
                best = min(hits, key=lambda x: abs((float(x["start"]) + float(x["end"])) / 2 - (start + end) / 2))
                prior_srt_hits.append({**best, "run_id": run_id, "source": str(path)})
        for run_id, path, units in prior_json_index:
            hits = _phrase_match_in_units(units, hint, start, end, margin) if hint else []
            if hits:
                best = min(hits, key=lambda x: abs((float(x["start"]) + float(x["end"])) / 2 - (start + end) / 2))
                prior_json_hits.append({**best, "run_id": run_id, "source": str(path)})
        current_json_hits: list[dict[str, Any]] = []
        for path, units in current_json_index:
            hits = _phrase_match_in_units(units, hint, start, end, margin) if hint else []
            if hits:
                best = min(hits, key=lambda x: abs((float(x["start"]) + float(x["end"])) / 2 - (start + end) / 2))
                current_json_hits.append({**best, "run_id": "CURRENT", "source": str(path)})

        if hint and issue_type == "timing_alignment":
            current_best = min(current_phrase_hits, key=lambda x: abs((float(x["start"]) + float(x["end"])) / 2 - (start + end) / 2)) if current_phrase_hits else None
            current_word = min(current_json_hits, key=lambda x: abs((float(x["start"]) + float(x["end"])) / 2 - (start + end) / 2)) if current_json_hits else None
            # Use distinct historical runs only; multiple output files in one run are not independent votes.
            hist_by_run: dict[str, dict[str, Any]] = {}
            for item in prior_json_hits + prior_srt_hits:
                run_id = item["run_id"]
                old = hist_by_run.get(run_id)
                if old is None or item.get("granularity") == "word_level":
                    hist_by_run[run_id] = item
            hist = list(hist_by_run.values())
            hist_starts = [float(x["start"]) for x in hist]
            hist_ends = [float(x["end"]) for x in hist]
            hist_start_median = statistics.median(hist_starts) if hist_starts else None
            hist_end_median = statistics.median(hist_ends) if hist_ends else None
            hist_mad = statistics.median([abs(x - hist_start_median) for x in hist_starts]) if hist_starts else None
            current_start = float(current_best["start"]) if current_best else (float(current_word["start"]) if current_word else None)
            current_end = float(current_best["end"]) if current_best else (float(current_word["end"]) if current_word else None)
            delta = current_start - hist_start_median if current_start is not None and hist_start_median is not None else None
            srt_vs_word_delta = (float(current_best["start"]) - float(current_word["start"])) if current_best and current_word else None
            precision = current_word.get("granularity", "srt_cue") if current_word else ("srt_cue_only" if current_best else "not_found")
            recommendation = "INSUFFICIENT_TIMED_EVIDENCE"
            if current_best and current_word and current_word.get("granularity") == "word_level" and srt_vs_word_delta is not None and srt_vs_word_delta >= 0.25:
                recommendation = "FINAL_SRT_CUE_LAGS_CURRENT_WORD_TIMING"
                # A standalone phrase cue can safely receive a proposed word-time alignment.
                # The official final.srt is never overwritten; only a review copy is adjusted.
                if norm(current_best["text"]) == norm(hint):
                    cue_idx = next((i for i, c in enumerate(timing_review_srt) if abs(float(c["start"])-float(current_best["start"])) < 0.002 and abs(float(c["end"])-float(current_best["end"])) < 0.002 and norm(c["text"]) == norm(current_best["text"])), None)
                    if cue_idx is not None and float(current_word["end"]) > float(current_word["start"]):
                        timing_review_srt[cue_idx] = {**timing_review_srt[cue_idx],
                                                      "start": float(current_word["start"]),
                                                      "end": float(current_word["end"])}
                        timing_adjustments += 1
                        recommendation = "WORD_TIMING_REVIEW_CANDIDATE_CREATED_NOT_APPLIED_TO_FINAL"
            elif delta is not None and len(hist) >= 2 and hist_mad is not None and hist_mad <= 0.30 and abs(delta) >= 0.25:
                recommendation = "CURRENT_CUE_LATER_THAN_STABLE_HISTORY" if delta > 0 else "CURRENT_CUE_EARLIER_THAN_STABLE_HISTORY"
            timing_rows.append({
                "start": f"{start:.3f}", "end": f"{end:.3f}", "phrase": hint,
                "current_srt_match": " | ".join(x["text"] for x in current_phrase_hits),
                "current_srt_times": " | ".join(f"{x['start']:.3f}-{x['end']:.3f}" for x in current_phrase_hits),
                "current_json_word_match": (f"{current_word['start']:.3f}-{current_word['end']:.3f} ({current_word.get('granularity')})" if current_word else ""),
                "historical_runs_with_timing": str(len(hist)),
                "historical_start_median": f"{hist_start_median:.3f}" if hist_start_median is not None else "",
                "historical_end_median": f"{hist_end_median:.3f}" if hist_end_median is not None else "",
                "historical_start_mad": f"{hist_mad:.3f}" if hist_mad is not None else "",
                "current_minus_history_start_seconds": f"{delta:.3f}" if delta is not None else "",
                "final_srt_start_minus_current_word_start_seconds": f"{srt_vs_word_delta:.3f}" if srt_vs_word_delta is not None else "",
                "timing_precision": precision,
                "recommendation": recommendation,
                "historical_sources": " || ".join(f"{x['run_id']}:{x['source']}" for x in hist),
            })

        if hint and issue_type in {"historical_phrase", "timing_alignment"}:
            present = bool(current_phrase_hits)
            run_ids = sorted({x["run_id"] for x in prior_srt_hits})
            chosen = prior_srt_hits
            if not present and chosen:
                chosen = sorted(chosen, key=lambda x: abs((float(x["start"]) + float(x["end"])) / 2 - (start + end) / 2))
                best = chosen[0]
                recovery_srt.append({"start": float(best["start"]), "end": float(best["end"]),
                                     "text": f"[historical candidate; not verified] {hint}"})
            recovery_rows.append({
                "start": f"{start:.3f}", "end": f"{end:.3f}", "phrase_hint": hint,
                "present_in_current_final": str(present),
                "historical_run_count": str(len(run_ids)), "historical_runs": ";".join(run_ids),
                "historical_candidate_found": str(bool(prior_srt_hits)),
                "status": "PRESENT_CURRENT" if present else ("HISTORICAL_CANDIDATE_AVAILABLE" if prior_srt_hits else "HINT_NOT_FOUND_IN_ARCHIVE"),
            })

        if issue_type in {"missed_speech", "telephone_missed_speech"}:
            current_near = [c for c in current_cues if float(c["end"]) >= start - margin and float(c["start"]) <= end + margin]
            prior_near = []
            for run_id, path, cues in prior_srt_index:
                nearby = [c for c in cues if float(c["end"]) >= start - margin and float(c["start"]) <= end + margin]
                if nearby:
                    prior_near.append((run_id, path.name, " | ".join(c["text"] for c in nearby)))
            missed_target_rows.append({
                "start": f"{start:.3f}", "end": f"{end:.3f}", "tag": target["tag"],
                "current_text_nearby": " | ".join(c["text"] for c in current_near),
                "historical_runs_with_nearby_cues": str(len({x[0] for x in prior_near})),
                "historical_text_examples": " || ".join(f"{a}:{c}:{t}" for a, c, t in prior_near[:8]),
                "status": "CURRENT_HAS_TIMED_TEXT" if current_near else ("HISTORICAL_TEXT_BUT_CURRENT_EMPTY" if prior_near else "NO_TIMED_TEXT_IN_CURRENT_OR_HISTORY"),
            })

    timing_csv = output_root / "V28_TIMING_ALIGNMENT.csv"
    timing_fields = list(timing_rows[0]) if timing_rows else ["start", "end", "phrase", "current_srt_match", "current_srt_times", "current_json_word_match", "historical_runs_with_timing", "historical_start_median", "historical_end_median", "historical_start_mad", "current_minus_history_start_seconds", "final_srt_start_minus_current_word_start_seconds", "timing_precision", "recommendation", "historical_sources"]
    with timing_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=timing_fields); w.writeheader(); w.writerows(timing_rows)

    recovery_csv = output_root / "V28_HISTORICAL_PHRASE_RECOVERY.csv"
    rec_fields = list(recovery_rows[0]) if recovery_rows else ["start", "end", "phrase_hint", "present_in_current_final", "historical_run_count", "historical_runs", "historical_candidate_found", "status"]
    with recovery_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rec_fields); w.writeheader(); w.writerows(recovery_rows)

    missed_csv = output_root / "V28_FOCUS_MISSED_AUDIO_TRACE.csv"
    missed_fields = list(missed_target_rows[0]) if missed_target_rows else ["start", "end", "tag", "current_text_nearby", "historical_runs_with_nearby_cues", "historical_text_examples", "status"]
    with missed_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=missed_fields); w.writeheader(); w.writerows(missed_target_rows)

    recovery_srt_path = output_root / "V28_HISTORICAL_PHRASE_CANDIDATES.srt"
    write_srt(recovery_srt, recovery_srt_path)
    timing_review_path = output_root / "V28_TIMING_REVIEW_CANDIDATE.srt"
    # Only emit a separate SRT when a strict word-level alignment proposal was made.
    if timing_adjustments:
        write_srt(timing_review_srt, timing_review_path)
    else:
        timing_review_path.write_text("", encoding="utf-8-sig")

    lines = [
        "English ASR V2.8 - TIMING / HISTORICAL PHRASE / MISSED AUDIO AUDIT", "=" * 76,
        f"Focus windows loaded: {len(targets)}",
        f"Timing-alignment targets: {len(timing_rows)}",
        f"Historical phrase targets: {len(recovery_rows)}",
        f"Short-missed-speech targets: {len(missed_target_rows)}",
        f"Strict standalone phrase timing proposals: {timing_adjustments}",
        "", "TIMING ALIGNMENT (no timing is changed in final.srt):",
    ]
    if timing_rows:
        for row in timing_rows:
            lines.append(f"{row['start']}-{row['end']} | {row['phrase']} | {row['recommendation']} | delta={row['current_minus_history_start_seconds'] or 'n/a'}s | precision={row['timing_precision']}")
    else:
        lines.append("No timing-specific phrase targets were configured.")
    lines += ["", "HISTORICAL PHRASE RECOVERY:"]
    if recovery_rows:
        for row in recovery_rows:
            lines.append(f"{row['start']}-{row['end']} | {row['phrase_hint']} | {row['status']} | historical runs={row['historical_run_count']}")
    else:
        lines.append("No explicit historical phrase targets were configured.")
    lines += ["", "FOCUS WINDOWS:"]
    for row in missed_target_rows:
        lines.append(f"{row['start']}-{row['end']} | {row['tag']} | {row['status']} | historical runs={row['historical_runs_with_nearby_cues']}")
    lines += ["", "IMPORTANT:",
              "Historical ASR outputs are hypotheses, not verified ground truth.",
              "Current final.srt is never overwritten by this audit.",
              "Timing comparisons are advisory unless a separate strict word-level candidate is created.",
              "No word-level JSON match is not proof that the word was not spoken.",
              "", f"Timing CSV: {timing_csv}", f"Historical phrase CSV: {recovery_csv}",
              f"Missed-audio trace CSV: {missed_csv}", f"Historical phrase candidate SRT: {recovery_srt_path}",
              f"Timing review candidate SRT: {timing_review_path}"]
    report = output_root / "V28_TIMING_AND_RECOVERY_REPORT.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return {
        "status": "completed", "focus_windows": len(targets),
        "timing_targets": len(timing_rows), "phrase_targets": len(recovery_rows),
        "missed_audio_targets": len(missed_target_rows), "timing_adjustments_proposed": timing_adjustments,
        "timing_csv": str(timing_csv), "recovery_csv": str(recovery_csv),
        "missed_audio_csv": str(missed_csv), "recovery_srt": str(recovery_srt_path),
        "timing_review_srt": str(timing_review_path), "summary_txt": str(report),
        "timing_rows": timing_rows, "recovery_rows": recovery_rows,
    }
