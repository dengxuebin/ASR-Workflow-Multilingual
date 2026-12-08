#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.10 evidence-gated subtitle repair finalizer.

Creates a separate final_repaired.srt by applying only V2.9 duplicate/early-end
candidate edits and strict V2.8 word-time alignment edits. Historical phrases
(e.g. PS5) remain in a separate candidate SRT; they are never inserted without
current-audio evidence. The original final.srt is never modified.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from asr_v27_short_phrase_guard import fmt_time, norm, parse_srt, tokens, write_srt

HIST_PREFIX_RE = re.compile(r"^\[historical candidate[^]]*\]\s*", re.I)


def _read_focus_rows(path: Path | None, media_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path or not path.is_file():
        return rows
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                name = str(row.get("media_name") or "").strip()
                if name not in {"", "*", media_name} and name.lower() != media_name.lower():
                    continue
                try:
                    start = float(row.get("start_seconds") or 0)
                    end = float(row.get("end_seconds") or 0)
                    padding = float(row.get("padding_seconds") or 2.0)
                except (TypeError, ValueError):
                    continue
                if not (0 <= start < end):
                    continue
                rows.append({
                    "start": start, "end": end, "padding": max(0.0, min(12.0, padding)),
                    "hint": str(row.get("reported_hint") or "").strip(),
                    "issue_type": str(row.get("issue_type") or ""),
                    "tag": str(row.get("tag") or ""),
                })
    except OSError:
        return []
    return rows


def _near(cue: dict[str, Any], row: dict[str, Any], extra: float = 3.0) -> bool:
    left = max(0.0, float(row["start"]) - float(row["padding"]) - extra)
    right = float(row["end"]) + float(row["padding"]) + extra
    return float(cue["end"]) >= left and float(cue["start"]) <= right


def _strip_hist_prefix(text: str) -> str:
    return HIST_PREFIX_RE.sub("", str(text or "")).strip()


def _merge_history_srt(paths: list[Path], out_path: Path) -> int:
    items: list[dict[str, Any]] = []
    for path in paths:
        for cue in parse_srt(path):
            phrase = _strip_hist_prefix(cue["text"])
            key = norm(phrase)
            if not key:
                continue
            duplicate = next((x for x in items
                              if norm(_strip_hist_prefix(x["text"])) == key
                              and abs(float(x["start"]) - float(cue["start"])) <= 1.25), None)
            if duplicate:
                duplicate["start"] = min(float(duplicate["start"]), float(cue["start"]))
                duplicate["end"] = max(float(duplicate["end"]), float(cue["end"]))
            else:
                items.append({"start": float(cue["start"]), "end": float(cue["end"]),
                              "text": f"[historical candidate; unverified] {phrase}"})
    items.sort(key=lambda x: (x["start"], x["end"]))
    write_srt(items, out_path)
    return len(items)


def _find_exact_phrase(cues: list[dict[str, Any]], phrase: str,
                       target: dict[str, Any]) -> list[int]:
    key = norm(phrase)
    if not key:
        return []
    return [i for i, cue in enumerate(cues)
            if norm(cue.get("text", "")) == key and _near(cue, target)]


def run_v210_finalize_repair(*, output_root: Path, media_path: Path, media_duration: float,
                              current_final_srt: Path | None, focus_csv: Path,
                              v28_summary: dict[str, Any] | None,
                              v29_summary: dict[str, Any] | None,
                              v27_summary: dict[str, Any] | None) -> dict[str, Any]:
    """Apply evidence-backed candidate edits into a separate repair SRT."""
    output_root.mkdir(parents=True, exist_ok=True)
    original = parse_srt(current_final_srt)
    repaired = [dict(x) for x in original]
    change_rows: list[dict[str, str]] = []
    v29_summary = v29_summary or {}
    v28_summary = v28_summary or {}
    v27_summary = v27_summary or {}

    # 1) Apply V2.9's full-SRT candidate only when it actually differs from the
    # current final. V2.9 itself creates this candidate only for structural edits
    # backed by current-run word/segment timing evidence.
    v29_path = Path(str(v29_summary.get("candidate_srt") or ""))
    v29_candidate = parse_srt(v29_path) if v29_path.is_file() else []
    v29_applied = False
    if original and v29_candidate:
        same = len(original) == len(v29_candidate) and all(
            norm(a.get("text", "")) == norm(b.get("text", ""))
            and abs(float(a["start"]) - float(b["start"])) < 0.002
            and abs(float(a["end"]) - float(b["end"])) < 0.002
            for a, b in zip(original, v29_candidate)
        )
        if not same:
            # Candidate originates from the current final SRT and is validated
            # by the V2.9 guard; keep it isolated from the original file.
            repaired = [dict(x) for x in v29_candidate]
            v29_applied = True
            change_rows.append({
                "action": "APPLIED_V29_EVIDENCE_GATED_INTEGRITY_CANDIDATE",
                "source": str(v29_path), "detail": "Applied V2.9 duplicate/early-end candidate to separate repaired SRT",
            })

    # 2) Apply strict word-time alignment proposal for explicit timing targets.
    # Match a standalone exact phrase in both the original/candidate cues. Require
    # exactly one matching cue in each file and bounded timing changes.
    timing_path = Path(str(v28_summary.get("timing_review_srt") or ""))
    timing_cues = parse_srt(timing_path) if timing_path.is_file() else []
    timing_applied = 0
    focus_rows = _read_focus_rows(focus_csv, media_path.name)
    for target in focus_rows:
        if target["issue_type"] != "timing_alignment" or not target["hint"]:
            continue
        base_idx = _find_exact_phrase(original, target["hint"], target)
        candidate_idx = _find_exact_phrase(timing_cues, target["hint"], target)
        repaired_idx = _find_exact_phrase(repaired, target["hint"], target)
        if len(base_idx) != 1 or len(candidate_idx) != 1 or len(repaired_idx) != 1:
            continue
        timed = timing_cues[candidate_idx[0]]
        old = repaired[repaired_idx[0]]
        new_start, new_end = float(timed["start"]), float(timed["end"])
        old_start, old_end = float(old["start"]), float(old["end"])
        duration = new_end - new_start
        if not (0.10 <= duration <= 4.0 and 0 <= new_start < new_end <= media_duration):
            continue
        if max(abs(new_start - old_start), abs(new_end - old_end)) > 4.0:
            continue
        # Do not move into a clear neighbouring cue. The original phrase remains
        # unchanged; only its timing is adopted from strict V2.8 word-level JSON.
        idx = repaired_idx[0]
        prev_end = float(repaired[idx-1]["end"]) if idx > 0 else 0.0
        next_start = float(repaired[idx+1]["start"]) if idx + 1 < len(repaired) else media_duration
        if new_start < prev_end - 0.35 or new_end > next_start + 0.35:
            continue
        if abs(new_start - old_start) >= 0.15 or abs(new_end - old_end) >= 0.15:
            repaired[idx]["start"] = new_start
            repaired[idx]["end"] = new_end
            timing_applied += 1
            change_rows.append({
                "action": "APPLIED_STRICT_WORD_LEVEL_TIMING",
                "source": str(timing_path),
                "detail": f"{target['hint']}: {old_start:.3f}-{old_end:.3f} -> {new_start:.3f}-{new_end:.3f}",
            })

    # 3) Validate repaired SRT structure and write a separate final.
    repaired = [x for x in repaired if str(x.get("text", "")).strip()
                and 0 <= float(x["start"]) < float(x["end"]) <= media_duration + 0.5]
    repaired.sort(key=lambda x: (float(x["start"]), float(x["end"])))
    repaired_path = output_root / "final_repaired.srt"
    write_srt(repaired, repaired_path)

    # 4) Gather historical candidate SRTs (including user-reported PS5 target).
    historical_paths: list[Path] = []
    for key in ("alternate_srt", "recovery_srt", "history_srt"):
        value = v27_summary.get(key) if key == "alternate_srt" else (v28_summary.get(key) if key == "recovery_srt" else v29_summary.get(key))
        if value:
            path = Path(str(value))
            if path.is_file():
                historical_paths.append(path)
    historical_path = output_root / "V210_HISTORICAL_RECOVERY_CANDIDATES.srt"
    historical_count = _merge_history_srt(historical_paths, historical_path)

    # Extract explicit PS5 status from V2.9 historical report rows.
    ps5_status = "NOT_CONFIGURED"
    for row in v29_summary.get("recovery_rows", []):
        if norm(row.get("phrase", "")) == "ps5":
            ps5_status = str(row.get("status", "UNKNOWN"))
            break

    changes_csv = output_root / "V210_REPAIR_CHANGELOG.csv"
    fields = ["action", "source", "detail"]
    with changes_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(change_rows)

    report_lines = [
        "English ASR V2.10 - AUTOMATIC SUBTITLE REPAIR", "=" * 72,
        f"Original final SRT: {current_final_srt or 'not available'}",
        f"Repaired SRT: {repaired_path}",
        f"Original cues: {len(original)}", f"Repaired cues: {len(repaired)}",
        f"V2.9 integrity candidate applied: {v29_applied}",
        f"Strict word-level timing adjustments applied: {timing_applied}",
        f"Historical candidate cues retained separately: {historical_count}",
        f"PS5 historical target status: {ps5_status}",
        "", "REPAIR ACTIONS:",
    ]
    if change_rows:
        for row in change_rows:
            report_lines.append(f"{row['action']} | {row['detail']} | {row['source']}")
    else:
        report_lines.append("No automatic edit met the strict evidence threshold; repaired SRT is an unchanged copy of the original.")
    report_lines += [
        "", "HISTORICAL CANDIDATES:",
        "Historical ASR text is an unverified hypothesis. It is not inserted into final_repaired.srt without current-run audio/ASR timing evidence.",
        "PS5 is checked against prior run SRT files in the configured 00:02:32-00:02:33 window.",
        "The original final.srt is never overwritten.",
        "", f"Historical candidates: {historical_path}", f"Repair changelog: {changes_csv}",
    ]
    report_path = output_root / "V210_AUTOMATIC_REPAIR_REPORT.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8-sig")

    return {
        "status": "completed", "repaired_srt": str(repaired_path),
        "report_txt": str(report_path), "changes_csv": str(changes_csv),
        "historical_srt": str(historical_path), "historical_candidate_count": historical_count,
        "v29_candidate_applied": v29_applied, "timing_adjustments_applied": timing_applied,
        "ps5_status": ps5_status, "change_count": len(change_rows),
    }
