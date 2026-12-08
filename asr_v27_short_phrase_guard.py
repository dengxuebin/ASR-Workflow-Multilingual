#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.7 historical short-phrase regression guard.

Scans prior runs of the exact same media for short ASR cues and user-reported
phrase hints inside configured hard-case windows. It compares those historical
hypotheses with the current final subtitle and writes a separate alternative
SRT + CSV/TXT report. It NEVER inserts historical guesses into final.srt.
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.I)
FILLERS = {
    "you know", "i mean", "kind of", "sort of", "you see", "i think",
    "i guess", "well", "actually", "basically", "like", "right",
    "okay", "ok", "so", "just", "really", "maybe", "perhaps",
}


def tokens(text: str) -> list[str]:
    return [x.lower().replace("’", "'") for x in TOKEN_RE.findall(str(text or ""))]


def norm(text: str) -> str:
    return " ".join(tokens(text))


def time_seconds(value: str) -> float:
    value = str(value or "").replace(".", ",")
    hms, ms = value.split(",", 1)
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 3600 + m * 60 + s + int(ms.ljust(3, "0")[:3]) / 1000.0


def fmt_time(value: float) -> str:
    total = max(0, int(round(float(value) * 1000)))
    h, rem = divmod(total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_srt(path: Path | str | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    p = Path(path)
    if not p.is_file():
        return []
    try:
        raw = p.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n")
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        ti = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if ti is None:
            continue
        match = re.search(r"(\d{1,}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,}:\d{2}:\d{2}[,.]\d{1,3})", lines[ti])
        if not match:
            continue
        try:
            start, end = time_seconds(match.group(1)), time_seconds(match.group(2))
        except Exception:
            continue
        text = " ".join(lines[ti + 1:]).strip()
        if text and end > start >= 0:
            rows.append({"start": start, "end": end, "text": text})
    return rows


def write_srt(rows: list[dict[str, Any]], path: Path) -> None:
    clean = [r for r in rows if str(r.get("text", "")).strip() and float(r.get("end", 0)) > float(r.get("start", 0)) >= 0]
    clean.sort(key=lambda r: (float(r["start"]), float(r["end"]), str(r["text"])))
    body = "\n\n".join(
        f"{i}\n{fmt_time(float(row['start']))} --> {fmt_time(float(row['end']))}\n{str(row['text']).strip()}"
        for i, row in enumerate(clean, 1)
    )
    path.write_text(body + ("\n" if body else ""), encoding="utf-8-sig")


def _path_priority(path: Path) -> tuple[int, float, str]:
    name = path.name.lower()
    if "parakeet_en_vad" in name:
        priority = 0
    elif "parakeet_en_no_vad" in name or "no_vad" in name:
        priority = 1
    elif "whisper" in name:
        priority = 2
    elif "rumble" in name:
        priority = 3
    elif name == "final.srt":
        priority = 4
    elif "gapfilled" in name or "alternate" in name or "candidate" in name:
        priority = 5
    else:
        priority = 6
    try:
        mtime = -path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return priority, mtime, str(path).lower()


def find_prior_english_srts(
    output_parent: Path,
    current_run_dir: Path,
    media_path: Path,
    media_duration: float,
    *,
    max_runs: int = 50,
    max_files_per_run: int = 60,
) -> list[dict[str, Any]]:
    """Return all plausible English SRT candidates for exact same source media."""
    wanted = os.path.normcase(str(media_path.expanduser().resolve()))
    found_runs: list[tuple[float, Path]] = []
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
            source = os.path.normcase(str(Path(data.get("media", "")).expanduser().resolve()))
            duration = float((data.get("media_info") or {}).get("duration_seconds", -1))
        except Exception:
            continue
        if source != wanted or duration < 0 or abs(duration - float(media_duration)) > 2.0:
            continue
        found_runs.append((run_dir.stat().st_mtime, run_dir))
    found_runs.sort(key=lambda x: x[0], reverse=True)

    results: list[dict[str, Any]] = []
    for _, run_dir in found_runs[:max_runs]:
        paths = []
        for path in run_dir.rglob("*.srt"):
            name = path.name.lower()
            full = str(path).lower()
            if any(tag in name or tag in full for tag in ("translation_zh", "_zh.srt", "chinese", "translated")):
                continue
            # Focus-batch SRTs use concatenated local time until *_mapped.srt
            # is produced; never mistake those relative timestamps for source time.
            if "_focus_" in name and "mapped" not in name:
                continue
            # Do not recursively treat a previous V2.7 review export as a new
            # ASR observation; that would amplify the same historical hypothesis.
            if name.startswith((
                "v27_historical_short_phrase_candidates",
                "v28_historical_phrase_candidates",
                "v28_timing_review_candidate",
                "v29_historical_phrase_recovery_candidate",
                "v29_subtitle_integrity_candidate",
            )):
                # Generated review exports are not fresh ASR observations and
                # must not recursively reinforce themselves on later runs.
                continue
            if path.stat().st_size <= 0:
                continue
            paths.append(path)
        paths.sort(key=_path_priority)
        for path in paths[:max_files_per_run]:
            results.append({"run_id": run_dir.name, "path": path})
    return results


def load_phrase_targets(csv_path: Path, media_name: str, duration: float) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    if not csv_path.is_file():
        return targets
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            expected = (row.get("media_name") or "").strip()
            if expected not in {"*", media_name} and expected.lower() != media_name.lower():
                continue
            try:
                start, end = float(row.get("start_seconds") or 0), float(row.get("end_seconds") or 0)
                padding = float(row.get("padding_seconds") or 3.0)
            except (TypeError, ValueError):
                continue
            if end > start >= 0 and start < duration:
                targets.append({
                    "start": max(0.0, start), "end": min(duration, end),
                    "padding_seconds": min(10.0, max(0.0, padding)),
                    "tag": row.get("tag", "focus"),
                    "reported_hint": (row.get("reported_hint") or "").strip(),
                })
    return targets


def _in_window(cue: dict[str, Any], target: dict[str, Any], extra: float = 0.75) -> bool:
    left = max(0.0, float(target["start"]) - float(target.get("padding_seconds", 3.0)) - extra)
    right = float(target["end"]) + float(target.get("padding_seconds", 3.0)) + extra
    return float(cue["end"]) >= left and float(cue["start"]) <= right


def _contains_sequence(haystack: list[str], needle: list[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    return any(haystack[i:i + width] == needle for i in range(len(haystack) - width + 1))


def _distance_to_target(cue: dict[str, Any], target: dict[str, Any]) -> float:
    if float(cue["end"]) < float(target["start"]):
        return float(target["start"]) - float(cue["end"])
    if float(cue["start"]) > float(target["end"]):
        return float(cue["start"]) - float(target["end"])
    return 0.0


def audit_historical_short_phrases(
    *,
    output_root: Path,
    output_parent: Path,
    current_run_dir: Path,
    media_path: Path,
    media_duration: float,
    focus_csv: Path,
    current_final_srt: Path | None,
) -> dict[str, Any]:
    """Report historical short phrases absent from current final in target windows.

    Sources are previous English SRTs (not translations). A candidate is kept as
    historical evidence only; it is never inserted into the selected final SRT.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    targets = load_phrase_targets(focus_csv, media_path.name, media_duration)
    history = find_prior_english_srts(output_parent, current_run_dir, media_path, media_duration)
    current = parse_srt(current_final_srt)

    raw: list[dict[str, Any]] = []
    hint_rows: list[dict[str, Any]] = []
    for target in targets:
        hint = target.get("reported_hint", "")
        hint_tokens = tokens(hint.replace("?", "")) if hint else []
        matched_hint_source = False
        for source in history:
            cues = parse_srt(source["path"])
            for cue in cues:
                if not _in_window(cue, target):
                    continue
                cue_tokens = tokens(cue["text"])
                if not cue_tokens:
                    continue
                normalized = " ".join(cue_tokens)
                # Keep short timed phrases, and also find user-reported fillers
                # embedded inside longer historical subtitle cues.
                candidate_texts: list[str] = []
                if len(cue_tokens) <= 5 and float(cue["end"]) - float(cue["start"]) <= 6.5:
                    candidate_texts.append(cue["text"])
                for filler in FILLERS:
                    f_tokens = tokens(filler)
                    if _contains_sequence(cue_tokens, f_tokens):
                        candidate_texts.append(filler)
                if hint_tokens and _contains_sequence(cue_tokens, hint_tokens):
                    candidate_texts.append(" ".join(hint_tokens))
                    matched_hint_source = True
                # If the reported hint is approximate (e.g. 'dark?'), permit a
                # close one-token match but record the candidate's actual text.
                if hint_tokens and len(hint_tokens) == 1:
                    for token in cue_tokens:
                        if SequenceMatcher(None, token, hint_tokens[0]).ratio() >= 0.80:
                            candidate_texts.append(token)
                            matched_hint_source = True
                for candidate_text in candidate_texts:
                    c_norm = norm(candidate_text)
                    if not c_norm:
                        continue
                    raw.append({
                        "start": float(cue["start"]), "end": float(cue["end"]),
                        "text": candidate_text, "normalized": c_norm,
                        "run_id": source["run_id"], "source_file": str(source["path"]),
                        "target_start": float(target["start"]), "target_end": float(target["end"]),
                        "target_tag": str(target.get("tag", "focus")),
                        "reported_hint": hint,
                    })
        if hint:
            hint_rows.append({
                "start": float(target["start"]), "end": float(target["end"]),
                "text": hint, "normalized": norm(hint.replace("?", "")),
                "run_id": "", "source_file": "", "target_start": float(target["start"]),
                "target_end": float(target["end"]), "target_tag": str(target.get("tag", "focus")),
                "reported_hint": hint, "hint_found_in_history": matched_hint_source,
            })

    # Deduplicate the same text/time across several SRT artefacts in one run,
    # while keeping every source path and every distinct run for auditability.
    grouped: list[dict[str, Any]] = []
    for item in sorted(raw, key=lambda x: (x["start"], x["end"], x["normalized"], x["run_id"], x["source_file"])):
        found = None
        for old in reversed(grouped[-25:]):
            temporal_overlap = max(0.0, min(item["end"], old["end"]) - max(item["start"], old["start"]))
            shorter = max(0.001, min(item["end"] - item["start"], old["end"] - old["start"]))
            if item["normalized"] == old["normalized"] and temporal_overlap / shorter >= 0.40:
                found = old
                break
        if found is None:
            grouped.append({**item, "run_ids": {item["run_id"]}, "source_files": {item["source_file"]}})
        else:
            found["run_ids"].add(item["run_id"])
            found["source_files"].add(item["source_file"])
            found["start"] = min(found["start"], item["start"])
            found["end"] = max(found["end"], item["end"])

    # Add the user's phrase hints as audit targets, but never imply the guessed
    # text is confirmed if no prior SRT contains it.
    candidates = list(grouped)
    for hint in hint_rows:
        same = next((x for x in candidates if x["normalized"] == hint["normalized"] and
                     max(0.0, min(x["end"], hint["end"]) - max(x["start"], hint["start"])) > 0), None)
        if same:
            same["reported_hint"] = hint["reported_hint"]
            same["hint_found_in_history"] = hint.get("hint_found_in_history", False)
        else:
            candidates.append({**hint, "run_ids": set(), "source_files": set(),
                               "hint_found_in_history": hint.get("hint_found_in_history", False)})

    rows: list[dict[str, str]] = []
    missing_srt: list[dict[str, Any]] = []
    for item in sorted(candidates, key=lambda x: (float(x["start"]), float(x["end"]), str(x["normalized"]))):
        phrase_tokens = tokens(item["text"])
        current_near = [c for c in current if float(c["end"]) >= float(item["start"]) - 1.25 and
                        float(c["start"]) <= float(item["end"]) + 1.25]
        current_tokens = tokens(" ".join(c["text"] for c in sorted(current_near, key=lambda x: x["start"])))
        present = _contains_sequence(current_tokens, phrase_tokens)
        if present:
            status = "PRESENT_IN_CURRENT_FINAL"
        elif item.get("run_ids"):
            status = "HISTORICAL_CANDIDATE_MISSING_NOW"
        elif item.get("reported_hint"):
            status = "USER_REPORTED_HINT_NOT_FOUND_IN_ARCHIVE"
        else:
            status = "UNCLASSIFIED"
        run_ids = sorted(item.get("run_ids", set()))
        source_files = sorted(item.get("source_files", set()))
        rows.append({
            "start": f"{float(item['start']):.3f}", "end": f"{float(item['end']):.3f}",
            "candidate_phrase": str(item["text"]), "status": status,
            "historical_run_count": str(len(run_ids)), "historical_runs": ";".join(run_ids),
            "reported_hint": str(item.get("reported_hint", "")),
            "hint_found_in_history": str(bool(item.get("hint_found_in_history", bool(run_ids)))),
            "current_nearby_text": " | ".join(c["text"] for c in current_near),
            "source_files": " || ".join(source_files),
        })
        if not present and run_ids:
            missing_srt.append({"start": float(item["start"]), "end": float(item["end"]),
                                "text": str(item["text"]), "source": "historical_candidate_not_current"})

    csv_path = output_root / "V27_SHORT_PHRASE_REGRESSION.csv"
    fields = ["start", "end", "candidate_phrase", "status", "historical_run_count", "historical_runs",
              "reported_hint", "hint_found_in_history", "current_nearby_text", "source_files"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    srt_path = output_root / "V27_HISTORICAL_SHORT_PHRASE_CANDIDATES.srt"
    write_srt(missing_srt, srt_path)

    missing_rows = [r for r in rows if r["status"] == "HISTORICAL_CANDIDATE_MISSING_NOW"]
    hint_missing = [r for r in rows if r["status"] == "USER_REPORTED_HINT_NOT_FOUND_IN_ARCHIVE"]
    lines = [
        "English ASR V2.7 - HISTORICAL SHORT-PHRASE REGRESSION GUARD", "=" * 72,
        f"Historical prior SRT files scanned: {len(history)}",
        f"Historical short phrase candidates: {len(rows)}",
        f"Historical candidates missing from current final: {len(missing_rows)}",
        f"User-reported hints not found in prior SRT archives: {len(hint_missing)}",
        "", "IMPORTANT: Historical captions are ASR hypotheses, not verified ground truth.",
        "This guard does not insert historical phrases into final.srt; it preserves them in a separate review SRT and CSV.",
        "A phrase shown as missing may be an earlier ASR error. Check the audio before treating it as correct.",
        "", "ITEMS TO CHECK:",
    ]
    if rows:
        for i, row in enumerate(rows, 1):
            lines.append(f"{i}. {row['start']} - {row['end']} | {row['candidate_phrase']} | {row['status']} | prior runs={row['historical_run_count']}")
    else:
        lines.append("No historical short-phrase candidates fell inside configured regression windows.")
    lines += ["", f"CSV: {csv_path}", f"Historical alternative SRT: {srt_path}"]
    summary_path = output_root / "V27_SHORT_PHRASE_REGRESSION.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return {
        "status": "completed", "prior_srt_files_scanned": len(history),
        "candidate_rows": len(rows), "missing_historical_candidates": len(missing_rows),
        "unfound_user_hints": len(hint_missing), "csv": str(csv_path),
        "alternate_srt": str(srt_path), "summary": str(summary_path),
        "rows": rows,
    }
