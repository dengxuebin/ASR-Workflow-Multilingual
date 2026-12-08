#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.6 pipeline-stage diagnostics for focused ASR intervals.

This module does not claim to detect speech directly from waveform audio. It
traces whether a timed text candidate appears in one of the ASR SRT outputs,
then whether it survives focus-time mapping, pre-QA candidate selection, and
QA/final output. Empty model output is labelled as 'no timed cue generated',
not proof of silence.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def _time_seconds(value: str) -> float:
    value = str(value or "").replace(".", ",")
    try:
        hms, ms = value.split(",", 1)
        h, m, s = (int(x) for x in hms.split(":"))
        return h * 3600 + m * 60 + s + int(ms.ljust(3, "0")[:3]) / 1000.0
    except Exception:
        return 0.0


def read_srt(path: Path | str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    p = Path(path)
    if not p.is_file():
        return []
    try:
        raw = p.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []
    cues: list[dict[str, Any]] = []
    for block in re.split(r"\r?\n\s*\r?\n", raw.strip()):
        lines = [x.strip() for x in block.splitlines() if x.strip()]
        line_idx = next((i for i, x in enumerate(lines) if "-->" in x), None)
        if line_idx is None:
            continue
        m = re.search(r"(\d{2,}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{2,}:\d{2}:\d{2}[,.]\d{1,3})", lines[line_idx])
        if not m:
            continue
        text = " ".join(lines[line_idx + 1:]).strip()
        if not text:
            continue
        start, end = _time_seconds(m.group(1)), _time_seconds(m.group(2))
        if end > start >= 0:
            cues.append({"start": start, "end": end, "text": text})
    return cues


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:['’][a-z0-9]+)?", str(text or "").lower())


def _norm(text: str) -> str:
    return " ".join(_tokens(text))


def _window_cues(cues: list[dict[str, Any]], start: float, end: float, margin: float) -> list[dict[str, Any]]:
    lo, hi = max(0.0, start - margin), end + margin
    return [c for c in cues if float(c["end"]) >= lo and float(c["start"]) <= hi]


def _join_text(cues: list[dict[str, Any]]) -> str:
    ordered = sorted(cues, key=lambda x: (float(x["start"]), float(x["end"])))
    parts: list[str] = []
    for cue in ordered:
        value = str(cue.get("text", "")).strip()
        if value and (not parts or _norm(value) != _norm(parts[-1])):
            parts.append(value)
    return " | ".join(parts)


def _represented(candidate: str, target: str) -> bool:
    a, b = _tokens(candidate), _tokens(target)
    if not a or not b:
        return False
    # Strict multiset containment is deliberate: if a candidate contains an
    # extra short word (e.g. "really") that QA/final lacks, the diagnostic must
    # report it rather than hide it behind a high sentence-level similarity.
    return not (Counter(a) - Counter(b))


def _missing_words(candidate: str, final_text: str) -> str:
    missing = Counter(_tokens(candidate)) - Counter(_tokens(final_text))
    return " ".join(word for word, count in missing.items() for _ in range(count))


def _inspect_mapping_pass(mode: str, info: dict[str, Any]) -> list[dict[str, str]]:
    """Trace local focus SRT cues that could not be mapped to source time."""
    rows: list[dict[str, str]] = []
    mapping = info.get("mapped_source_ranges") or []
    if not isinstance(mapping, list) or not mapping:
        return rows
    for model_key in ("parakeet", "whisper"):
        local_path = info.get(f"{model_key}_local_srt")
        mapped_path = info.get(f"{model_key}_mapped_srt")
        if not local_path:
            continue
        local_cues = read_srt(local_path)
        mapped_cues = read_srt(mapped_path)
        unmapped: list[dict[str, Any]] = []
        for cue in local_cues:
            hits = []
            for item in mapping:
                try:
                    batch_start = float(item["batch_start"])
                    batch_end = batch_start + float(item["clip_duration"])
                except (KeyError, TypeError, ValueError):
                    continue
                start = max(float(cue["start"]), batch_start)
                end = min(float(cue["end"]), batch_end)
                if end - start >= 0.10:
                    hits.append((item, start, end))
            if len(hits) != 1:
                reason = "crossed_synthetic_gap_or_unmatched_batch_time" if hits else "outside_extracted_clip_map"
                unmapped.append({"text": cue["text"], "reason": reason,
                                 "local_start": f"{cue['start']:.3f}", "local_end": f"{cue['end']:.3f}"})
        rows.append({
            "mode": mode,
            "model": model_key,
            "local_srt": str(local_path),
            "mapped_srt": str(mapped_path or ""),
            "local_cues": str(len(local_cues)),
            "mapped_cues": str(len(mapped_cues)),
            "unmapped_cues": str(len(unmapped)),
            "unmapped_details": " || ".join(f"{x['local_start']}-{x['local_end']} {x['reason']}: {x['text']}" for x in unmapped),
        })
    return rows


def run_pipeline_diagnostics(
    *,
    output_root: Path,
    focus_status: dict[str, Any] | None,
    primary_srt: Path | None,
    rescue_candidates: Iterable[tuple[str, Path]],
    qa_input_srt: Path | None,
    rumble_srt: Path | None,
    final_srt: Path | None,
    prior_srt_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    output_root = Path(output_root)
    focus_status = focus_status or {}
    merged_ranges = focus_status.get("ranges") or []
    raw_targets: list[dict[str, Any]] = []
    for merged in merged_ranges:
        source_ranges = merged.get("source_ranges") or []
        if source_ranges:
            for source in source_ranges:
                raw_targets.append({
                    "start": float(source.get("start", merged.get("start", 0))),
                    "end": float(source.get("end", merged.get("end", 0))),
                    "tag": str(source.get("tag", merged.get("tag", "focus"))),
                    "padding_seconds": float(source.get("padding_seconds", merged.get("padding_seconds", 1.5))),
                })
        else:
            raw_targets.append({
                "start": float(merged.get("start", 0)), "end": float(merged.get("end", 0)),
                "tag": str(merged.get("tag", "focus")),
                "padding_seconds": float(merged.get("padding_seconds", 1.5)),
            })
    # Keep exact target markers distinct. If duplicates exist, retain each label
    # but avoid duplicate rows for identical time/tag combinations.
    unique_targets: dict[tuple[float, float], dict[str, Any]] = {}
    for item in raw_targets:
        key = (round(item["start"], 3), round(item["end"], 3))
        if key not in unique_targets:
            unique_targets[key] = dict(item)
        else:
            current = unique_targets[key]
            current["padding_seconds"] = max(current["padding_seconds"], item["padding_seconds"])
            tags = [x for x in str(current["tag"]).split("|") if x]
            if item["tag"] not in tags:
                tags.append(item["tag"])
            current["tag"] = "|".join(tags)
    targets = sorted(unique_targets.values(), key=lambda x: (x["start"], x["end"], x["tag"]))

    source_paths: list[tuple[str, Path]] = []
    if primary_srt:
        source_paths.append(("parakeet_vad_primary", Path(primary_srt)))
    for label, path in rescue_candidates:
        if path:
            source_paths.append((str(label), Path(path)))
    if rumble_srt:
        source_paths.append(("rumble_timestamped", Path(rumble_srt)))
    # Deduplicate by label + normalized path while preserving source labels.
    parsed_sources: list[tuple[str, Path, list[dict[str, Any]]]] = []
    seen: set[tuple[str, str]] = set()
    for label, path in source_paths:
        key = (label, str(path).lower())
        if key in seen:
            continue
        seen.add(key)
        cues = read_srt(path)
        if cues:
            parsed_sources.append((label, path, cues))

    qa_cues = read_srt(qa_input_srt)
    final_cues = read_srt(final_srt)
    prior_sources: list[tuple[str, list[dict[str, Any]]]] = []
    for path in prior_srt_paths:
        cues = read_srt(path)
        if cues:
            prior_sources.append((Path(path).name, cues))

    focus_rows: list[dict[str, str]] = []
    for idx, target in enumerate(targets, 1):
        start, end = target["start"], target["end"]
        margin = max(1.5, min(6.0, target.get("padding_seconds", 1.5)))
        all_texts: list[tuple[str, str]] = []
        source_hit_labels: list[str] = []
        for label, path, cues in parsed_sources:
            near = _window_cues(cues, start, end, margin)
            text = _join_text(near)
            if text:
                all_texts.append((label, text))
                source_hit_labels.append(label)
        qa_text = _join_text(_window_cues(qa_cues, start, end, margin))
        final_text = _join_text(_window_cues(final_cues, start, end, margin))
        prior_text_parts = []
        for label, cues in prior_sources:
            text = _join_text(_window_cues(cues, start, end, margin))
            if text:
                prior_text_parts.append(f"{label}: {text}")

        missing_by_source: list[str] = []
        candidate_not_in_qa: list[str] = []
        for label, text in all_texts:
            if final_text and not _represented(text, final_text):
                missing = _missing_words(text, final_text)
                missing_by_source.append(f"{label}: {missing or 'phrase_conflict'}")
            if qa_text and not _represented(text, qa_text):
                candidate_not_in_qa.append(label)
            elif not qa_text:
                candidate_not_in_qa.append(label)

        qa_not_final = bool(qa_text and not final_text)
        if not all_texts:
            status = "NO_MODEL_TIMED_CUE"
            interpretation = "所检查的 ASR SRT 来源均没有在此时间窗生成时间戳字幕；这不等于音频中没有人声。"
        elif candidate_not_in_qa:
            status = "CANDIDATE_NOT_IN_QA_INPUT"
            interpretation = "至少一个模型/音频路径生成了候选，但 QA 输入中未能找到对应文本；问题可能发生在候选筛选或合并之前。"
        elif qa_not_final or (missing_by_source and qa_text and final_text and _represented(qa_text, final_text) is False):
            status = "QA_OR_FINAL_STAGE_DIFFERENCE"
            interpretation = "候选已进入 QA 输入，但最终字幕与 QA 输入存在差异；请检查 QA/二次修复阶段。"
        elif missing_by_source:
            status = "MODEL_TEXT_DIFFERS_FROM_FINAL"
            interpretation = "模型候选与最终字幕存在词语差异；候选被保留在独立证据中，不能仅凭此判断谁正确。"
        else:
            status = "CANDIDATES_REPRESENTED_IN_FINAL"
            interpretation = "当前检查到的模型候选大体能在最终字幕中找到；仍不能保证没有所有模型共同漏听的语音。"

        focus_rows.append({
            "target_id": str(idx),
            "start": f"{start:.3f}", "end": f"{end:.3f}", "tag": target["tag"],
            "context_margin_seconds": f"{margin:.2f}",
            "status": status,
            "sources_with_timed_cues": ";".join(source_hit_labels),
            "candidate_text_by_source": " || ".join(f"{label}: {text}" for label, text in all_texts),
            "qa_input_text": qa_text,
            "final_text": final_text,
            "candidate_words_not_in_final": " || ".join(missing_by_source),
            "candidate_sources_not_represented_in_qa": ";".join(candidate_not_in_qa),
            "prior_run_text": " || ".join(prior_text_parts),
            "interpretation": interpretation,
        })

    mapping_rows: list[dict[str, str]] = []
    for mode, info in (focus_status.get("passes") or {}).items():
        if isinstance(info, dict):
            mapping_rows.extend(_inspect_mapping_pass(str(mode), info))

    focus_csv = output_root / "V26_FOCUS_DIAGNOSTICS.csv"
    focus_fields = list(focus_rows[0].keys()) if focus_rows else [
        "target_id", "start", "end", "tag", "context_margin_seconds", "status",
        "sources_with_timed_cues", "candidate_text_by_source", "qa_input_text", "final_text",
        "candidate_words_not_in_final", "candidate_sources_not_represented_in_qa", "prior_run_text", "interpretation"
    ]
    with focus_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=focus_fields)
        writer.writeheader()
        writer.writerows(focus_rows)

    map_csv = output_root / "V26_MAPPING_STAGE_DIAGNOSTICS.csv"
    map_fields = ["mode", "model", "local_srt", "mapped_srt", "local_cues", "mapped_cues", "unmapped_cues", "unmapped_details"]
    with map_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=map_fields)
        writer.writeheader()
        writer.writerows(mapping_rows)

    no_cue = sum(1 for x in focus_rows if x["status"] == "NO_MODEL_TIMED_CUE")
    preqa = sum(1 for x in focus_rows if x["status"] == "CANDIDATE_NOT_IN_QA_INPUT")
    stage_diff = sum(1 for x in focus_rows if x["status"] == "QA_OR_FINAL_STAGE_DIFFERENCE")
    diff = sum(1 for x in focus_rows if x["status"] == "MODEL_TEXT_DIFFERS_FROM_FINAL")
    represented = sum(1 for x in focus_rows if x["status"] == "CANDIDATES_REPRESENTED_IN_FINAL")
    unmapped_total = sum(int(x.get("unmapped_cues", 0) or 0) for x in mapping_rows)
    report = output_root / "V26_PIPELINE_DIAGNOSTICS.txt"
    lines = [
        "English ASR Workflow V2.6 - PIPELINE-STAGE DIAGNOSTICS",
        "=" * 72,
        "Purpose: identify where text was first absent or disappeared in the ASR pipeline.",
        "Important: no timed SRT cue is NOT proof that speech is absent in the audio.",
        "Model agreement is not ground truth; these reports trace generated candidates only.",
        "",
        f"Focus targets: {len(focus_rows)}",
        f"No model timed cue: {no_cue}",
        f"Candidate not represented in QA input: {preqa}",
        f"QA/final stage difference: {stage_diff}",
        f"Model text differs from final: {diff}",
        f"Candidates represented in final: {represented}",
        f"Focus SRT cues not mapped to original time: {unmapped_total}",
        "",
        "PER-INTERVAL TRACE:",
    ]
    for row in focus_rows:
        lines += [
            f"{row['start']} - {row['end']} | {row['tag']} | {row['status']}",
            f"  Sources: {row['sources_with_timed_cues'] or '(no timed cue found)'}",
            f"  Candidate: {row['candidate_text_by_source'] or '(none)'}",
            f"  QA input: {row['qa_input_text'] or '(none)'}",
            f"  Final: {row['final_text'] or '(none)'}",
            f"  Missing candidate words: {row['candidate_words_not_in_final'] or '(none detected)'}",
            f"  Diagnosis: {row['interpretation']}",
            "",
        ]
    lines += ["FOCUS TIME-MAPPING TRACE:"]
    if mapping_rows:
        for row in mapping_rows:
            lines.append(
                f"{row['mode']} / {row['model']}: local={row['local_cues']}, mapped={row['mapped_cues']}, "
                f"unmapped={row['unmapped_cues']}"
            )
            if row["unmapped_details"]:
                lines.append(f"  {row['unmapped_details']}")
    else:
        lines.append("No per-focus local/mapped SRT trace was available.")
    lines += ["", f"Focus detail CSV: {focus_csv}", f"Mapping detail CSV: {map_csv}"]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return {
        "status": "completed",
        "focus_targets": len(focus_rows),
        "no_model_timed_cue": no_cue,
        "candidate_not_in_qa_input": preqa,
        "qa_or_final_stage_difference": stage_diff,
        "model_text_differs_from_final": diff,
        "candidates_represented_in_final": represented,
        "unmapped_focus_cues": unmapped_total,
        "focus_csv": str(focus_csv),
        "mapping_csv": str(map_csv),
        "summary_txt": str(report),
    }
