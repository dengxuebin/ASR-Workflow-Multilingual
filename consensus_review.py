#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Translate and compare first-ASR vs Rumble alternatives; produce conservative revision suggestions.

Important: PLaMo is used as a translator, not as a transcription judge. Text similarity and
translation similarity are evidence signals only. The only automatic textual replacements
are tightly constrained repairs for empty/Unicode-replacement-corrupted cues when timestamped
Rumble segments uniquely cover that cue. All other disagreements remain suggestions.
"""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable


def normalize_for_compare(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(
        ch for ch in text
        if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "S", "Z"}
    )


def similarity(a: str, b: str) -> float:
    aa, bb = normalize_for_compare(a), normalize_for_compare(b)
    if not aa or not bb:
        return 0.0
    return SequenceMatcher(None, aa, bb, autojunk=False).ratio()


def _parse_ids(raw: str) -> list[int]:
    out: list[int] = []
    for part in str(raw or "").split(","):
        try:
            n = int(part.strip())
            if n > 0 and n not in out:
                out.append(n)
        except ValueError:
            continue
    return out


def _cue_context(cues: list[Any], cue_ids: list[int], context_cues: int) -> str:
    if not cues:
        return ""
    if cue_ids:
        positions = [i for i, cue in enumerate(cues) if int(getattr(cue, "index", 0)) in set(cue_ids)]
    else:
        positions = []
    if not positions:
        return ""
    lo, hi = min(positions), max(positions)
    left = max(0, lo - max(0, context_cues))
    right = min(len(cues), hi + max(0, context_cues) + 1)
    parts: list[str] = []
    for pos in range(left, right):
        if lo <= pos <= hi:
            continue
        text = str(getattr(cues[pos], "text", "") or "").strip().replace("\n", " ")
        if text:
            parts.append(("前文：" if pos < lo else "后文：") + text)
    if not parts:
        return ""
    return "请结合以下上下文理解当前识别片段，但只翻译当前片段，不要翻译上下文：\n" + "\n".join(parts)


def _safe_translate(
    text: str,
    context: str,
    translate_one: Callable[..., str],
    session: Any,
    target_lang: str,
    source_lang: str,
    cache: dict[tuple[str, str], str],
) -> tuple[str, str]:
    text = str(text or "").strip()
    if not text:
        return "", "empty_text"
    key = (text, context)
    if key in cache:
        return cache[key], "translated_cached"
    try:
        value = translate_one(
            session, text, target_lang=target_lang,
            source_lang=source_lang, context=context,
        )
        value = str(value or "").strip()
        if not value:
            return "", "failed_empty_result"
        cache[key] = value
        return value, "translated"
    except Exception as exc:
        return "", f"failed: {type(exc).__name__}: {exc}"


def _extract_segments(row: dict[str, Any]) -> list[dict[str, Any]]:
    raw = row.get("segments_json") or ""
    if not raw:
        return []
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    result = []
    for seg in data:
        if not isinstance(seg, dict):
            continue
        try:
            start = float(seg.get("start"))
            end = float(seg.get("end"))
        except (TypeError, ValueError):
            continue
        text = str(seg.get("text", "") or "").strip()
        if text and end > start >= 0:
            result.append({"start": start, "end": end, "text": text})
    return result


def _srt_time_seconds(value: str) -> float:
    m = re.search(r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})", str(value or ""))
    if not m:
        return 0.0
    ms = int(m.group(4).ljust(3, "0")[:3])
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + ms / 1000.0


def _union_coverage(intervals: list[tuple[float, float]], start: float, end: float) -> float:
    if end <= start or not intervals:
        return 0.0
    clipped = sorted((max(start, a), min(end, b)) for a, b in intervals if b > start and a < end)
    if not clipped:
        return 0.0
    total = 0.0
    cur_s, cur_e = clipped[0]
    for s, e in clipped[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += max(0.0, cur_e - cur_s)
            cur_s, cur_e = s, e
    total += max(0.0, cur_e - cur_s)
    return min(1.0, total / (end - start))


def align_timestamped_rumble_segments(
    asr_rows: list[dict[str, str]], cues: list[Any], language: str,
) -> list[dict[str, Any]]:
    """Map verbose_json segments to a single SRT cue only when temporal evidence is strong.

    Most long segments span multiple cues and are deliberately not mapped. This prevents
    applying a clip-level transcript to an unrelated individual subtitle.
    """
    per_cue: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in asr_rows:
        if row.get("status") != "completed":
            continue
        clip_start = _srt_time_seconds(row.get("clip_start", ""))
        for seg in _extract_segments(row):
            gs = clip_start + seg["start"]
            ge = clip_start + seg["end"]
            seg_dur = ge - gs
            if seg_dur <= 0:
                continue
            candidates = []
            for cue in cues:
                cstart = float(getattr(cue, "start", 0.0))
                cend = float(getattr(cue, "end", 0.0))
                inter = max(0.0, min(ge, cend) - max(gs, cstart))
                if inter <= 0:
                    continue
                seg_cov = inter / seg_dur
                cue_cov = inter / max(0.001, cend - cstart)
                if seg_cov >= 0.60:
                    candidates.append((seg_cov, cue_cov, int(getattr(cue, "index", 0)), cstart, cend))
            if not candidates:
                continue
            candidates.sort(reverse=True)
            best = candidates[0]
            second = candidates[1] if len(candidates) > 1 else None
            # Require a clear best cue; a segment crossing subtitle boundaries stays unassigned.
            if second and (best[0] - second[0] < 0.18):
                continue
            cue_id = best[2]
            per_cue[cue_id].append({
                "global_start": gs, "global_end": ge, "text": seg["text"],
                "segment_coverage": best[0], "cue_coverage_piece": best[1],
                "clip_id": row.get("clip_id", ""),
            })

    cue_by_id = {int(getattr(c, "index", 0)): c for c in cues}
    output = []
    for cue_id, pieces in per_cue.items():
        cue = cue_by_id.get(cue_id)
        if cue is None:
            continue
        pieces.sort(key=lambda x: (x["global_start"], x["global_end"]))
        # Merge duplicated pieces from overlapping clips by preferring non-overlapping timeline spans.
        selected: list[dict[str, Any]] = []
        for piece in pieces:
            if selected and piece["global_start"] < selected[-1]["global_end"] - 0.03:
                old = selected[-1]
                old_len = old["global_end"] - old["global_start"]
                new_len = piece["global_end"] - piece["global_start"]
                if new_len > old_len:
                    selected[-1] = piece
            else:
                selected.append(piece)
        coverage = _union_coverage([(x["global_start"], x["global_end"]) for x in selected], cue.start, cue.end)
        texts = [x["text"] for x in selected if x["text"].strip()]
        if language in {"en", "fr", "de", "es", "it", "pt", "latin"}:
            candidate_text = " ".join(texts)
        else:
            candidate_text = "".join(texts)
        candidate_text = re.sub(r"\s+", " ", candidate_text).strip()
        output.append({
            "cue_index": cue_id,
            "start": f"{cue.start:.3f}",
            "end": f"{cue.end:.3f}",
            "original_text": str(cue.text or ""),
            "rumble_candidate_text": candidate_text,
            "aligned_coverage": f"{coverage:.3f}",
            "segment_count": len(selected),
            "clip_ids": ";".join(dict.fromkeys(str(x["clip_id"]) for x in selected)),
            "alignment_status": "strong" if coverage >= 0.75 else "partial" if coverage >= 0.45 else "weak",
        })
    return sorted(output, key=lambda x: int(x["cue_index"]))


def classify_pair(source_similarity: float, zh_similarity: float | None, translation_ok: bool) -> tuple[str, str, str]:
    """Return class, recommendation, rationale; scores are heuristic, not probability."""
    if source_similarity >= 0.92:
        return "HIGH_AGREEMENT", "KEEP_ORIGINAL", "两套 ASR 的原文高度接近；保留初始字幕。"
    if translation_ok and zh_similarity is not None and zh_similarity >= 0.78:
        if source_similarity >= 0.65:
            return "TEXT_VARIANT_TRANSLATION_CLOSE", "KEEP_ORIGINAL", "日文表面文本有差异，但两份中文译文的字面相似度较高；不据此替换原文。"
        return "TEXT_DIVERGENCE_ZH_SURFACE_CLOSE", "REVIEW_CONTEXT", "日文识别差异较大，但中文译文表面相似；可能是表记/切分差异，也可能掩盖关键词差异。保留原文并列为复核。"
    if source_similarity >= 0.65:
        return "MODERATE_DISAGREEMENT", "REVIEW_CONTEXT", "两套 ASR 有中等文字差异；结合两份中文译文和上下文核查。"
    return "STRONG_DISAGREEMENT", "REVIEW_AUDIO_OR_THIRD_MODEL", "两套 ASR 明显分歧；PLaMo 译文仅用于理解，不能裁决哪个日文转写正确。优先复核该片段。"


def run_consensus_review(
    asr_rows: list[dict[str, str]],
    cues: list[Any],
    session: Any,
    translate_one: Callable[..., str],
    run_dir: Path,
    source_lang: str,
    target_lang: str = "zh-hans",
    context_cues: int = 2,
    source_translation_map: dict[int, str] | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    """Translate both ASR opinions, compare them, align timestamped segments, and conservatively make a final SRT.

    Returns: clip-level opinion rows, cue-level Rumble candidates, final decision rows, summary.
    """
    cache: dict[tuple[str, str], str] = {}
    source_translation_map = source_translation_map or {}
    clip_reviews: list[dict[str, str]] = []
    translated_source = 0
    translated_rumble = 0
    translation_failures = 0

    for n, row in enumerate(asr_rows, 1):
        base = dict(row)
        cue_ids = _parse_ids(row.get("cue_ids", ""))
        context = _cue_context(cues, cue_ids, context_cues)
        original_text = str(row.get("srt_expected_text", "") or "").strip()
        rumble_text = str(row.get("asr_text", "") or "").strip()
        ratio = float(row.get("text_similarity_ratio", 0.0) or 0.0)
        src_zh, src_status = _safe_translate(original_text, context, translate_one, session, target_lang, source_lang, cache)
        alt_zh, alt_status = _safe_translate(rumble_text, context, translate_one, session, target_lang, source_lang, cache)
        translation_ok = src_status.startswith("translated") and alt_status.startswith("translated")
        zh_ratio: float | None = similarity(src_zh, alt_zh) if translation_ok else None
        category, recommendation, rationale = classify_pair(ratio, zh_ratio, translation_ok)
        if src_status.startswith("translated"):
            translated_source += 1
        if alt_status.startswith("translated"):
            translated_rumble += 1
        if not translation_ok:
            translation_failures += 1
        row_out = {
            "clip_id": str(row.get("clip_id", "")),
            "kind": str(row.get("kind", "")),
            "clip_start": str(row.get("clip_start", "")),
            "clip_end": str(row.get("clip_end", "")),
            "cue_ids": str(row.get("cue_ids", "")),
            "context_used": context,
            "source_text": original_text,
            "source_text_zh": src_zh,
            "source_translation_status": src_status,
            "rumble_text": rumble_text,
            "rumble_text_zh": alt_zh,
            "rumble_translation_status": alt_status,
            "source_text_similarity": f"{ratio:.3f}",
            "chinese_surface_similarity": f"{zh_ratio:.3f}" if zh_ratio is not None else "",
            "classification": category,
            "recommendation": recommendation,
            "suggested_text": rumble_text if recommendation != "KEEP_ORIGINAL" else "",
            "suggested_text_zh": alt_zh if recommendation != "KEEP_ORIGINAL" else "",
            "rationale": rationale,
            "auto_replaced": "no",
        }
        clip_reviews.append(row_out)
        if n == 1 or n % 10 == 0 or n == len(asr_rows):
            print(f"PLaMo 翻译 Rumble 对照：{n}/{len(asr_rows)} 个片段")

    cue_candidates = align_timestamped_rumble_segments(asr_rows, cues, source_lang)
    cue_by_id = {int(getattr(c, "index", 0)): c for c in cues}
    cue_candidate_rows: list[dict[str, Any]] = []
    decisions: list[dict[str, str]] = []
    changes: dict[int, str] = {}
    for item in cue_candidates:
        cue_id = int(item["cue_index"])
        cue = cue_by_id.get(cue_id)
        if cue is None:
            continue
        original = str(cue.text or "")
        candidate = str(item.get("rumble_candidate_text", "") or "").strip()
        coverage = float(item.get("aligned_coverage", "0") or 0)
        text_ratio = similarity(original, candidate)
        corrupt = ("\ufffd" in original) or not original.strip()
        auto_apply = bool(corrupt and candidate and coverage >= 0.75 and "\ufffd" not in candidate)

        # Translate only changed cue-level alternatives; the original cue translation is
        # reused from the main PLaMo translation pass to avoid translating every cue twice.
        context = _cue_context(cues, [cue_id], context_cues)
        original_zh = str(source_translation_map.get(cue_id, "") or "")
        alternative_zh, alternative_zh_status = ("", "not_needed_same_text")
        zh_ratio: float | None = None
        if candidate and (text_ratio < 0.92 or corrupt):
            alternative_zh, alternative_zh_status = _safe_translate(
                candidate, context, translate_one, session, target_lang, source_lang, cache
            )
            if original_zh and alternative_zh and alternative_zh_status.startswith("translated"):
                zh_ratio = similarity(original_zh, alternative_zh)

        if auto_apply:
            changes[cue_id] = candidate
            action = "AUTO_REPAIR_CORRUPT_CUE_FROM_RUMBLE"
            recommendation = "AUTO_REPAIR_CORRUPT_CUE"
            reason = "原字幕为空或含 Unicode 替换字符；Rumble 的时间戳片段唯一映射且覆盖该字幕≥75%，候选非空且无替换字符。自动恢复并记录来源。"
        elif not candidate:
            action = "KEEP_NO_ALIGNED_TEXT"
            recommendation = "KEEP_ORIGINAL"
            reason = "没有获得可唯一对齐到该字幕的 Rumble 时间戳文本；保留原文。"
        elif text_ratio >= 0.92:
            action = "KEEP_AGREEMENT"
            recommendation = "KEEP_ORIGINAL"
            reason = "Rumble 对齐文本与原字幕高度接近；保留初始 ASR 文本。"
        elif zh_ratio is not None and zh_ratio >= 0.78 and text_ratio >= 0.65:
            action = "REVIEW_ORTHOGRAPHY_OR_SEGMENTATION"
            recommendation = "KEEP_ORIGINAL_VARIANT_NOTE"
            reason = "日文表面文本有差异，但两条逐字幕中文译文表面相似度较高；可能是表记/切分差异，仍需注意关键词。暂不替换原文。"
        else:
            action = "REVIEW_CANDIDATE_ONLY"
            recommendation = "REVIEW_ALTERNATIVE"
            reason = "逐字幕日文识别存在分歧；已生成 Rumble 候选及其中文译文，结合前后文判断。PLaMo 译文和相似度不是语音真值，暂不覆盖原文。"
        row = dict(item)
        row.update({"text_similarity": f"{text_ratio:.3f}", "original_text_zh": original_zh,
                    "rumble_candidate_zh": alternative_zh, "rumble_translation_status": alternative_zh_status,
                    "chinese_surface_similarity": f"{zh_ratio:.3f}" if zh_ratio is not None else "",
                    "context_used": context, "suggestion": candidate, "recommendation": recommendation,
                    "auto_applied": "yes" if auto_apply else "no", "action": action, "reason": reason})
        cue_candidate_rows.append(row)

    for cue in cues:
        original = str(cue.text or "")
        new_text = changes.get(int(cue.index), original)
        if int(cue.index) in changes:
            action = "AUTO_REPAIR_CORRUPT_CUE_FROM_RUMBLE"
            reason = "高覆盖率的 Rumble 时间戳片段为受损原字幕提供了可定位候选文本。"
        else:
            action = "KEEP_ORIGINAL"
            reason = "未达到可安全自动替换的严格条件；保留初始 ASR 文本。"
        decisions.append({"cue_index": str(cue.index), "start": f"{cue.start:.3f}", "end": f"{cue.end:.3f}",
                          "original_text": original, "final_text": new_text, "action": action, "reason": reason})

    fields = ["clip_id", "kind", "clip_start", "clip_end", "cue_ids", "context_used", "source_text", "source_text_zh",
              "source_translation_status", "rumble_text", "rumble_text_zh", "rumble_translation_status",
              "source_text_similarity", "chinese_surface_similarity", "classification", "recommendation",
              "suggested_text", "suggested_text_zh", "rationale", "auto_replaced"]
    with (run_dir / "asr_consensus_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(clip_reviews)
    clip_suggestion_rows = [dict(r, scope="clip") for r in clip_reviews if r.get("recommendation") != "KEEP_ORIGINAL"]
    cue_suggestion_rows = [dict(r, scope="cue") for r in cue_candidate_rows
                           if r.get("recommendation") not in {"KEEP_ORIGINAL", "AUTO_REPAIR_CORRUPT_CUE"}]
    suggestion_fields = ["scope"] + fields + ["cue_index", "start", "end", "original_text", "rumble_candidate_text",
                      "original_text_zh", "rumble_candidate_zh", "rumble_translation_status",
                      "aligned_coverage", "segment_count", "clip_ids", "alignment_status", "text_similarity",
                      "context_used", "suggestion", "auto_applied", "action", "reason"]
    suggestion_rows = clip_suggestion_rows + cue_suggestion_rows
    with (run_dir / "revision_suggestions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(suggestion_fields)), extrasaction="ignore")
        writer.writeheader(); writer.writerows(suggestion_rows)
    cue_fields = ["cue_index", "start", "end", "original_text", "original_text_zh", "rumble_candidate_text",
                  "rumble_candidate_zh", "rumble_translation_status", "chinese_surface_similarity", "context_used",
                  "aligned_coverage", "segment_count", "clip_ids", "alignment_status", "text_similarity",
                  "suggestion", "recommendation", "auto_applied", "action", "reason"]
    with (run_dir / "cue_revision_candidates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cue_fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(cue_candidate_rows)
    decision_fields = ["cue_index", "start", "end", "original_text", "final_text", "action", "reason"]
    with (run_dir / "final_decisions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=decision_fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(decisions)

    summary = {
        "clips_total": len(asr_rows),
        "clips_translated_both": sum(1 for r in clip_reviews if r.get("source_translation_status", "").startswith("translated") and r.get("rumble_translation_status", "").startswith("translated")),
        "translation_failures": translation_failures,
        "high_agreement": sum(1 for r in clip_reviews if r.get("classification") == "HIGH_AGREEMENT"),
        "moderate_or_possible": sum(1 for r in clip_reviews if r.get("classification") in {"TEXT_VARIANT_TRANSLATION_CLOSE", "TEXT_DIVERGENCE_ZH_SURFACE_CLOSE", "MODERATE_DISAGREEMENT"}),
        "strong_disagreement": sum(1 for r in clip_reviews if r.get("classification") == "STRONG_DISAGREEMENT"),
        "timestamp_aligned_cues": len(cue_candidate_rows),
        "cue_alternative_translations": sum(1 for r in cue_candidate_rows if str(r.get("rumble_translation_status", "")).startswith("translated")),
        "cue_review_suggestions": len(cue_suggestion_rows),
        "auto_repaired_corrupt_cues": len(changes),
        "review_suggestions": len(suggestion_rows),
        "source_text_similarity_thresholds": ">=0.92 high agreement; 0.65-0.92 moderate/possible; <0.65 strong difference",
        "chinese_similarity_note": "基于中文译文字符串的表面相似度，不是语义模型评分。",
        "auto_replacement_policy": "仅当原字幕为空或包含 U+FFFD，且 Rumble 时间戳片段唯一映射并覆盖该字幕至少 75% 时自动替换；普通识别分歧不会自动改字。",
        "decision_policy": "综合原文相似度、原文/候选各自的 PLaMo 中文翻译、前后字幕上下文与时间戳对齐生成建议；中文表面相似度不是语义评分，也不能裁决真实语音。",
    }
    (run_dir / "consensus_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    return clip_reviews, cue_candidate_rows, decisions, summary



def translate_final_repairs(
    cues: list[Any], decisions: list[dict[str, str]], session: Any,
    translate_one: Callable[..., str], source_lang: str, target_lang: str = "zh-hans",
    context_cues: int = 2,
) -> tuple[dict[int, str], list[dict[str, str]]]:
    """Translate Rumble-derived text repairs again so Chinese subtitles match final.srt."""
    cue_by_id = {int(getattr(c, "index", 0)): c for c in cues}
    translation_map: dict[int, str] = {}
    statuses: list[dict[str, str]] = []
    for row in decisions:
        if row.get("action") != "AUTO_REPAIR_CORRUPT_CUE_FROM_RUMBLE":
            continue
        try:
            cue_id = int(row.get("cue_index", "0"))
        except ValueError:
            continue
        cue = cue_by_id.get(cue_id)
        if cue is None:
            continue
        context = _cue_context(cues, [cue_id], context_cues)
        try:
            zh = translate_one(session, str(row.get("final_text", "")), target_lang=target_lang,
                               source_lang=source_lang, context=context)
            zh = str(zh or "").strip()
            if not zh:
                raise RuntimeError("PLaMo 返回空译文")
            translation_map[cue_id] = zh
            statuses.append({"cue_index": str(cue_id), "source_text": str(row.get("final_text", "")),
                             "translation_zh": zh, "status": "translated_after_rumble_repair", "error": ""})
        except Exception as exc:
            statuses.append({"cue_index": str(cue_id), "source_text": str(row.get("final_text", "")),
                             "translation_zh": "", "status": "failed_after_rumble_repair",
                             "error": f"{type(exc).__name__}: {exc}"})
    return translation_map, statuses

def apply_final_changes(cues: list[Any], decisions: list[dict[str, str]]) -> list[Any]:
    replacements = {int(r["cue_index"]): r["final_text"] for r in decisions
                    if r.get("action") == "AUTO_REPAIR_CORRUPT_CUE_FROM_RUMBLE"}
    result = []
    from dataclasses import replace
    for cue in cues:
        if int(cue.index) in replacements:
            result.append(replace(cue, text=replacements[int(cue.index)]))
        else:
            result.append(replace(cue))
    return result
