#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified EN/JA/KO -> Simplified Chinese subtitle translation engine.

One implementation for:
- final-source translation (English V2.12.2 and Korean V2.0 workflows)
- failed/suspected translation repair in an existing Japanese QA run

Features: language-aware residue checks, exact-context cache keys, per-cue
atomic checkpoints, conservative resume, source-preserving SRT generation,
and Chinese-first bilingual outputs. Uses the existing local plamo_local.py
adapter; no network service or cloud upload is used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ENGINE_VERSION = "1.0.0"  # Keep stable so existing successful checkpoints remain reusable.
KOREAN_CONTEXT_RULE_VERSION = "1.0.8"
LANGS = {"en": "English", "ja": "Japanese", "ko": "Korean"}
FAIL_STATUSES = {
    "failed", "not_requested", "suspected_untranslated", "pending",
    "missing", "error", "untranslated", "translation_failed",
}
PLACEHOLDERS = (
    "【中文译文待生成】", "【翻译失败/未生成】", "【翻译失败】", "【待翻译】",
    "[translation failed]", "[translation pending]",
)
TIME_LINE_RE = re.compile(
    r"^\s*(\d{1,}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*"
    r"(\d{1,}:\d{2}:\d{2}[,.]\d{1,3})(?:\s+.*)?$"
)
LANG_LABEL_RE = re.compile(
    r"^\s*(?:(?:【|\[)\s*(?:简体中文|中文译文|中文翻译|中文|Chinese(?: translation)?|English|英文|英语|Japanese|日本語|日语|日文|Korean|한국어|韩语|韩文)\s*(?:】|\])|"
    r"(?:简体中文|中文译文|中文翻译|Chinese(?: translation)?)\s*[:：])\s*",
    re.IGNORECASE,
)

@dataclass
class Cue:
    index: int
    original_id: str
    start: float
    end: float
    text: str


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8-sig", newline="\n")
    tmp.replace(path)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    _atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]
    except (OSError, csv.Error):
        return []


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "cue_index", "start", "end", "source_text", "translation_zh",
        "status", "error", "attempts", "context_hash", "request_hash",
        "quality_check", "repair_reasons",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_identity(path: Path) -> dict[str, Any]:
    path = Path(path).expanduser()
    try:
        resolved = path.resolve()
        stat = resolved.stat()
        return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    except OSError:
        return {"path": str(path), "missing": True}


def _time_seconds(value: str) -> float:
    value = value.replace(".", ",")
    hms, millis = value.split(",", 1)
    h, m, s = (int(part) for part in hms.split(":"))
    if m >= 60 or s >= 60:
        raise ValueError(f"Invalid SRT timestamp: {value}")
    return h * 3600 + m * 60 + s + int(millis.ljust(3, "0")[:3]) / 1000.0


def _format_time(value: float) -> str:
    total_ms = max(0, int(round(value * 1000)))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_srt(path: Path) -> list[Cue]:
    """Strictly parse all timestamped SRT blocks; reject partial parses."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [block.strip() for block in re.split(r"\n\s*\n", raw) if block.strip()]
    cues: list[Cue] = []
    errors: list[str] = []
    for block_no, block in enumerate(blocks, 1):
        lines = block.split("\n")
        time_pos = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_pos is None:
            errors.append(f"block {block_no}: missing timestamp")
            continue
        match = TIME_LINE_RE.match(lines[time_pos])
        if not match:
            errors.append(f"block {block_no}: malformed timestamp")
            continue
        try:
            start, end = _time_seconds(match.group(1)), _time_seconds(match.group(2))
            if end <= start:
                raise ValueError("end must be greater than start")
        except ValueError as exc:
            errors.append(f"block {block_no}: {exc}")
            continue
        original_id = lines[time_pos - 1].strip() if time_pos > 0 else str(block_no)
        text = "\n".join(lines[time_pos + 1:]).strip()
        cues.append(Cue(len(cues) + 1, original_id, start, end, text))
    if errors:
        raise ValueError("SRT contains unparseable blocks; refusing to shift bilingual cues: " + "; ".join(errors[:10]))
    if not cues:
        raise ValueError(f"SRT contains no valid subtitle cues: {path}")
    return cues


def _write_srt_bodies(path: Path, cues: list[Cue], bodies: dict[int, str]) -> None:
    blocks: list[str] = []
    for cue in cues:
        body = str(bodies.get(cue.index, "") or "").rstrip()
        blocks.append(
            f"{cue.index}\n{_format_time(cue.start)} --> {_format_time(cue.end)}\n{body}".rstrip()
        )
    _atomic_text(path, "\n\n".join(blocks) + "\n")


def _validate_final_translation_outputs(
    source_cues: list[Cue], chinese_path: Path, bilingual_path: Path, source_lang: str,
) -> dict[str, Any]:
    """Fail closed unless Chinese and Chinese-first bilingual outputs match every source cue."""
    errors: list[dict[str, Any]] = []
    try:
        chinese_cues = parse_srt(chinese_path)
        bilingual_cues = parse_srt(bilingual_path)
    except Exception as exc:
        return {
            "status": "failed", "source_cues": len(source_cues),
            "chinese_cues": 0, "bilingual_cues": 0,
            "failed_cues": [{"cue_index": 0, "reason": f"output_parse_error: {type(exc).__name__}: {exc}"}],
        }

    if len(chinese_cues) != len(source_cues):
        errors.append({"cue_index": 0, "reason": f"chinese_cue_count_mismatch:{len(chinese_cues)}/{len(source_cues)}"})
    if len(bilingual_cues) != len(source_cues):
        errors.append({"cue_index": 0, "reason": f"bilingual_cue_count_mismatch:{len(bilingual_cues)}/{len(source_cues)}"})

    for pos, source in enumerate(source_cues):
        if pos >= len(chinese_cues) or pos >= len(bilingual_cues):
            break
        zh = chinese_cues[pos]
        bi = bilingual_cues[pos]
        if abs(zh.start - source.start) > 0.002 or abs(zh.end - source.end) > 0.002:
            errors.append({"cue_index": source.index, "reason": "chinese_timestamp_mismatch"})
        if abs(bi.start - source.start) > 0.002 or abs(bi.end - source.end) > 0.002:
            errors.append({"cue_index": source.index, "reason": "bilingual_timestamp_mismatch"})

        translated = _clean_translation(zh.text)
        if source.text.strip():
            if not translated or is_placeholder(translated):
                errors.append({"cue_index": source.index, "reason": "missing_or_placeholder_chinese"})
            else:
                source_is_nontext = not any(ch.isalnum() for ch in source.text)
                if not source_is_nontext:
                    quality_issue = translation_quality_issue(source.text, translated, source_lang)
                    if quality_issue:
                        errors.append({"cue_index": source.index, "reason": f"translation_quality_guard:{quality_issue}"})

        expected_bilingual = translated + (("\n" + _clean_source(source.text, source_lang)) if source.text.strip() else "")
        if bi.text.strip() != expected_bilingual.strip():
            errors.append({"cue_index": source.index, "reason": "bilingual_text_or_order_mismatch"})

    # Deduplicate repeated checks for a cue/reason pair while retaining useful detail.
    unique: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for row in errors:
        key = (int(row.get("cue_index", 0)), str(row.get("reason", "")))
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return {
        "status": "completed" if not unique else "failed",
        "source_cues": len(source_cues),
        "chinese_cues": len(chinese_cues),
        "bilingual_cues": len(bilingual_cues),
        "failed_cues": unique[:100],
    }


def _copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + ".tmp")
    shutil.copy2(source, tmp)
    tmp.replace(destination)


def _safe_stem(path: Path) -> str:
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", Path(path).stem).strip(" ._-")
    return stem or "media"


def _normalize(value: str) -> str:
    return re.sub(r"[\W_]+", "", str(value or "").casefold(), flags=re.UNICODE)


def _clean_translation(value: str) -> str:
    text = str(value or "").strip()
    lines = text.splitlines()
    cleaned: list[str] = []
    for i, line in enumerate(lines):
        candidate = line.strip()
        if i == 0:
            candidate = LANG_LABEL_RE.sub("", candidate, count=1).strip()
        if candidate:
            cleaned.append(candidate)
    return "\n".join(cleaned).strip()


def _clean_source(value: str, source_lang: str) -> str:
    text = str(value or "").strip()
    # Remove explicit language labels only; do not strip spoken words that happen
    # to equal a language name.
    names = {
        "en": r"(?:English|英文|英语)",
        "ja": r"(?:Japanese|日本語|日语|日文)",
        "ko": r"(?:Korean|한국어|韩语|韩文)",
    }.get(source_lang, r"(?!)")
    prefix = re.compile(rf"^\s*(?:【\s*{names}\s*】|\[\s*{names}\s*\]|{names}\s*[:：])\s*", re.IGNORECASE)
    return prefix.sub("", text, count=1).strip()


def is_placeholder(value: str) -> bool:
    text = str(value or "").strip()
    return (not text) or any(marker in text for marker in PLACEHOLDERS)


def _translate_korean_contextual(source: str, context: str) -> tuple[str, str] | None:
    """Translate a few high-confidence Korean short cues using their neighbours.

    The rules are deliberately cue-text/context based, never subtitle-number based.
    Ambiguous standalone interjections are left to PLaMo unless nearby dialogue
    provides a strong clue. The phrase rule is scoped to the jealousy idiom 샘 나다.
    """
    source_norm = _normalize(source)
    context_norm = _normalize(context)
    if not source_norm:
        return None

    # Confirmed jealousy statement: 샘 나서 그랬다 means the speaker acted that
    # way because they felt jealous/envy. This exact phrase was manually
    # context-checked after PLaMo repeatedly echoed the Korean source. It is
    # deliberately text-based (not cue-number or media-specific), so repeated
    # or future occurrences are handled before starting the translation model.
    jealousy_statement_forms = {"샘나서그랬다", "샘이나서그랬다"}
    if source_norm in jealousy_statement_forms:
        return "我是因为嫉妒才那样做的。", "builtin_korean_context_jealousy_statement"

    # 어 is context-sensitive (yeah / uh / oh). In this conversational pattern it
    # answers a departure announcement such as 다녀올게, so natural Chinese is 嗯.
    if source_norm == "어":
        departure_markers = (
            "다녀올게", "다녀올게요", "다녀오겠습니다", "갔다올게", "갔다올게요",
            "먼저갈게", "먼저갈게요", "나갈게", "갈게", "갈게요", "잘다녀와",
            "잘다녀와요", "다녀와", "다녀와요",
        )
        if any(_normalize(marker) in context_norm for marker in departure_markers):
            return "嗯", "builtin_korean_context_acknowledgment"
        return None

    # 샘 나다 expresses jealousy/envy. With the nearby admission 샘 나서 그랬다,
    # the rhetorical question reads naturally as “吃醋也不行吗？”.
    jealousy_question_forms = {
        "샘나서는안돼", "샘나서는안돼요", "샘나면안돼", "샘나면안돼요",
        "샘이나서는안돼", "샘이나서는안돼요",
    }
    jealousy_context_markers = (
        "샘나서그랬다", "샘이나서그랬다", "샘나다", "질투", "吃醋",
    )
    if source_norm in jealousy_question_forms and any(
        _normalize(marker) in context_norm for marker in jealousy_context_markers
    ):
        return "吃醋也不行吗？", "builtin_korean_context_jealousy_question"
    return None


def _translate_korean_vocalization(source: str) -> str | None:
    """Map isolated Korean vocalizations (including mixed repetitions) to Chinese.

    This is intentionally narrow: the whole cue must consist only of standalone
    vocalization syllables 으 / 아 / 악 plus whitespace or punctuation. Lexical
    Korean text is never rewritten by this rule. Mixed patterns such as
    ``으 아 아 아`` are rendered as ``呃，啊……`` so a single long cue does not
    get sent repeatedly to a small translator that may echo all Hangul.
    """
    compact = re.sub(r"[\s,，.。!！?？~～…·—–-]+", "", str(source or ""))
    if not compact or not re.fullmatch(r"(?:으|아|악)+", compact):
        return None

    tokens = re.findall(r"으|아|악", compact)
    if not tokens:
        return None

    # Collapse adjacent identical vocalizations into one natural Chinese cue.
    # Keep order when a hesitation is followed by a cry (or vice versa).
    groups: list[tuple[str, int]] = []
    for token in tokens:
        if groups and groups[-1][0] == token:
            groups[-1] = (token, groups[-1][1] + 1)
        else:
            groups.append((token, 1))

    rendered: list[str] = []
    for syllable, count in groups:
        if syllable == "으":
            rendered.append("呃" if count == 1 else "呃……")
        elif syllable == "아":
            rendered.append("啊" if count == 1 else "啊……")
        else:  # 악: a sharper exclamation than the open vowel 아
            rendered.append("啊！" if count == 1 else "啊啊！")

    # A comma makes a mixed sequence readable without pretending to know the
    # exact vocal performance (groan, hesitation, scream, etc.) from text alone.
    return "，".join(rendered)


def _korean_retry_context(source: str, context: str, attempt: int) -> str:
    """Add progressively clearer instructions after Korean source-echo failures."""
    guidance = (
        "韩语短字幕强化重试：当前输入是韩语，目标必须是简体中文。即使当前字幕只有一个语气词、"
        "一个短语、口语省略句或反问句，也必须结合前后文翻译成自然中文；不要原样复制韩文。"
        "前后文只用于判断语气和含义，不要翻译前后文。只输出当前字幕的中文译文。"
    )
    if attempt >= 3:
        guidance += (
            "上一轮结果未通过源文回声/韩文残留检查，请重新判断韩语词义、语法和说话意图；"
            "不得把韩语原文作为译文返回。若为语气回应，选择符合对话关系的中文语气词。"
        )
    parts = [str(context or "").strip(), guidance]
    return "\n".join(part for part in parts if part)


def translation_quality_issue(source: str, translated: str, source_lang: str) -> str:
    """Conservative source-echo checks; not a semantic quality score."""
    source = str(source or "").strip()
    translated = _clean_translation(translated)
    if not translated:
        return "empty_translation"
    src_norm, dst_norm = _normalize(source), _normalize(translated)
    if src_norm and dst_norm and src_norm == dst_norm:
        return "unchanged_source_text"
    if source_lang == "ja":
        kana = re.findall(r"[\u3040-\u30ff\u31f0-\u31ff]", translated)
        visible = re.findall(r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u9fffA-Za-z0-9]", translated)
        if len(kana) >= 2 and (len(kana) >= 0.10 * max(1, len(visible)) or len(kana) >= 5):
            return f"japanese_kana_remaining:{len(kana)}/{len(visible)}"
        if len(src_norm) >= 8 and len(dst_norm) >= 8:
            for width in (12, 8):
                if len(src_norm) >= width and any(src_norm[i:i+width] in dst_norm for i in range(len(src_norm)-width+1)):
                    return "japanese_phrase_echo"
    elif source_lang == "ko":
        hangul = re.findall(r"[\uac00-\ud7a3]", translated)
        visible = re.findall(r"[\uac00-\ud7a3\u3400-\u9fffA-Za-z0-9]", translated)
        if len(hangul) >= 2 and (len(hangul) >= 0.10 * max(1, len(visible)) or len(hangul) >= 5):
            return f"korean_hangul_remaining:{len(hangul)}/{len(visible)}"
    # English names, acronyms and technical terms can legitimately remain in
    # Chinese. Only reject the exact source echo, not all Latin characters.
    return ""


def _context(cues: list[Cue], position: int, width: int) -> str:
    left = max(0, position - max(0, width))
    right = min(len(cues), position + max(0, width) + 1)
    neighbors: list[str] = []
    for j in range(left, right):
        if j == position:
            continue
        content = str(cues[j].text or "").strip()
        if content:
            neighbors.append(("前文：" if j < position else "后文：") + content)
    if not neighbors:
        return ""
    return "相邻字幕只作为语境参考，请只翻译当前字幕，不要翻译上下文。\n" + "\n".join(neighbors)


def _request_key(source: str, context: str, source_lang: str, target_lang: str,
                 model_identity: dict[str, Any], context_cues: int, ctx_size: int, gpu_layers: int) -> str:
    payload = {
        "source": source, "context": context, "source_lang": source_lang,
        "target_lang": target_lang, "model": model_identity,
        "context_cues": int(context_cues), "ctx_size": int(ctx_size), "gpu_layers": int(gpu_layers),
        "engine_version": ENGINE_VERSION,
    }
    return _hash(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def _save_manifest(path: Path, status: str, identity: dict[str, Any], **extra: Any) -> dict[str, Any]:
    value = {"engine_version": ENGINE_VERSION, "status": status, "identity": identity,
             "updated_at": _now(), **extra}
    _atomic_json(path, value)
    return value


def _run_translation_engine(
    *, cues: list[Cue], source_lang: str, target_lang: str, translation_dir: Path,
    llama_exe: Path, translation_model: Path, context_cues: int = 2,
    llama_context_size: int = 8192, llama_gpu_layers: int = 99,
    startup_timeout: float = 180.0, request_timeout: float = 180.0,
    max_retries: int = 3, seed_translations: dict[int, str] | None = None,
    forced_targets: set[int] | None = None, repair_reasons: dict[int, list[str]] | None = None,
    seed_cache_dirs: Any = (),
    translation_callable: Callable[[str, str, str], str] | None = None,
) -> dict[str, Any]:
    """Translate cues. translation_callable is a test hook, not a public runtime option."""
    started = time.monotonic()
    if source_lang not in LANGS:
        raise ValueError(f"Unsupported source language: {source_lang}")
    if target_lang != "zh-hans":
        raise ValueError("This unified build currently supports Simplified Chinese target only (zh-hans).")
    translation_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = translation_dir / "translation_progress.csv"
    cache_path = translation_dir / "translation_cache.json"
    manifest_path = translation_dir / "translation_manifest.json"
    report_path = translation_dir / "translation_report.txt"
    llama_exe, translation_model = Path(llama_exe), Path(translation_model)
    model_id = _file_identity(translation_model)
    llama_id = _file_identity(llama_exe)
    source_fingerprint = _hash("\n".join(
        f"{cue.index}|{cue.start:.3f}|{cue.end:.3f}|{cue.text}" for cue in cues
    ))
    identity = {
        "source_lang": source_lang, "target_lang": target_lang,
        "source_fingerprint": source_fingerprint,
        "translation_model": model_id, "llama_exe": llama_id,
        "context_cues": max(0, int(context_cues)),
        "llama_context_size": int(llama_context_size), "llama_gpu_layers": int(llama_gpu_layers),
        "engine_version": ENGINE_VERSION,
    }
    manifest_old = _read_json(manifest_path)
    if checkpoint.is_file() and manifest_old.get("identity") and manifest_old.get("identity") != identity:
        old_fp = str(manifest_old.get("identity", {}).get("source_fingerprint", ""))[:10] or "previous"
        archive = checkpoint.with_name(f"translation_progress_{old_fp}.csv")
        if not archive.exists():
            shutil.copy2(checkpoint, archive)
        checkpoint.unlink()
    old_rows = _read_csv(checkpoint)
    old_by_id = {str(row.get("cue_index", "")): row for row in old_rows}
    cache = _read_json(cache_path)
    seed_translations = seed_translations or {}
    repair_reasons = repair_reasons or {}
    width = max(0, int(context_cues))
    # Preserve the English V2.12 exact-context request-cache reuse where the
    # installed plamo_local adapter exposes its original cache-key helper.
    # Import only exact source + neighbour-context matches; never import the
    # QA progress CSV because it does not encode neighbour context.
    if source_lang == "en" and seed_cache_dirs:
        try:
            import plamo_local as _legacy_plamo
            legacy_cache_key = getattr(_legacy_plamo, "_cache_key", None)
        except Exception:
            legacy_cache_key = None
        if callable(legacy_cache_key):
            for seed_dir in seed_cache_dirs:
                legacy_path = Path(seed_dir) / "plamo_translation_cache.json"
                legacy_cache = _read_json(legacy_path)
                for pos, cue in enumerate(cues):
                    src = str(cue.text or "").strip()
                    if not src:
                        continue
                    ctx = _context(cues, pos, width)
                    base_tokens = max(160, min(1024, len(src) * 8 + 96))
                    try:
                        old_key = legacy_cache_key(src, target_lang, source_lang, ctx, False, base_tokens)
                    except Exception:
                        continue
                    candidate = _clean_translation(str(legacy_cache.get(str(old_key), "")))
                    if candidate and not translation_quality_issue(src, candidate, source_lang):
                        new_key = _request_key(src, ctx, source_lang, target_lang, model_id,
                                               width, llama_context_size, llama_gpu_layers)
                        cache.setdefault(new_key, candidate)
            _atomic_json(cache_path, cache)
    rows: list[dict[str, Any]] = []
    pending: list[int] = []
    reuse_counts = {"checkpoint": 0, "cache": 0, "korean_rule": 0, "korean_context_rule": 0,
                    "skipped_empty": 0, "skipped_nontext": 0, "seeded_existing": 0}

    for pos, cue in enumerate(cues):
        source = str(cue.text or "").strip()
        context = _context(cues, pos, width)
        context_hash = _hash(context)
        req_key = _request_key(source, context, source_lang, target_lang, model_id,
                               width, llama_context_size, llama_gpu_layers)
        old = old_by_id.get(str(cue.index), {})
        old_candidate = _clean_translation(old.get("translation_zh", ""))
        old_checkpoint_exact = (
            old.get("source_text") == source
            and old.get("start") == f"{cue.start:.3f}"
            and old.get("end") == f"{cue.end:.3f}"
            and old.get("context_hash") == context_hash
            and old.get("request_hash") == req_key
            and old.get("status") == "translated"
            and bool(old_candidate)
            and not translation_quality_issue(source, old_candidate, source_lang)
        )
        row: dict[str, Any] = {
            "cue_index": str(cue.index), "start": f"{cue.start:.3f}", "end": f"{cue.end:.3f}",
            "source_text": source, "translation_zh": "", "status": "pending", "error": "",
            "attempts": "0", "context_hash": context_hash, "request_hash": req_key,
            "quality_check": "not_checked",
            "repair_reasons": "；".join(repair_reasons.get(cue.index, [])),
        }
        if not source:
            row.update(status="skipped_empty", quality_check="empty_source")
            reuse_counts["skipped_empty"] += 1
        elif all(not ch.isalnum() and not ("\u3040" <= ch <= "\u30ff") and not ("\uac00" <= ch <= "\ud7a3") and not ("\u3400" <= ch <= "\u9fff") for ch in source):
            row.update(translation_zh=source, status="skipped_nontext", quality_check="punctuation_or_symbols_only")
            reuse_counts["skipped_nontext"] += 1
        elif source_lang == "ko" and not old_checkpoint_exact and (contextual := _translate_korean_contextual(source, context)) is not None:
            # Context-sensitive short-cue rules run before model/cache reuse so a
            # known ambiguous interjection is not accepted with a stale wrong sense.
            translation, rule_name = contextual
            row.update(translation_zh=translation, status="translated", attempts="0(context-rule)",
                       quality_check=rule_name)
            reuse_counts["korean_context_rule"] += 1
        elif source_lang == "ko" and not old_checkpoint_exact and (vocalization := _translate_korean_vocalization(source)) is not None:
            # A deterministic, narrowly scoped rendering avoids false failures
            # when a small translator simply echoes standalone vocalizations.
            # The source subtitle remains unchanged in the Korean/bilingual file.
            row.update(translation_zh=vocalization, status="translated", attempts="0(rule)",
                       quality_check="builtin_korean_vocalization")
            reuse_counts["korean_rule"] += 1
        else:
            should_translate = forced_targets is None or cue.index in forced_targets
            # First reuse a prior unified-engine row, but only under exact text,
            # timestamps, context, model and settings.
            reusable = (
                old.get("source_text") == source
                and old.get("start") == f"{cue.start:.3f}"
                and old.get("end") == f"{cue.end:.3f}"
                and old.get("context_hash") == context_hash
                and old.get("request_hash") == req_key
                and old.get("status") == "translated"
                and bool(str(old.get("translation_zh", "")).strip())
            )
            if should_translate and reusable:
                candidate = _clean_translation(old.get("translation_zh", ""))
                issue = translation_quality_issue(source, candidate, source_lang)
                if not issue:
                    row.update(translation_zh=candidate, status="translated", attempts=old.get("attempts", "0(resume)"), quality_check="reused_exact_checkpoint")
                    reuse_counts["checkpoint"] += 1
                else:
                    pending.append(pos)
            elif should_translate and str(cache.get(req_key, "")).strip():
                candidate = _clean_translation(str(cache[req_key]))
                issue = translation_quality_issue(source, candidate, source_lang)
                if not issue:
                    row.update(translation_zh=candidate, status="translated", attempts="0(cache)", quality_check="reused_exact_context_cache")
                    reuse_counts["cache"] += 1
                else:
                    pending.append(pos)
            elif should_translate:
                pending.append(pos)
            else:
                # In repair-only mode, an already-valid QA translation is seeded
                # here; missing/invalid rows are marked for repair by caller.
                candidate = _clean_translation(seed_translations.get(cue.index, ""))
                issue = translation_quality_issue(source, candidate, source_lang) if candidate else "missing_translation"
                if candidate and not issue:
                    row.update(translation_zh=candidate, status="translated", attempts="0(existing-QA)", quality_check="preserved_valid_QA_translation")
                    reuse_counts["seeded_existing"] += 1
                else:
                    # Missing source/text cannot be safely inferred from context.
                    row.update(status="failed", error="No valid existing translation and cue was not selected for repair", quality_check=issue)
        rows.append(row)

    _write_csv(checkpoint, rows)
    server = None
    runtime = {"server_started": False, "server_start_seconds": 0.0,
               "translation_requests": 0, "used_test_translator": bool(translation_callable),
               "pending_before_start": len(pending), "reuse_counts": dict(reuse_counts),
               "service_error": "", "failure_reason_counts": {}, "failure_examples": []}
    print(
        f"[{LANGS[source_lang]}→简体中文] 恢复检查：字幕 {len(cues)} 条；"
        f"精确检查点复用 {reuse_counts['checkpoint']}；语境缓存复用 {reuse_counts['cache']}；"
        f"韩语语境规则处理 {reuse_counts['korean_context_rule']}；独立语气词规则处理 {reuse_counts['korean_rule']}；"
        f"空字幕跳过 {reuse_counts['skipped_empty']}；"
        f"纯符号跳过 {reuse_counts['skipped_nontext']}；待提交模型请求 {len(pending)}。",
        flush=True,
    )
    try:
        if pending and translation_callable is None:
            import plamo_local
            server = plamo_local.start_server(
                llama_exe, translation_model, translation_dir / "plamo_server.log",
                ctx_size=int(llama_context_size), gpu_layers=int(llama_gpu_layers),
                startup_timeout=float(startup_timeout),
                threads=max(1, int(os.environ.get("ASR_LLAMA_THREADS", os.environ.get("ASR_THREADS", "8")))),
            )
            runtime["server_started"] = True
            runtime["server_start_seconds"] = float(getattr(server, "startup_seconds", 0.0) or 0.0)
        for position in pending:
            cue = cues[position]
            row = rows[position]
            context = _context(cues, position, width)
            last_error = ""
            last_quality_issue = ""
            accepted = ""
            attempts = 0
            for attempt in range(1, max(1, int(max_retries)) + 1):
                attempts = attempt
                runtime["translation_requests"] += 1
                try:
                    retrying_korean_echo = (
                        source_lang == "ko" and attempt > 1 and bool(last_quality_issue)
                        and (last_quality_issue == "unchanged_source_text"
                             or last_quality_issue.startswith("korean_hangul_remaining"))
                    )
                    attempt_context = (
                        _korean_retry_context(cue.text, context, attempt)
                        if retrying_korean_echo else context
                    )
                    if translation_callable is not None:
                        candidate = translation_callable(cue.text.strip(), attempt_context, source_lang)
                    else:
                        candidate = plamo_local.translate_one(
                            server, cue.text.strip(), target_lang=target_lang,
                            source_lang=source_lang, context=attempt_context, timeout=float(request_timeout),
                            strict=retrying_korean_echo,
                        )
                    candidate = _clean_translation(candidate)
                    issue = translation_quality_issue(cue.text, candidate, source_lang)
                    if issue:
                        last_quality_issue = issue
                        raise ValueError(f"Translation quality guard rejected output: {issue}")
                    last_quality_issue = ""
                    accepted = candidate
                    break
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"[:1200]
                if attempt < max_retries:
                    time.sleep(min(0.5 * (2 ** (attempt - 1)), 2.0))
            if accepted:
                row.update(translation_zh=accepted, status="translated", error="", attempts=str(attempts), quality_check="passed")
                cache[ str(row["request_hash"]) ] = accepted
                _atomic_json(cache_path, cache)
            else:
                row.update(status="failed", error=last_error or "translation_failed", attempts=str(attempts), quality_check="failed_or_source_echo")
            _write_csv(checkpoint, rows)
            done = sum(1 for item in rows if item.get("status") in {"translated", "skipped_empty", "skipped_nontext"})
            print(f"[{LANGS[source_lang]}→简体中文] {done}/{len(cues)}；当前字幕 {cue.index}/{len(cues)}；{row['status']}", flush=True)
    except Exception as exc:
        # Preserve checkpoints and return a diagnosable partial status rather than
        # replacing completed cues or losing the current task state.
        runtime["service_error"] = f"{type(exc).__name__}: {exc}"[:2000]
        for position in pending:
            if rows[position].get("status") == "pending":
                rows[position].update(status="failed", error=f"{type(exc).__name__}: {exc}"[:1200], quality_check="translation_service_error")
        _write_csv(checkpoint, rows)
    finally:
        if server is not None:
            try:
                import plamo_local
                plamo_local.stop_server(server)
            except Exception:
                pass

    _write_csv(checkpoint, rows)
    counts = _status_counts(rows)
    accepted_statuses = {"translated", "skipped_empty", "skipped_nontext"}
    completed = sum(counts.get(status, 0) for status in accepted_statuses)
    missing = len(cues) - completed
    failed_rows = [row for row in rows if row.get("status") not in accepted_statuses]
    failure_counts: dict[str, int] = {}
    for row in failed_rows:
        error = str(row.get("error", "")).strip() or str(row.get("status", "unknown"))
        # Group by stable first-line error text to keep the report readable.
        group = error.splitlines()[0][:180]
        failure_counts[group] = failure_counts.get(group, 0) + 1
    runtime["failure_reason_counts"] = dict(sorted(failure_counts.items(), key=lambda item: (-item[1], item[0])))
    runtime["failure_examples"] = [
        {"cue_index": row.get("cue_index", ""), "start": row.get("start", ""),
         "end": row.get("end", ""), "status": row.get("status", ""),
         "source_text": str(row.get("source_text", ""))[:180],
         "error": str(row.get("error", ""))[:500]}
        for row in failed_rows[:15]
    ]
    elapsed = round(time.monotonic() - started, 3)
    _save_manifest(manifest_path, "completed" if missing == 0 else "partial", identity,
                   cue_count=len(cues), translated_or_skipped=completed,
                   missing_translation_cues=missing, translation_status_counts=counts,
                   translation_checkpoint=str(checkpoint), translation_cache=str(cache_path),
                   runtime=runtime, elapsed_seconds=elapsed)
    report_lines = [
        "统一多语言字幕翻译报告", "=" * 64,
        f"引擎版本：{ENGINE_VERSION}", f"源语言：{source_lang} ({LANGS[source_lang]})", f"目标语言：{target_lang}",
        f"字幕总数：{len(cues)}", f"完成/跳过：{completed}", f"失败/待翻译：{missing}",
        f"状态统计：{json.dumps(counts, ensure_ascii=False, sort_keys=True)}",
        f"本次启动 PLaMo：{runtime['server_started']}", f"本次模型请求尝试数：{runtime['translation_requests']}",
        f"启动前待翻译：{runtime['pending_before_start']}",
        f"检查点/缓存复用统计：{json.dumps(runtime['reuse_counts'], ensure_ascii=False, sort_keys=True)}",
        f"翻译服务启动错误：{runtime['service_error'] or '无'}",
        f"失败原因分组：{json.dumps(runtime['failure_reason_counts'], ensure_ascii=False, sort_keys=True)}",
        f"失败字幕示例：{json.dumps(runtime['failure_examples'], ensure_ascii=False)}",
        f"逐条检查点：{checkpoint}", f"语境精确缓存：{cache_path}", f"PLaMo 日志：{translation_dir / 'plamo_server.log'}", f"总耗时：{elapsed:.3f}s",
        "中文译文不含语言前缀；双语字幕固定中文在上、原文在下。",
        "语种残留检查为保守启发式，不等于人工语义审校。",
    ]
    _atomic_text(report_path, "\n".join(report_lines) + "\n")
    return {
        "status": "completed" if missing == 0 else "partial", "identity": identity,
        "cue_count": len(cues), "translated_cues": completed, "missing_translation_cues": missing,
        "translation_status_counts": counts, "translation_checkpoint": str(checkpoint),
        "translation_cache": str(cache_path), "translation_report": str(report_path),
        "translation_dir": str(translation_dir), "runtime": runtime, "elapsed_seconds": elapsed,
        "rows": rows,
    }


def _final_source_pipeline(*, media_path: Path, source_srt: Path, output_root: Path,
                           source_lang: str, llama_exe: Path, translation_model: Path,
                           target_lang: str = "zh-hans", context_cues: int = 2,
                           llama_context_size: int = 8192, llama_gpu_layers: int = 99,
                           startup_timeout: float = 180.0, request_timeout: float = 180.0,
                           max_retries: int = 3, translation_enabled: bool = True,
                           seed_dirs: tuple[Path, ...] | list[Path] = ()) -> dict[str, Any]:
    media_path, source_srt = Path(media_path).resolve(), Path(source_srt).resolve()
    if not source_srt.is_file() or source_srt.stat().st_size < 10:
        raise FileNotFoundError(f"Final {LANGS[source_lang]} source SRT is missing or empty: {source_srt}")
    cues = parse_srt(source_srt)
    output_root.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(media_path)
    suffix = {"en": "", "ja": "_ja", "ko": "_ko"}[source_lang]
    source_out = output_root / f"{stem}{suffix}_repaired.srt"
    chinese_out = output_root / f"{stem}_zh_repaired.srt"
    bilingual_out = output_root / f"{stem}_bilingual_repaired.srt"
    if source_srt.resolve() != source_out.resolve():
        _copy_atomic(source_srt, source_out)
    if not translation_enabled:
        return {"status": "translation_disabled_by_user", "repaired_srt": str(source_out),
                "source_srt": str(source_out), "chinese_srt": "", "bilingual_srt": "",
                "cue_count": len(cues), "translation_enabled": False}
    language_dir = {"en": "repaired_translation", "ja": "japanese_translation", "ko": "korean_translation"}[source_lang]
    translation_dir = output_root / language_dir
    auto_enabled = os.environ.get("ASR_TRANSLATION_AUTO_REPAIR", "1").strip().lower() not in {"0", "off", "false", "no"}
    try:
        auto_rounds = max(0, min(8, int(os.environ.get("ASR_TRANSLATION_AUTO_REPAIR_ROUNDS", "3")))) if auto_enabled else 0
    except ValueError:
        auto_rounds = 3 if auto_enabled else 0
    attempt_history: list[dict[str, Any]] = []
    result: dict[str, Any] = {}
    current_timeout = float(request_timeout)
    current_retries = max(1, int(max_retries))
    for attempt in range(auto_rounds + 1):
        try:
            result = _run_translation_engine(
                cues=cues, source_lang=source_lang, target_lang=target_lang,
                translation_dir=translation_dir, llama_exe=llama_exe,
                translation_model=translation_model, context_cues=context_cues,
                llama_context_size=llama_context_size, llama_gpu_layers=llama_gpu_layers,
                startup_timeout=startup_timeout, request_timeout=current_timeout, max_retries=current_retries,
                seed_translations=None, forced_targets=None,
                seed_cache_dirs=seed_dirs,
            )
        except Exception as exc:
            # Persist a failed row for every cue even when the translation engine
            # fails before its own checkpoint writer runs. The next identical
            # invocation will re-evaluate these rows, while the output subtitles
            # retain explicit placeholders instead of silently losing progress.
            error_text = f"{type(exc).__name__}: {exc}"
            failed_rows = [{
                "cue_index": str(cue.index), "start": f"{cue.start:.3f}",
                "end": f"{cue.end:.3f}", "source_text": cue.text,
                "translation_zh": "", "status": "failed", "error": error_text,
                "attempts": "0", "context_hash": "", "request_hash": "",
                "quality_check": "engine_exception", "repair_reasons": "translation_engine_exception",
            } for cue in cues]
            translation_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = translation_dir / "translation_progress.csv"
            report_file = translation_dir / "translation_report.txt"
            _write_csv(checkpoint_path, failed_rows)
            _atomic_text(report_file, "\n".join([
                "统一多语言字幕翻译报告", "=" * 64,
                f"源语言：{source_lang}", f"异常：{error_text}",
                f"待补译：{len(cues)} / {len(cues)}",
                f"逐条检查点：{checkpoint_path}",
                "本轮翻译引擎在完成内部记录前发生异常；所有字幕已登记为失败，后续相同命令会重试。",
            ]) + "\n")
            result = {
                "status": "partial", "cue_count": len(cues), "translated_cues": 0,
                "missing_translation_cues": len(cues), "translation_status_counts": {"failed": len(cues)},
                "translation_checkpoint": str(checkpoint_path),
                "translation_report": str(report_file),
                "translation_dir": str(translation_dir), "runtime": {
                    "service_error": error_text,
                    "failure_reason_counts": {"translation_engine_exception": len(cues)},
                    "failure_examples": [error_text],
                }, "rows": failed_rows, "elapsed_seconds": 0.0,
            }
        missing_now = int(result.get("missing_translation_cues", len(cues)) or 0)
        runtime_now = result.get("runtime", {}) if isinstance(result.get("runtime"), dict) else {}
        failure_reasons = runtime_now.get("failure_reason_counts", {}) if isinstance(runtime_now, dict) else {}
        attempt_history.append({
            "attempt": attempt + 1, "status": result.get("status", "partial"),
            "missing_translation_cues": missing_now,
            "request_timeout_seconds": round(current_timeout, 3),
            "max_retries_per_cue": current_retries,
            "failure_reason_counts": failure_reasons,
        })
        if result.get("status") != "partial" or missing_now <= 0 or attempt >= auto_rounds:
            break
        # Automatic diagnosis is based on the engine's quality/error categories.
        # Each round starts a fresh local server and reuses only exact successful checkpoints.
        reason_text = " ".join(str(k).lower() for k in (failure_reasons or {}))
        if any(term in reason_text for term in ("timeout", "timed out", "deadline")):
            current_timeout = min(900.0, current_timeout * 1.5)
            diagnosis = "请求超时：延长单条请求等待时间后重试"
        elif any(term in reason_text for term in ("connection", "server", "启动", "refused")):
            current_timeout = min(900.0, current_timeout * 1.25)
            diagnosis = "翻译服务异常：重启本地 PLaMo 服务并重试失败条目"
        elif any(term in reason_text for term in ("source_echo", "echo", "quality", "suspected")):
            current_retries += 2
            diagnosis = "译文质量/原文回显未通过：增加失败字幕重试次数并重新执行质量检查"
        else:
            current_timeout = min(900.0, current_timeout * 1.25)
            current_retries += 1
            diagnosis = "其他失败或缺失：保留成功检查点，重试未通过字幕"
        print(f"[翻译自动诊断] 第 {attempt + 1} 轮：仍有 {missing_now} 条未通过。诊断：{diagnosis}。下一轮只处理失败/可疑条目。", flush=True)
        time.sleep(1.0)
    rows = result.pop("rows", [])
    by_id = {int(row["cue_index"]): row for row in rows}
    zh_bodies: dict[int, str] = {}
    bi_bodies: dict[int, str] = {}
    missing = 0
    for cue in cues:
        row = by_id.get(cue.index, {})
        status = str(row.get("status", ""))
        translation = _clean_translation(row.get("translation_zh", "")) if status in {"translated", "skipped_nontext"} else ""
        if not translation and cue.text.strip():
            translation = "【中文译文待生成】"
            missing += 1
        source_text = _clean_source(cue.text, source_lang)
        zh_bodies[cue.index] = translation
        bi_bodies[cue.index] = translation + (("\n" + source_text) if source_text else "")
    _write_srt_bodies(chinese_out, cues, zh_bodies)
    _write_srt_bodies(bilingual_out, cues, bi_bodies)
    deliverable_validation = _validate_final_translation_outputs(cues, chinese_out, bilingual_out, source_lang)
    validation_failed_ids = {
        int(row.get("cue_index", 0)) for row in deliverable_validation.get("failed_cues", [])
        if int(row.get("cue_index", 0)) > 0
    }
    if deliverable_validation.get("status") != "completed":
        # If the translation ledger and the produced SRT disagree, the deliverable
        # audit wins: do not mark a broken/placeholder bilingual file as complete.
        missing = max(missing, len(validation_failed_ids) or 1)
    result.update({
        "status": "completed" if missing == 0 and deliverable_validation.get("status") == "completed" else "partial",
        "repaired_srt": str(source_out), "source_srt": str(source_out),
        "chinese_srt": str(chinese_out), "bilingual_srt": str(bilingual_out),
        "translated_cues": max(0, len(cues) - missing),
        "missing_translation_cues": missing, "cue_count": len(cues),
        "deliverable_validation": deliverable_validation,
        "translation_enabled": True,
        "auto_repair_enabled": auto_enabled,
        "auto_repair_round_limit": auto_rounds,
        "auto_repair_attempts": attempt_history,
    })
    # Add diagnosis rounds to the human-readable report without overwriting the
    # lower-level per-cue failure and timing detail.
    report_path = Path(str(result.get("translation_report") or (translation_dir / "translation_report.txt")))
    if report_path.is_file():
        try:
            with report_path.open("a", encoding="utf-8") as handle:
                handle.write("\n自动诊断/补译轮次：\n")
                handle.write(json.dumps(attempt_history, ensure_ascii=False, indent=2) + "\n")
                handle.write(f"最终未通过字幕：{missing}/{len(cues)}\n")
                handle.write("最终字幕文件完整性检查：\n")
                handle.write(json.dumps(result.get("deliverable_validation", {}), ensure_ascii=False, indent=2) + "\n")
        except OSError:
            pass
    return result


def run_repaired_bilingual_translation(*, media_path: Path, repaired_srt: Path, output_root: Path,
                                       llama_exe: Path, translation_model: Path,
                                       target_lang: str = "zh-hans", context_cues: int = 2,
                                       llama_context_size: int = 8192, llama_gpu_layers: int = 99,
                                       seed_dirs: Any = (), translation_enabled: bool = True,
                                       startup_timeout: float = 180.0, request_timeout: float = 180.0,
                                       ) -> dict[str, Any]:
    """English V2.12-compatible API; safe exact-context QA cache entries may be reused."""
    return _final_source_pipeline(
        media_path=media_path, source_srt=repaired_srt, output_root=output_root,
        source_lang="en", llama_exe=llama_exe, translation_model=translation_model,
        target_lang=target_lang, context_cues=context_cues,
        llama_context_size=llama_context_size, llama_gpu_layers=llama_gpu_layers,
        startup_timeout=startup_timeout, request_timeout=request_timeout,
        translation_enabled=translation_enabled, seed_dirs=seed_dirs,
    )


def run_repaired_japanese_translation(*, media_path: Path, source_srt: Path, output_root: Path,
                                      llama_exe: Path, translation_model: Path,
                                      target_lang: str = "zh-hans", context_cues: int = 2,
                                      llama_context_size: int = 8192, llama_gpu_layers: int = 99,
                                      startup_timeout: float = 180.0, request_timeout: float = 180.0,
                                      max_retries: int = 3, translation_enabled: bool = True) -> dict[str, Any]:
    """Translate the locked Japanese source transcript once and write Chinese-first subtitles."""
    return _final_source_pipeline(
        media_path=media_path, source_srt=source_srt, output_root=output_root,
        source_lang="ja", llama_exe=llama_exe, translation_model=translation_model,
        target_lang=target_lang, context_cues=context_cues,
        llama_context_size=llama_context_size, llama_gpu_layers=llama_gpu_layers,
        startup_timeout=startup_timeout, request_timeout=request_timeout,
        max_retries=max_retries, translation_enabled=translation_enabled,
    )


def run_repaired_korean_translation(*, media_path: Path, source_srt: Path, output_root: Path,
                                    llama_exe: Path, translation_model: Path,
                                    target_lang: str = "zh-hans", context_cues: int = 2,
                                    llama_context_size: int = 8192, llama_gpu_layers: int = 99,
                                    startup_timeout: float = 180.0, request_timeout: float = 180.0,
                                    max_retries: int = 3) -> dict[str, Any]:
    """Backward-compatible Korean workflow API; implementation lives here."""
    return _final_source_pipeline(
        media_path=media_path, source_srt=source_srt, output_root=output_root,
        source_lang="ko", llama_exe=llama_exe, translation_model=translation_model,
        target_lang=target_lang, context_cues=context_cues,
        llama_context_size=llama_context_size, llama_gpu_layers=llama_gpu_layers,
        startup_timeout=startup_timeout, request_timeout=request_timeout,
        max_retries=max_retries,
    )


def _split_bilingual_cue(cue: Cue) -> tuple[str, str]:
    lines = [line.strip() for line in cue.text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return "", ""
    return _clean_translation(lines[0]), "\n".join(lines[1:]).strip()


def repair_existing_qa_translations(*, run_dir: Path, bilingual_srt: Path,
                                    llama_exe: Path, translation_model: Path,
                                    context_cues: int = 2, llama_context_size: int = 8192,
                                    llama_gpu_layers: int = 99, retries: int = 3,
                                    timeout: float = 180.0, startup_timeout: float = 180.0,
                                    max_cues: int = 0, cue_ids: set[int] | None = None,
                                    no_resume: bool = False) -> dict[str, Any]:
    """Japanese QA repair mode: translate only failed/suspected entries."""
    run_dir, bilingual_srt = Path(run_dir).resolve(), Path(bilingual_srt).resolve()
    if not run_dir.is_dir() or not bilingual_srt.is_file():
        raise FileNotFoundError("Japanese QA run directory or bilingual SRT not found")
    cues = parse_srt(bilingual_srt)
    csv_by_id = {str(row.get("cue_index", "")): row for row in _read_csv(run_dir / "translations_zh.csv")}
    source_map: dict[int, str] = {}
    good_translations: dict[int, str] = {}
    reasons: dict[int, list[str]] = {}

    def add_reason(index: int, reason: str) -> None:
        reasons.setdefault(index, [])
        if reason not in reasons[index]:
            reasons[index].append(reason)

    for cue in cues:
        current_translation, source_from_bilingual = _split_bilingual_cue(cue)
        csv_row = csv_by_id.get(str(cue.index), {})
        source = source_from_bilingual or str(csv_row.get("source_text", "")).strip()
        source_map[cue.index] = source
        candidate = str(csv_row.get("translation_zh", "")).strip() if str(csv_row.get("status", "")).lower() == "translated" else current_translation
        issue = translation_quality_issue(source, candidate, "ja") if candidate and source else "missing_translation"
        if source and candidate and not is_placeholder(candidate) and not issue:
            good_translations[cue.index] = candidate
        status = str(csv_row.get("status", "")).strip().lower()
        if status in FAIL_STATUSES:
            add_reason(cue.index, f"translations_zh.csv:{status}")
        if is_placeholder(current_translation):
            add_reason(cue.index, "bilingual_srt_placeholder")
        elif source and issue:
            add_reason(cue.index, f"bilingual_srt_suspected:{issue}")

    for file_name in ("translation_failures.csv", "translation_suspects.csv"):
        for row in _read_csv(run_dir / file_name):
            try:
                index = int(str(row.get("cue_index", "")).strip())
            except ValueError:
                continue
            status = str(row.get("status", "")).strip().lower()
            if file_name == "translation_suspects.csv" or status in FAIL_STATUSES:
                if index in source_map:
                    add_reason(index, f"{file_name}:{status or 'listed'}")

    targets = {idx for idx in reasons if source_map.get(idx, "").strip()}
    if cue_ids is not None:
        targets &= cue_ids
    if max_cues > 0:
        targets = set(sorted(targets)[:max_cues])
    # Ensure the selected target only uses a source block that can be aligned.
    if not targets:
        print("Japanese QA repair: no failed/suspected translations found; preserving existing bilingual SRT.")

    work_dir = run_dir / "jp_translation_repair"
    work_dir.mkdir(parents=True, exist_ok=True)
    if no_resume:
        (work_dir / "translation_progress.csv").unlink(missing_ok=True)
        (work_dir / "translation_manifest.json").unlink(missing_ok=True)
    # Use source-only cue objects for translation context. Adjacent Japanese cues,
    # not the bilingual text, are supplied to the translation model.
    source_cues = [Cue(c.index, c.original_id, c.start, c.end, source_map[c.index]) for c in cues]
    result = _run_translation_engine(
        cues=source_cues, source_lang="ja", target_lang="zh-hans", translation_dir=work_dir,
        llama_exe=llama_exe, translation_model=translation_model, context_cues=context_cues,
        llama_context_size=llama_context_size, llama_gpu_layers=llama_gpu_layers,
        startup_timeout=startup_timeout, request_timeout=timeout, max_retries=retries,
        seed_translations=good_translations, forced_targets=targets, repair_reasons=reasons,
    )
    rows = result.pop("rows")
    by_id = {int(row["cue_index"]): row for row in rows}
    chinese_bodies: dict[int, str] = {}
    bilingual_bodies: dict[int, str] = {}
    repair_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    missing = 0
    for original_cue in cues:
        source = source_map[original_cue.index]
        row = by_id.get(original_cue.index, {})
        translation = _clean_translation(row.get("translation_zh", "")) if row.get("status") == "translated" else ""
        if not translation and original_cue.index not in targets:
            translation = good_translations.get(original_cue.index, "")
        if not translation and source:
            translation = "【中文译文待生成】"
            missing += 1
        chinese_bodies[original_cue.index] = translation
        clean_source = _clean_source(source, "ja")
        bilingual_bodies[original_cue.index] = translation + (("\n" + clean_source) if clean_source else "")
        csv_row = {k: row.get(k, "") for k in ("cue_index", "start", "end", "source_text", "translation_zh", "status", "error", "attempts", "quality_check", "repair_reasons")}
        all_rows.append(csv_row)
        if original_cue.index in targets:
            repair_rows.append(csv_row)
    stem = bilingual_srt.stem
    bilingual_out = run_dir / f"{stem}_repaired.srt"
    if stem == "final_bilingual_original_zh":
        chinese_name = "final_translation_zh_repaired.srt"
    elif stem == "bilingual_original_zh":
        chinese_name = "translation_zh_repaired.srt"
    else:
        chinese_name = f"{stem.replace('bilingual', 'translation')}_repaired.srt"
    chinese_out = run_dir / chinese_name
    _write_srt_bodies(chinese_out, cues, chinese_bodies)
    _write_srt_bodies(bilingual_out, cues, bilingual_bodies)
    _write_csv(run_dir / "translations_zh_repaired.csv", all_rows)
    _write_csv(run_dir / "translation_repair_results.csv", repair_rows)
    report_path = work_dir / "translation_repair_report.txt"
    _atomic_text(report_path, "\n".join([
        "日文 QA 翻译补漏报告", "=" * 64,
        f"QA 运行目录：{run_dir}", f"输入双语字幕：{bilingual_srt}",
        f"修复后双语字幕：{bilingual_out}", f"修复后中文字幕：{chinese_out}",
        f"目标条数：{len(targets)}", f"剩余待翻译/失败：{missing}",
        f"翻译报告：{result.get('translation_report', '')}",
        f"逐条进度：{result.get('translation_checkpoint', '')}",
        "本模式只重试 QA 失败、占位符或疑似日文残留条目；原始 QA 文件保持不变。",
    ]) + "\n")
    result.update({"status": "completed" if missing == 0 else "partial",
                   "bilingual_srt": str(bilingual_out), "chinese_srt": str(chinese_out),
                   "repair_report": str(report_path), "target_cues": len(targets),
                   "missing_translation_cues": missing})
    return result


def parse_ids(raw: str | None) -> set[int] | None:
    if not raw:
        return None
    return {int(piece.strip()) for piece in raw.split(",") if piece.strip()}


def japanese_repair_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="统一多语言引擎：只补译已有日文 QA run 中失败/疑似漏译字幕")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--bilingual-srt", default=None)
    parser.add_argument("--llama-exe", default=r"C:\ASR\llama-vulkan-x64\llama.exe")
    parser.add_argument("--model", default=r"C:\ASR\crispasr-vulkan\models\plamo-3-translate-0.8b-Q4_K_M.gguf")
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--context-cues", type=int, default=2)
    parser.add_argument("--max-cues", type=int, default=0)
    parser.add_argument("--cue-ids", default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir).expanduser().resolve()
    bilingual = Path(args.bilingual_srt).expanduser().resolve() if args.bilingual_srt else None
    if bilingual is None:
        bilingual = next((p for p in (run_dir / "bilingual_original_zh.srt", run_dir / "final_bilingual_original_zh.srt") if p.is_file()), None)
    if bilingual is None:
        print("ERROR: 找不到 QA 双语 SRT。", file=sys.stderr)
        return 2
    try:
        result = repair_existing_qa_translations(
            run_dir=run_dir, bilingual_srt=bilingual, llama_exe=Path(args.llama_exe),
            translation_model=Path(args.model), context_cues=args.context_cues,
            llama_context_size=args.ctx_size, llama_gpu_layers=args.gpu_layers,
            retries=args.retries, timeout=args.timeout, startup_timeout=args.startup_timeout,
            max_cues=args.max_cues, cue_ids=parse_ids(args.cue_ids), no_resume=args.no_resume,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"日文修复版双语字幕：{result.get('bilingual_srt', '')}")
    print(f"日文修复版中文字幕：{result.get('chinese_srt', '')}")
    print(f"补译报告：{result.get('repair_report', '')}")
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__" and "--run-dir" in sys.argv:
    raise SystemExit(japanese_repair_cli())
