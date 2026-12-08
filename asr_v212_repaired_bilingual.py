#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build repaired English, repaired Chinese, and repaired bilingual SRT outputs.

This is a translation-only finalization stage. It never reruns Parakeet or Rumble.
It consumes the V2.10 evidence-gated repaired English SRT, reuses PLaMo request
cache / cue checkpoints from the completed QA run when the exact cue and context
match, and checkpoints new translations per cue for safe resumption.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from audio_srt_qa import (
    Cue,
    clean_source_language_prefix,
    clean_translation_prefix,
    parse_srt,
    safe_media_stem,
    write_srt,
)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")
    temp.replace(path)


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except Exception:
        return []


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["cue_index", "start", "end", "source_text", "translation_zh",
              "status", "error", "attempts", "quality_check"]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _file_identity(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"path": ""}
    try:
        resolved = path.expanduser().resolve()
        stat = resolved.stat()
        return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    except OSError:
        return {"path": str(path), "missing": True}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _seed_translation_state(translation_dir: Path, seed_dirs: Iterable[Path]) -> None:
    """Bring forward exact-cue progress and request-cache entries from the QA run."""
    translation_dir.mkdir(parents=True, exist_ok=True)
    dirs = [p for p in seed_dirs if p and p.is_dir()]

    # Do not copy QA translation_progress.csv directly: that file does not encode
    # neighbouring context, and a repaired adjacent cue can change the meaning of
    # an otherwise unchanged line. We only import request-cache entries below;
    # their keys include the exact context string and are therefore safe to reuse.

    # Merge all exact request-cache keys. Newer QA folders are considered later;
    # the helper's existing cache wins so its own completed repair work is kept.
    merged: dict[str, str] = {}
    cache_files = [folder / "plamo_translation_cache.json" for folder in dirs]
    cache_files = [p for p in cache_files if p.is_file()]
    cache_files.sort(key=lambda p: p.stat().st_mtime_ns)
    for candidate in cache_files:
        data = _read_json_dict(candidate)
        merged.update({str(k): str(v) for k, v in data.items() if isinstance(v, str)})
    own_cache = translation_dir / "plamo_translation_cache.json"
    if own_cache.is_file():
        merged.update({str(k): str(v) for k, v in _read_json_dict(own_cache).items() if isinstance(v, str)})
    if merged:
        _atomic_json(own_cache, merged)




def _translation_context(cues: list[Cue], pos: int, context_cues: int) -> str:
    left = max(0, pos - max(0, context_cues))
    right = min(len(cues), pos + max(0, context_cues) + 1)
    context_parts: list[str] = []
    for j in range(left, right):
        if j == pos:
            continue
        neighbor = str(cues[j].text or "").strip()
        if neighbor:
            relation = "前文" if j < pos else "后文"
            context_parts.append(f"{relation}：{neighbor}")
    return ("相邻字幕只作为语境参考，请只翻译当前输入字幕，不要把上下文一起翻译。\n" +
            "\n".join(context_parts)) if context_parts else ""


def _prime_checkpoint_from_exact_cache(
    cues: list[Cue], checkpoint_path: Path, cache_path: Path,
    *, target_lang: str, source_lang: str, context_cues: int,
) -> list[dict[str, str]]:
    """Materialize only cache hits whose text AND exact neighbour context match."""
    cache = _read_json_dict(cache_path)
    existing = _read_csv(checkpoint_path)
    by_id = {str(row.get("cue_index", "")): row for row in existing}
    try:
        from plamo_local import _cache_key, translation_quality_issue
    except Exception:
        _cache_key = None
        translation_quality_issue = None

    for pos, cue in enumerate(cues):
        cue_id = str(cue.index)
        src = str(cue.text or "").strip()
        if not src:
            by_id[cue_id] = {
                "cue_index": cue_id, "start": f"{cue.start:.3f}", "end": f"{cue.end:.3f}",
                "source_text": src, "translation_zh": "", "status": "skipped_empty",
                "error": "", "attempts": "0", "quality_check": "empty_source",
            }
            continue
        if all(not ch.isalnum() and not ("\u3040" <= ch <= "\u30ff") and not ("\u4e00" <= ch <= "\u9fff") for ch in src):
            by_id[cue_id] = {
                "cue_index": cue_id, "start": f"{cue.start:.3f}", "end": f"{cue.end:.3f}",
                "source_text": src, "translation_zh": src, "status": "skipped_nontext",
                "error": "", "attempts": "0", "quality_check": "punctuation_or_symbols_only",
            }
            continue
        context = _translation_context(cues, pos, context_cues)
        base_tokens = max(160, min(1024, len(src) * 8 + 96))
        key = _cache_key(src, target_lang, source_lang, context, False, base_tokens) if _cache_key else ""
        cached = str(cache.get(key, "")).strip() if key else ""
        cache_issue = translation_quality_issue(src, cached, source_lang, target_lang) if cached and translation_quality_issue else ""
        if cache_issue:
            cached = ""
        old = by_id.get(cue_id, {})
        old_matches = (str(old.get("source_text", "")) == src
                       and str(old.get("start", "")) == f"{cue.start:.3f}"
                       and str(old.get("end", "")) == f"{cue.end:.3f}"
                       and old.get("status") == "translated"
                       and bool(str(old.get("translation_zh", "")).strip()))
        if cached:
            by_id[cue_id] = {
                "cue_index": cue_id, "start": f"{cue.start:.3f}", "end": f"{cue.end:.3f}",
                "source_text": src, "translation_zh": cached, "status": "translated",
                "error": "", "attempts": "0(cache-context-exact)", "quality_check": "passed_cached_exact_context",
            }
        elif not old_matches:
            # A prior row without a context-aware request-cache hit is not reusable.
            by_id.pop(cue_id, None)

    ordered = [by_id[str(cue.index)] for cue in cues if str(cue.index) in by_id]
    _write_csv(checkpoint_path, ordered)
    return ordered

def _checkpoint_matches_all(cues: list[Cue], checkpoint_path: Path) -> tuple[bool, list[dict[str, str]]]:
    rows = _read_csv(checkpoint_path)
    by_id = {str(row.get("cue_index", "")): row for row in rows}
    reusable = {"translated", "skipped_empty", "skipped_nontext"}
    for cue in cues:
        row = by_id.get(str(cue.index))
        if not row:
            return False, rows
        if (str(row.get("source_text", "")) != str(cue.text or "").strip()
                or str(row.get("start", "")) != f"{cue.start:.3f}"
                or str(row.get("end", "")) != f"{cue.end:.3f}"
                or str(row.get("status", "")) not in reusable):
            return False, rows
        if row.get("status") == "translated" and not str(row.get("translation_zh", "")).strip():
            return False, rows
    return len(by_id) >= len(cues), rows


def _write_repaired_outputs(
    cues: list[Cue], rows: list[dict[str, str]],
    chinese_path: Path, bilingual_path: Path,
) -> dict[str, int]:
    rows_by_id = {str(row.get("cue_index", "")): row for row in rows}
    chinese_cues: list[Cue] = []
    bilingual_cues: list[Cue] = []
    missing = 0
    accepted_statuses = {"translated", "skipped_empty", "skipped_nontext"}
    for cue in cues:
        row = rows_by_id.get(str(cue.index), {})
        status = str(row.get("status", ""))
        translation = clean_translation_prefix(row.get("translation_zh", "")) if status in accepted_statuses else ""
        source = clean_source_language_prefix(cue.text)
        if status == "skipped_empty":
            translation = ""
        elif not translation:
            translation = "【中文译文待生成】"
            missing += 1
        chinese_cues.append(Cue(cue.index, cue.original_id, cue.start, cue.end, translation))
        bilingual_cues.append(Cue(
            cue.index, cue.original_id, cue.start, cue.end,
            translation + ("\n" + source if source else ""),
        ))
    write_srt(chinese_path, chinese_cues)
    write_srt(bilingual_path, bilingual_cues)
    return {"cue_count": len(cues), "missing_translation_cues": missing}


def _validate_repaired_outputs(
    source_cues: list[Cue], chinese_path: Path, bilingual_path: Path,
) -> dict[str, Any]:
    """Validate Chinese/bilingual SRT cue counts, timestamps, placeholders and line order."""
    errors: list[dict[str, Any]] = []
    try:
        zh_cues, zh_parse_errors, _ = parse_srt(chinese_path)
        bi_cues, bi_parse_errors, _ = parse_srt(bilingual_path)
    except Exception as exc:
        return {"status": "failed", "failed_cues": [{"cue_index": 0, "reason": f"parse_error:{type(exc).__name__}:{exc}"}]}
    if zh_parse_errors:
        errors.append({"cue_index": 0, "reason": f"chinese_parse_errors:{len(zh_parse_errors)}"})
    if bi_parse_errors:
        errors.append({"cue_index": 0, "reason": f"bilingual_parse_errors:{len(bi_parse_errors)}"})
    if len(zh_cues) != len(source_cues):
        errors.append({"cue_index": 0, "reason": f"chinese_cue_count_mismatch:{len(zh_cues)}/{len(source_cues)}"})
    if len(bi_cues) != len(source_cues):
        errors.append({"cue_index": 0, "reason": f"bilingual_cue_count_mismatch:{len(bi_cues)}/{len(source_cues)}"})

    placeholders = ("【中文译文待生成】", "【翻译失败", "[translation failed]", "[untranslated]")
    for pos, source in enumerate(source_cues):
        if pos >= len(zh_cues) or pos >= len(bi_cues):
            break
        zh, bi = zh_cues[pos], bi_cues[pos]
        if abs(zh.start - source.start) > 0.002 or abs(zh.end - source.end) > 0.002:
            errors.append({"cue_index": source.index, "reason": "chinese_timestamp_mismatch"})
        if abs(bi.start - source.start) > 0.002 or abs(bi.end - source.end) > 0.002:
            errors.append({"cue_index": source.index, "reason": "bilingual_timestamp_mismatch"})
        translated = clean_translation_prefix(zh.text)
        if source.text.strip() and (not translated or any(token in translated for token in placeholders)):
            errors.append({"cue_index": source.index, "reason": "missing_or_placeholder_chinese"})
        original = clean_source_language_prefix(source.text)
        expected = translated + ("\n" + original if original else "")
        if bi.text.strip() != expected.strip():
            errors.append({"cue_index": source.index, "reason": "bilingual_text_or_order_mismatch"})

    unique: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for row in errors:
        key = (int(row.get("cue_index", 0)), str(row.get("reason", "")))
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return {
        "status": "completed" if not unique else "failed",
        "source_cues": len(source_cues), "chinese_cues": len(zh_cues),
        "bilingual_cues": len(bi_cues), "failed_cues": unique[:100],
    }


def _count_statuses(rows: list[dict[str, str]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for row in rows:
        key = str(row.get("status") or "unknown")
        result[key] = result.get(key, 0) + 1
    return result


def run_repaired_bilingual_translation(
    *,
    media_path: Path,
    repaired_srt: Path,
    output_root: Path,
    llama_exe: Path,
    translation_model: Path,
    target_lang: str = "zh-hans",
    context_cues: int = 2,
    llama_context_size: int = 8192,
    llama_gpu_layers: int = 99,
    seed_dirs: Iterable[Path] = (),
    translation_enabled: bool = True,
    startup_timeout: float = 180.0,
    request_timeout: float = 180.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Create media-named repaired English, Chinese-only, and bilingual SRTs.

    Output names for ``Michaels.mp4``:
      Michaels_repaired.srt
      Michaels_zh_repaired.srt
      Michaels_bilingual_repaired.srt

    The English source is copied from V2.10's final_repaired.srt. Chinese is
    regenerated from that exact repaired source; the bilingual file puts Chinese
    first and English second, with no language-label prefixes.
    """
    started = time.monotonic()
    media_path = Path(media_path).expanduser().resolve()
    repaired_srt = Path(repaired_srt).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if not repaired_srt.is_file() or repaired_srt.stat().st_size < 20:
        raise FileNotFoundError(f"V2.10 repaired English SRT is missing or empty: {repaired_srt}")

    stem = safe_media_stem(media_path)
    english_out = output_root / f"{stem}_repaired.srt"
    chinese_out = output_root / f"{stem}_zh_repaired.srt"
    bilingual_out = output_root / f"{stem}_bilingual_repaired.srt"
    if repaired_srt.resolve() != english_out.resolve():
        temp_copy = english_out.with_name(english_out.name + ".tmp")
        shutil.copy2(repaired_srt, temp_copy)
        temp_copy.replace(english_out)

    cues, parse_errors, encoding = parse_srt(english_out)
    if parse_errors:
        preview = "; ".join(str(x.get("reason", "parse error")) for x in parse_errors[:5])
        raise ValueError(f"修复版英文 SRT 无法完整解析，拒绝生成错位双语字幕：{preview}")
    if not cues:
        raise ValueError("修复版英文 SRT 没有有效字幕条目。")

    translation_dir = output_root / "repaired_translation"
    translation_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = translation_dir / "repaired_translation_manifest.json"
    source_hash = _sha256(english_out)
    identity = {
        "media_path": str(media_path),
        "repaired_srt": {"path": str(english_out.resolve()), "size": english_out.stat().st_size},
        "repaired_srt_sha256": source_hash,
        "translation_model": _file_identity(Path(translation_model)),
        "llama_exe": _file_identity(Path(llama_exe)),
        "target_lang": target_lang,
        "source_lang": "en",
        "context_cues": max(0, int(context_cues)),
        "llama_context_size": int(llama_context_size),
        "llama_gpu_layers": int(llama_gpu_layers),
    }
    previous_manifest = _read_json_dict(manifest_path)
    if (previous_manifest.get("identity") == identity
            and previous_manifest.get("status") == "completed"
            and english_out.is_file() and chinese_out.is_file() and bilingual_out.is_file()):
        previous_manifest["resume_skipped"] = True
        previous_manifest["last_checked_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        _atomic_json(manifest_path, previous_manifest)
        return {
            **previous_manifest,
            "status": "completed",
            "repaired_srt": str(english_out),
            "chinese_srt": str(chinese_out),
            "bilingual_srt": str(bilingual_out),
            "translation_dir": str(translation_dir),
            "resume_skipped": True,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }

    if not translation_enabled:
        result = {
            "status": "translation_disabled_by_user",
            "identity": identity,
            "repaired_srt": str(english_out),
            "chinese_srt": "",
            "bilingual_srt": "",
            "translation_dir": str(translation_dir),
            "cue_count": len(cues),
            "translation_status_counts": {},
            "translation_enabled": False,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        _atomic_json(manifest_path, result)
        return result

    seed_list = list(seed_dirs)
    checkpoint = translation_dir / "translation_progress.csv"
    # A checkpoint belongs to one exact repaired SRT. Preserve an older checkpoint
    # for audit, but never mix its cue rows into a different repaired source.
    if checkpoint.is_file():
        prior_identity = previous_manifest.get("identity", {}) if isinstance(previous_manifest, dict) else {}
        prior_hash = str(prior_identity.get("repaired_srt_sha256", "")) if isinstance(prior_identity, dict) else ""
        if prior_identity != identity:
            archive_suffix = prior_hash[:10] if prior_hash else "unknown-source"
            archive = checkpoint.with_name(f"translation_progress_previous_{archive_suffix}.csv")
            if not archive.exists():
                shutil.copy2(checkpoint, archive)
            checkpoint.unlink()
    _seed_translation_state(translation_dir, seed_list)
    _atomic_json(manifest_path, {
        "version": 1,
        "status": "in_progress",
        "identity": identity,
        "translation_checkpoint": str(checkpoint),
        "translation_cache": str(translation_dir / "plamo_translation_cache.json"),
        "started_or_resumed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    })
    checkpoint_rows = _prime_checkpoint_from_exact_cache(
        cues, checkpoint, translation_dir / "plamo_translation_cache.json",
        target_lang=target_lang, source_lang="en", context_cues=max(0, int(context_cues)),
    )
    checkpoint_complete, checkpoint_rows = _checkpoint_matches_all(cues, checkpoint)
    session = None
    rows: list[dict[str, str]]
    translated: dict[int, str] = {}
    runtime = {"server_start_seconds": 0.0, "request_inference_seconds": 0.0,
               "actual_requests": 0, "used_existing_checkpoint_without_model": False}
    try:
        if checkpoint_complete:
            # Exact cue/time/text matches allow all translations to be reused without
            # starting llama.cpp. This is the normal fast path when only the bilingual
            # packaging step is being retried after an interruption.
            rows = checkpoint_rows
            runtime["used_existing_checkpoint_without_model"] = True
        else:
            import plamo_local
            session = plamo_local.start_server(
                Path(llama_exe), Path(translation_model), translation_dir / "plamo_repaired_translation.log",
                ctx_size=int(llama_context_size), gpu_layers=int(llama_gpu_layers),
                threads=max(1, int(os.environ.get("ASR_LLAMA_THREADS", os.environ.get("ASR_THREADS", "8")))),
                startup_timeout=float(startup_timeout),
            )
            runtime["server_start_seconds"] = float(getattr(session, "startup_seconds", 0.0) or 0.0)
            rows, translated = plamo_local.translate_cues(
                cues, session, translation_dir,
                target_lang=target_lang, source_lang="en",
                context_cues=max(0, int(context_cues)), max_cues=0,
                progress_every=25, max_retries=max(1, min(int(max_retries), 5)),
                request_timeout=max(10.0, float(request_timeout)),
            )
            runtime["request_inference_seconds"] = float(getattr(session, "inference_seconds", 0.0) or 0.0)
            runtime["actual_requests"] = int(getattr(session, "request_count", 0) or 0)
    finally:
        if session is not None:
            try:
                import plamo_local
                plamo_local.stop_server(session)
            except Exception:
                pass

    if not rows:
        rows = _read_csv(checkpoint)
    if not rows:
        raise RuntimeError("PLaMo 未生成可用翻译检查点。")
    # The adapter writes its checkpoint after each cue. Rewrite a stable CSV snapshot
    # for reporting, without modifying the source QA run's translation checkpoint.
    _write_csv(checkpoint, rows)
    status_counts = _count_statuses(rows)
    reusable_statuses = {"translated", "skipped_empty", "skipped_nontext"}
    successful = sum(status_counts.get(key, 0) for key in reusable_statuses)
    output_counts = _write_repaired_outputs(cues, rows, chinese_out, bilingual_out)
    output_validation = _validate_repaired_outputs(cues, chinese_out, bilingual_out)
    partial = (
        successful < len(cues) or len(rows) < len(cues)
        or int(output_counts.get("missing_translation_cues", 0)) > 0
        or output_validation.get("status") != "completed"
    )

    elapsed = max(0.0, time.monotonic() - started)
    timing_path = translation_dir / "repaired_translation_timing.json"
    timing_payload = _read_json_dict(timing_path)
    timing_payload.update({
        "version": 1,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "stage_wall_seconds_total": round(float(timing_payload.get("stage_wall_seconds_total", 0.0) or 0.0) + elapsed, 3),
        "last_stage_wall_seconds": round(elapsed, 3),
        "last_server_start_seconds": round(runtime["server_start_seconds"], 3),
        "last_request_inference_seconds": round(runtime["request_inference_seconds"], 3),
        "last_actual_requests": int(runtime["actual_requests"]),
        "used_existing_checkpoint_without_model": bool(runtime["used_existing_checkpoint_without_model"]),
    })
    _atomic_json(timing_path, timing_payload)

    report_path = translation_dir / "REPAIRED_BILINGUAL_TRANSLATION_REPORT.txt"
    report_lines = [
        "V2.12.2 修复版字幕翻译报告", "=" * 64,
        f"媒体：{media_path}", f"修复版英文源字幕：{english_out}",
        f"简体中文修复版：{chinese_out}", f"中英双语修复版（中文在上）：{bilingual_out}",
        f"字幕条数：{len(cues)}", f"SRT 读取编码：{encoding}",
        f"翻译状态：{'PARTIAL' if partial else 'COMPLETED'}",
        f"翻译状态统计：{json.dumps(status_counts, ensure_ascii=False, sort_keys=True)}",
        f"未生成译文字幕：{output_counts['missing_translation_cues']}",
        f"最终 SRT 文件完整性检查：{json.dumps(output_validation, ensure_ascii=False)}",
        f"PLaMo 本阶段模型启动：{runtime['server_start_seconds']:.3f}s",
        f"PLaMo 本阶段真实请求数：{runtime['actual_requests']}",
        f"PLaMo 本阶段请求耗时：{runtime['request_inference_seconds']:.3f}s",
        f"本阶段总墙钟时间：{elapsed:.3f}s",
        f"逐条断点文件：{checkpoint}", f"请求缓存：{translation_dir / 'plamo_translation_cache.json'}",
        "说明：翻译严格以修复版英文 SRT 为源。没有将修复前中文直接拼接到修复后英文。",
        "中文行在上，英文行在下；不添加语言标签。若出现待生成占位符，请查看翻译检查点和失败原因。",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8-sig")

    status = "partial" if partial else "completed"
    result = {
        "status": status,
        "identity": identity,
        "repaired_srt": str(english_out),
        "chinese_srt": str(chinese_out),
        "bilingual_srt": str(bilingual_out),
        "translation_dir": str(translation_dir),
        "translation_report": str(report_path),
        "translation_checkpoint": str(checkpoint),
        "translation_cache": str(translation_dir / "plamo_translation_cache.json"),
        "cue_count": len(cues),
        "translation_status_counts": status_counts,
        "missing_translation_cues": max(int(output_counts["missing_translation_cues"]), len({int(x.get("cue_index", 0)) for x in output_validation.get("failed_cues", []) if int(x.get("cue_index", 0)) > 0})),
        "output_validation": output_validation,
        "translation_enabled": True,
        "runtime": runtime,
        "elapsed_seconds": round(elapsed, 3),
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "resume_skipped": False,
    }
    _atomic_json(manifest_path, result)
    return result
