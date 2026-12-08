#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auto-start a local llama.cpp server and translate SRT cues with PLaMo 3 Translate GGUF.
Uses only the Python standard library. The caller owns the server lifecycle.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SUPPORTED_SOURCE_LANGS = {
    "ar", "az", "be", "bg", "bn", "ca", "ceb", "de", "en", "es", "et", "eu", "fa", "fr", "gu", "he", "hi", "hr", "hu", "hy", "id", "it", "ja", "jv", "ka", "kk", "km", "ko", "lt", "lv", "ml", "mr", "ms", "my", "ne", "nl", "pa", "pl", "ru", "si", "sk", "sl", "sr", "sw", "ta", "te", "th", "tl", "ur", "uz", "vi", "zh-hans", "zh-hant"
}

@dataclass
class LocalTranslationSession:
    process: subprocess.Popen | None
    port: int
    model_alias: str
    log_path: Path
    command: list[str]
    mode: str
    cache_path: Path | None = None
    request_cache: dict[str, str] = field(default_factory=dict)
    # Runtime counters: startup is wall time until the local server is ready;
    # inference is the sum of actual uncached HTTP generation requests.
    startup_seconds: float = 0.0
    inference_seconds: float = 0.0
    request_count: int = 0
    runtime_metrics_path: Path | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_get(url: str, timeout: float = 2.0) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, response.read(4096).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(4096).decode("utf-8", errors="replace")


def _server_ready(port: int) -> bool:
    try:
        status, _ = _http_get(f"http://127.0.0.1:{port}/health", timeout=1.5)
        if status == 200:
            return True
    except Exception:
        pass
    try:
        status, _ = _http_get(f"http://127.0.0.1:{port}/v1/models", timeout=1.5)
        return status == 200
    except Exception:
        return False


def _build_command(llama_exe: Path, model: Path, port: int, ctx_size: int, gpu_layers: int, threads: int = 8) -> tuple[list[str], str]:
    # Current llama.cpp unified app; official Windows model instructions use `llama serve`.
    command = [
        str(llama_exe), "serve", "-m", str(model),
        "--host", "127.0.0.1", "--port", str(port),
        "-c", str(ctx_size), "-ngl", str(gpu_layers), "-t", str(max(1, int(threads))),
        "--alias", "plamo-translate",
    ]
    return command, "llama-app-serve"


def _cache_key(text: str, target_lang: str, source_lang: str, context: str,
               strict: bool, max_tokens: int | None) -> str:
    payload = json.dumps({
        "text": text, "target_lang": target_lang, "source_lang": source_lang,
        "context": context, "strict": bool(strict), "max_tokens": max_tokens,
    }, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _save_translation_cache(session: LocalTranslationSession) -> None:
    if session.cache_path is None:
        return
    session.cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp = session.cache_path.with_name(session.cache_path.name + ".tmp")
    temp.write_text(json.dumps(session.request_cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")
    temp.replace(session.cache_path)



def _record_runtime_metrics(path: Path | None, *, startup_seconds: float = 0.0,
                           inference_seconds: float = 0.0, request_count: int = 0,
                           mode: str = "") -> None:
    """Atomically checkpoint cumulative PLaMo timing after each completed event."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    current: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                current = loaded
        except Exception:
            current = {}
    def number(value: Any) -> float:
        try:
            return max(0.0, float(value or 0.0))
        except (TypeError, ValueError):
            return 0.0
    current["version"] = 1
    current["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    current["server_start_seconds_total"] = round(number(current.get("server_start_seconds_total")) + max(0.0, startup_seconds), 3)
    current["request_inference_seconds_total"] = round(number(current.get("request_inference_seconds_total")) + max(0.0, inference_seconds), 3)
    current["actual_requests_total"] = int(current.get("actual_requests_total") or 0) + max(0, int(request_count))
    if mode:
        current["last_server_mode"] = mode
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")
    temp.replace(path)

def start_server(llama_exe: Path, model: Path, log_path: Path, *, ctx_size: int = 8192,
                 gpu_layers: int = 99, threads: int = 8,
                 startup_timeout: float = 150.0) -> LocalTranslationSession:
    llama_exe = llama_exe.expanduser().resolve()
    model = model.expanduser().resolve()
    if not llama_exe.is_file():
        raise FileNotFoundError(f"找不到 llama 可执行文件：{llama_exe}")
    if not model.is_file():
        raise FileNotFoundError(f"找不到翻译模型：{model}")

    startup_started = time.monotonic()
    candidates: list[tuple[list[str], str]] = []
    port = _free_port()
    candidates.append(_build_command(llama_exe, model, port, ctx_size, gpu_layers, threads=threads))
    # Compatibility fallback for classic llama.cpp distributions that ship llama-server.exe
    # instead of the newer unified `llama.exe serve` command.
    server_exe = llama_exe.parent / "llama-server.exe"
    if server_exe.is_file():
        second_port = _free_port()
        candidates.append(([
            str(server_exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(second_port),
            "-c", str(ctx_size), "-ngl", str(gpu_layers), "-t", str(max(1, int(threads))), "--alias", "plamo-translate",
        ], "llama-server-exe"))

    failures: list[str] = []
    for command, mode in candidates:
        this_port = int(command[command.index("--port") + 1])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep separate logs when the unified app is incompatible and the legacy server is tried.
        this_log = log_path if not failures else log_path.with_name(log_path.stem + "_fallback" + log_path.suffix)
        log_handle = this_log.open("wb")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log_handle,
                                    stderr=subprocess.STDOUT, creationflags=creationflags,
                                    cwd=str(llama_exe.parent))
        except Exception as exc:
            log_handle.close()
            failures.append(f"{mode}: 启动失败：{exc}")
            continue

        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_handle.flush()
                log_handle.close()
                log_tail = this_log.read_text(encoding="utf-8", errors="replace")[-5000:]
                failures.append(f"{mode}: 进程退出；命令={' '.join(command)}；日志={this_log}；\n{log_tail}")
                break
            if _server_ready(this_port):
                log_handle.flush()
                # The child owns the file handle from this point; it is safe to close parent's copy.
                log_handle.close()
                cache_path = this_log.parent / "plamo_translation_cache.json"
                request_cache: dict[str, str] = {}
                if cache_path.is_file():
                    try:
                        cached_data = json.loads(cache_path.read_text(encoding="utf-8-sig"))
                        if isinstance(cached_data, dict):
                            request_cache = {str(k): str(v) for k, v in cached_data.items() if isinstance(v, str)}
                    except Exception:
                        request_cache = {}
                startup_seconds = round(time.monotonic() - startup_started, 3)
                metrics_path = this_log.parent / "plamo_runtime_timing.json"
                session = LocalTranslationSession(
                    proc, this_port, "plamo-translate", this_log, command, mode,
                    cache_path=cache_path, request_cache=request_cache,
                    startup_seconds=startup_seconds, runtime_metrics_path=metrics_path,
                )
                _record_runtime_metrics(metrics_path, startup_seconds=startup_seconds, mode=mode)
                return session
            time.sleep(1.0)
        else:
            try:
                proc.terminate()
                proc.wait(timeout=8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            log_handle.flush()
            log_handle.close()
            log_tail = this_log.read_text(encoding="utf-8", errors="replace")[-5000:]
            failures.append(f"{mode}: {startup_timeout:.0f}s 内服务未就绪；日志={this_log}；\n{log_tail}")

    raise RuntimeError("无法启动本地 llama.cpp 服务。已尝试兼容的新旧启动方式。\n" + "\n\n".join(failures))


def stop_server(session: LocalTranslationSession | None) -> None:
    if not session or not session.process:
        return
    proc = session.process
    if os.name == "nt":
        # llama app builds may spawn a child server. Stop the complete process tree.
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=12, check=False)
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=12)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass


def _post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Content-Type": "application/json", "Authorization": "Bearer none",
        "Accept": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"llama API HTTP {exc.code}: {body[:1500]}") from exc


def _normalize_for_comparison(value: str) -> str:
    """Normalize text for conservative source-echo checks."""
    value = str(value or "").casefold()
    return re.sub(r"[\W_]+", "", value, flags=re.UNICODE)


def translation_quality_issue(source_text: str, translated_text: str,
                              source_lang: str = "auto", target_lang: str = "zh-hans") -> str:
    """Return a warning code when a non-empty translation is likely not translated.

    This is deliberately conservative. Japanese kanji overlap heavily with Chinese,
    so kana residue and exact source echoes are used as signals, not semantic proof.
    """
    source = str(source_text or "").strip()
    translated = str(translated_text or "").strip()
    if not translated:
        return "empty_translation"

    source_norm = _normalize_for_comparison(source)
    translated_norm = _normalize_for_comparison(translated)
    if source_norm and translated_norm and source_norm == translated_norm:
        return "unchanged_source_text"

    target = str(target_lang or "").lower()
    source_code = str(source_lang or "").lower()
    if target.startswith("zh") and source_code == "ja":
        kana_chars = re.findall(r"[\u3040-\u30ff\u31f0-\u31ff]", translated)
        visible_chars = re.findall(r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u9fffA-Za-z0-9]", translated)
        kana_count = len(kana_chars)
        visible_count = max(1, len(visible_chars))
        # Chinese text normally contains no hiragana/katakana. Two or more
        # kana characters and a meaningful kana ratio are a strong residual cue.
        if kana_count >= 2 and (kana_count >= 0.10 * visible_count or kana_count >= 5):
            return f"japanese_kana_remaining:{kana_count}/{visible_count}"

        # Catch outputs that copied a long Japanese phrase into an otherwise
        # Chinese sentence. Do not flag isolated one-character quotations.
        if len(source_norm) >= 8 and len(translated_norm) >= 8:
            common = 0
            # Count the longest shared substring using a bounded sliding window.
            compact_source = source_norm
            compact_output = translated_norm
            for width in (12, 8, 6):
                found = next((compact_source[i:i + width]
                              for i in range(max(0, len(compact_source) - width + 1))
                              if compact_source[i:i + width] in compact_output), "")
                if found:
                    common = width
                    break
            if common >= 8:
                return "japanese_phrase_echo"

    return ""


def translate_one(session: LocalTranslationSession, text: str, target_lang: str = "zh-hans",
                  source_lang: str = "auto", context: str = "", timeout: float = 180.0,
                  strict: bool = False, max_tokens: int | None = None) -> str:
    # Persistent request cache lets QA/consensus resume without paying twice for finished translations.
    cache_key = _cache_key(text, target_lang, source_lang, context, strict, max_tokens)
    cached_value = session.request_cache.get(cache_key)
    if cached_value:
        return cached_value
    # Use the model's documented PFML3 translation prompt directly via /v1/completions.
    # Strict mode is used only for retrying empty, echoed, or suspiciously untranslated output.
    safe_text = text.replace("<|plamo:", "< |plamo:")
    prompt = "<|plamo:tag|>dataset<|plamo:msg|>translation"
    context_parts = [context.strip()] if context.strip() else []
    if strict:
        if str(source_lang).lower() == "ja":
            context_parts.append(
                "严格翻译要求：当前输入是日语，目标语言必须是简体中文。请完整翻译当前日语句子的含义，"
                "不要原样复制日语，不要留下平假名或片假名；人名、地名、品牌名等确实需要保留的专有名词除外。"
                "只输出简体中文译文，不要解释，不要重复原文。"
            )
        else:
            context_parts.append(
                f"严格翻译要求：请将当前输入完整翻译为{target_lang}，不要原样复制源文。"
                "只输出译文，不要解释或重复原文。"
            )
    if context_parts:
        safe_context = "\n".join(context_parts).replace("<|plamo:", "< |plamo:")
        prompt += "<|plamo:tag|>context<|plamo:msg|>" + safe_context
    prompt += "<|plamo:tag|>input"
    if source_lang in SUPPORTED_SOURCE_LANGS:
        prompt += "<|plamo:key|>lang<|plamo:val|>" + source_lang
    prompt += "<|plamo:msg|>" + safe_text
    prompt += "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>" + target_lang + "<|plamo:msg|>"
    estimated_tokens = max(128, min(1024, len(text) * 8 + 96))
    payload = {
        "model": session.model_alias,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max(estimated_tokens, int(max_tokens or 0)),
        "stop": ["<|plamo:tag|>", "<|plamo:bos|>"],
    }
    request_started = time.monotonic()
    try:
        response = _post_json(session.base_url + "/completions", payload, timeout=timeout)
    finally:
        # Count and durably checkpoint real, uncached model requests, including
        # requests that timed out or returned an error. Cache hits above do not count.
        request_elapsed = max(0.0, time.monotonic() - request_started)
        session.inference_seconds += request_elapsed
        session.request_count += 1
        _record_runtime_metrics(
            getattr(session, "runtime_metrics_path", None),
            inference_seconds=request_elapsed, request_count=1,
            mode=str(getattr(session, "mode", "")),
        )
    choices = response.get("choices") or []
    if not choices:
        raise RuntimeError(f"llama API 未返回 choices：{json.dumps(response, ensure_ascii=False)[:1000]}")
    choice = choices[0]
    result = choice.get("text", "")
    if not isinstance(result, str):
        raise RuntimeError("llama API 返回的翻译不是文本。")
    finish_reason = str(choice.get("finish_reason") or "").lower()
    if finish_reason in {"length", "max_tokens", "max_token"}:
        raise RuntimeError("译文可能达到 max_tokens 上限而被截断（finish_reason=length）。")
    result = result.replace("<|plamo:tag|>", "").replace("<|plamo:bos|>", "").strip()
    result = re.sub(r"^(?:翻译[：:]\s*)", "", result).strip()
    if not result:
        raise RuntimeError("模型返回了空译文。")
    session.request_cache[cache_key] = result
    _save_translation_cache(session)
    return result


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except Exception:
        return []


def translate_cues(cues: list[Any], session: LocalTranslationSession, output_dir: Path,
                   target_lang: str = "zh-hans", source_lang: str = "auto",
                   context_cues: int = 2, max_cues: int = 0,
                   progress_every: int = 25, max_retries: int = 3,
                   request_timeout: float = 180.0) -> tuple[list[dict[str, str]], dict[int, str]]:
    """Translate each cue with context, bounded retries, quality checks and checkpoints.

    Cues are intentionally still requested one at a time so each returned translation
    maps unambiguously to its original cue/time range. Neighbouring cues remain context.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    translated: dict[int, str] = {}
    cache: dict[tuple[str, str], str] = {}
    total = len(cues) if max_cues <= 0 else min(len(cues), max_cues)
    checkpoint = output_dir / "translation_progress.csv"
    attempts_limit = max(1, min(int(max_retries or 1), 5))
    previous_rows = _read_rows(checkpoint)
    previous_by_id = {str(row.get("cue_index", "")): row for row in previous_rows}

    def _is_reusable_old_row(cue: Any, old_row: dict[str, str] | None) -> bool:
        if old_row is None:
            return False
        src = str(cue.text or "").strip()
        return (
            str(old_row.get("source_text", "")) == src
            and str(old_row.get("start", "")) == f"{cue.start:.3f}"
            and str(old_row.get("end", "")) == f"{cue.end:.3f}"
            and old_row.get("status") in {"translated", "skipped_empty", "skipped_nontext"}
            and (old_row.get("status") != "translated" or bool(str(old_row.get("translation_zh", "")).strip()))
        )

    def _persist_checkpoint(next_pos: int) -> None:
        # Preserve later successful rows from the previous checkpoint. This matters
        # when a second interruption happens during a resume: progress already made
        # farther down the file must not be truncated by writing only the current prefix.
        durable = list(rows)
        present = {str(row.get("cue_index", "")) for row in durable}
        for future_cue in cues[next_pos:total]:
            future_id = str(future_cue.index)
            old = previous_by_id.get(future_id)
            if future_id not in present and _is_reusable_old_row(future_cue, old):
                durable.append(old)
                present.add(future_id)
        _write_rows(checkpoint, durable)

    for pos, cue in enumerate(cues[:total]):
        src = str(cue.text or "").strip()
        row = {
            "cue_index": str(cue.index),
            "start": f"{cue.start:.3f}",
            "end": f"{cue.end:.3f}",
            "source_text": src,
            "translation_zh": "",
            "status": "pending",
            "error": "",
            "attempts": "0",
            "quality_check": "not_checked",
        }
        old_row = previous_by_id.get(str(cue.index))
        if _is_reusable_old_row(cue, old_row):
            # Reuse only fully successful results for the exact same cue/time/source.
            row.update(old_row)
            rows.append(row)
            if row.get("status") == "translated":
                translated[cue.index] = row.get("translation_zh", "")
            _persist_checkpoint(pos + 1)
            continue
        if not src:
            row["status"] = "skipped_empty"
            row["quality_check"] = "empty_source"
            rows.append(row)
            _persist_checkpoint(pos + 1)
            continue
        if all(not ch.isalnum() and not ("\u3040" <= ch <= "\u30ff") and not ("\u4e00" <= ch <= "\u9fff") for ch in src):
            row["translation_zh"] = src
            row["status"] = "skipped_nontext"
            row["quality_check"] = "punctuation_or_symbols_only"
            translated[cue.index] = src
            rows.append(row)
            _persist_checkpoint(pos + 1)
            continue

        left = max(0, pos - max(0, context_cues))
        right = min(len(cues), pos + max(0, context_cues) + 1)
        context_parts = []
        for j in range(left, right):
            if j == pos:
                continue
            neighbor = str(cues[j].text or "").strip()
            if neighbor:
                relation = "前文" if j < pos else "后文"
                context_parts.append(f"{relation}：{neighbor}")
        context = "相邻字幕只作为语境参考，请只翻译当前输入字幕，不要把上下文一起翻译。\n" + "\n".join(context_parts) if context_parts else ""
        key = (src, context)
        cached = cache.get(key)
        if cached:
            row["translation_zh"] = cached
            row["status"] = "translated"
            row["attempts"] = "0(cache)"
            row["quality_check"] = "passed_cached"
            translated[cue.index] = cached
            rows.append(row)
        else:
            last_output = ""
            last_issue = ""
            attempt_errors: list[str] = []
            accepted = ""
            for attempt in range(1, attempts_limit + 1):
                row["attempts"] = str(attempt)
                try:
                    base_tokens = max(160, min(1024, len(src) * 8 + 96))
                    token_budget = min(1536, int(base_tokens * (1.0 + 0.5 * (attempt - 1))))
                    candidate = translate_one(
                        session, src, target_lang=target_lang, source_lang=source_lang,
                        context=context, timeout=max(10.0, float(request_timeout)),
                        strict=(attempt > 1), max_tokens=token_budget,
                    ).strip()
                    issue = translation_quality_issue(src, candidate, source_lang, target_lang)
                    last_output = candidate
                    if issue:
                        last_issue = issue
                        attempt_errors.append(f"第{attempt}次质量检查未通过：{issue}")
                    else:
                        accepted = candidate
                        row["quality_check"] = "passed" if attempt == 1 else f"passed_after_retry_{attempt}"
                        break
                except Exception as exc:
                    attempt_errors.append(f"第{attempt}次请求失败：{type(exc).__name__}: {exc}")
                if attempt < attempts_limit:
                    time.sleep(min(0.8 * (2 ** (attempt - 1)), 2.5))

            if accepted:
                cache[key] = accepted
                row["translation_zh"] = accepted
                row["status"] = "translated"
                row["error"] = "；".join(attempt_errors)[:1200]
                translated[cue.index] = accepted
            elif last_output and last_issue:
                row["translation_zh"] = last_output
                row["status"] = "suspected_untranslated"
                row["quality_check"] = last_issue
                row["error"] = "；".join(attempt_errors)[:1200] or "多次请求后仍疑似包含未翻译的源语言内容。"
            else:
                row["status"] = "failed"
                row["quality_check"] = "request_failed_or_truncated"
                row["error"] = "；".join(attempt_errors)[:1200] or "多次翻译请求均未获得可用译文。"
            rows.append(row)

        done = pos + 1
        # Durable checkpoint after every cue so an interruption loses at most the in-flight request.
        _persist_checkpoint(pos + 1)
        if progress_every > 0 and (done % progress_every == 0 or done == total):
            ok = sum(1 for x in rows if x["status"] == "translated")
            failed = sum(1 for x in rows if x["status"] == "failed")
            suspect = sum(1 for x in rows if x["status"] == "suspected_untranslated")
            retried = sum(1 for x in rows if x.get("quality_check", "").startswith("passed_after_retry"))
            print(f"中文翻译进度：{done}/{total}；成功 {ok}；重试后成功 {retried}；疑似漏译 {suspect}；失败 {failed}", flush=True)

    # Mark cues intentionally left out because --translation-max-cues was used.
    for cue in cues[total:]:
        rows.append({"cue_index": str(cue.index), "start": f"{cue.start:.3f}", "end": f"{cue.end:.3f}",
                     "source_text": str(cue.text or ""), "translation_zh": "", "status": "not_requested",
                     "error": "达到 --translation-max-cues 限制", "attempts": "0", "quality_check": "not_requested"})
    _write_rows(output_dir / "translations_zh.csv", rows)
    suspect_rows = [r for r in rows if r.get("status") == "suspected_untranslated"]
    _write_rows(output_dir / "translation_suspects.csv", suspect_rows)
    return rows, translated

def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["cue_index", "start", "end", "source_text", "translation_zh", "status", "error", "attempts", "quality_check"]
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
