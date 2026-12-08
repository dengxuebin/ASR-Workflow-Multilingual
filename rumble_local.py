#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local Rumble-2-Flash verifier using the persistent CrispASR HTTP server.

The GGUF is loaded once per QA run. Audio clips are posted one at a time to the
loopback-only CrispASR server; the process is terminated when verification ends.
No Faster-Whisper or Python ASR package is required.
"""
from __future__ import annotations

import json
import csv
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(url: str, timeout: float = 3.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
    data = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(data, dict):
        raise RuntimeError(f"服务返回的 JSON 不是对象：{type(data).__name__}")
    return data


def _wait_until_ready(base_url: str, process: subprocess.Popen[Any], timeout: float, log_path: Path) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_error = "尚未响应"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = ""
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
            except Exception:
                pass
            raise RuntimeError(f"CrispASR Rumble 服务提前退出，returncode={process.returncode}\n日志末尾：\n{tail}")
        try:
            health = _http_json(base_url + "/health", timeout=2.0)
            if str(health.get("status", "")).lower() == "ok":
                return health
            last_error = f"健康检查返回：{health}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(0.5)
    tail = ""
    try:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
    except Exception:
        pass
    raise TimeoutError(f"等待 CrispASR Rumble 服务就绪超过 {timeout:.0f} 秒。最近错误：{last_error}\n日志末尾：\n{tail}")


def _multipart_body(file_path: Path, fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = "----AudioSrtQa" + uuid.uuid4().hex
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.extend([
            f"--{boundary}\r\n".encode("ascii"),
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"),
            str(value).encode("utf-8"),
            b"\r\n",
        ])
    filename = file_path.name.replace('"', "_")
    chunks.extend([
        f"--{boundary}\r\n".encode("ascii"),
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8"),
        b"Content-Type: audio/wav\r\n\r\n",
        file_path.read_bytes(),
        b"\r\n",
        f"--{boundary}--\r\n".encode("ascii"),
    ])
    return b"".join(chunks), boundary


def _extract_text(payload: dict[str, Any]) -> str:
    text = payload.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    segments = payload.get("segments")
    if isinstance(segments, list):
        parts = [str(seg.get("text", "")).strip() for seg in segments if isinstance(seg, dict)]
        combined = "".join(parts).strip()
        if combined:
            return combined
    # Some CrispASR endpoints wrap the response.
    for key in ("result", "data", "transcription"):
        value = payload.get(key)
        if isinstance(value, dict):
            extracted = _extract_text(value)
            if extracted:
                return extracted
        elif isinstance(value, list):
            parts = []
            for seg in value:
                if isinstance(seg, dict):
                    item = str(seg.get("text", "")).strip()
                    if item:
                        parts.append(item)
                elif isinstance(seg, str) and seg.strip():
                    parts.append(seg.strip())
            if parts:
                return "".join(parts).strip()
    return ""


def _normalize_for_compare(text: str) -> str:
    import unicodedata
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        ch for ch in text
        if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "S", "Z"}
    )


def _similarity(expected: str, hypothesis: str) -> float:
    a, b = _normalize_for_compare(expected), _normalize_for_compare(hypothesis)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _choose_items(manifest: list[dict[str, Any]], max_clips: int) -> list[dict[str, Any]]:
    valid = [row for row in manifest if row.get("status") == "ok"]
    if max_clips <= 0 or len(valid) <= max_clips:
        return valid
    random_rows = [row for row in valid if row.get("kind") == "random_sample"]
    overlap_rows = [row for row in valid if row.get("kind") == "overlap"]
    flagged_rows = [row for row in valid if row.get("kind") not in {"random_sample", "overlap"}]
    # When limiting work, reserve about one third for whole-recording coverage,
    # then prioritize overlap clips and other flagged regions.
    random_quota = min(len(random_rows), max(1, max_clips // 3))
    selected = random_rows[:random_quota]
    remaining = max_clips - len(selected)
    selected.extend(overlap_rows[:remaining])
    remaining = max_clips - len(selected)
    selected.extend(flagged_rows[:remaining])
    remaining = max_clips - len(selected)
    if remaining > 0:
        selected.extend(random_rows[random_quota:random_quota + remaining])
    # Restore manifest order for predictable report ordering.
    selected_ids = {str(x.get("clip_id")) for x in selected}
    return [x for x in valid if str(x.get("clip_id")) in selected_ids]


def _post_transcription(base_url: str, clip_path: Path, language: str, timeout: float) -> tuple[str, str, list[dict[str, Any]]]:
    # verbose_json asks CrispASR for timestamped segments where the backend exposes them.
    # The API documents per-segment start/end values; Qwen/Rumble may still return coarse segments.
    fields = {"response_format": "verbose_json", "temperature": "0", "language": language or "auto",
              "chunk_seconds": "30", "chunk_overlap": "3"}
    body, boundary = _multipart_body(clip_path, fields)
    req = urllib.request.Request(
        base_url + "/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
    payload = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(payload, dict):
        raise RuntimeError("Rumble ASR 返回了非 JSON 对象")
    transcript = _extract_text(payload)
    detected = str(payload.get("language") or payload.get("detected_language") or language or "auto")
    raw_segments = payload.get("segments") if isinstance(payload.get("segments"), list) else []
    # An empty transcript is a valid no-speech result for a silent full-coverage clip.
    # Treat it as a completed ASR response; it will still disagree with non-empty SRT text.
    if not transcript and "text" not in payload and not isinstance(payload.get("segments"), list):
        raise RuntimeError(f"Rumble ASR 响应没有可用 text/segments 字段：{str(payload)[:1000]}")
    segments: list[dict[str, Any]] = []
    for segment in raw_segments:
        if not isinstance(segment, dict):
            continue
        try:
            start = float(segment.get("start"))
            end = float(segment.get("end"))
        except (TypeError, ValueError):
            continue
        seg_text = str(segment.get("text", "") or "").strip()
        if seg_text and end > start >= 0:
            segments.append({"start": start, "end": end, "text": seg_text})
    return transcript, detected, segments


def _read_existing_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except Exception:
        return []


def _write_rows_atomic(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["clip_id", "file", "kind", "cue_ids", "srt_expected_text", "clip_start", "clip_end",
              "detected_language", "asr_text", "segments_json", "text_similarity_ratio", "status", "provider",
              "latency_seconds", "error"]
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _write_resume_state(path: Path, status: dict[str, Any]) -> None:
    payload = {
        "version": 1,
        "status": status.get("status", "running"),
        "server_start_seconds_total": round(float(status.get("server_start_seconds_total", 0.0)), 2),
        "inference_seconds_total": round(float(status.get("inference_seconds", 0.0)), 2),
        "clips_completed": int(status.get("clips_completed", 0)),
        "clips_failed": int(status.get("clips_failed", 0)),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")
    temp.replace(path)


def run_rumble_verification(
    manifest: list[dict[str, Any]],
    run_dir: Path,
    crispasr_exe: str | Path,
    model_path: str | Path,
    language: str = "auto",
    gpu_backend: str = "vulkan",
    threads: int = 4,
    max_clips: int = 0,
    startup_timeout: float = 180.0,
    request_timeout: float = 180.0,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Resume-aware Rumble verifier: successful clip results are checkpointed after every clip."""
    exe = Path(crispasr_exe).expanduser().resolve()
    model = Path(model_path).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    rows_path = run_dir / "asr_second_opinion.csv"
    state_path = run_dir / "rumble_resume_state.json"
    previous_state: dict[str, Any] = {}
    if state_path.is_file():
        try:
            previous_state = json.loads(state_path.read_text(encoding="utf-8-sig"))
        except Exception:
            previous_state = {}
    existing_rows = _read_existing_rows(rows_path)
    existing_by_id = {str(row.get("clip_id", "")): row for row in existing_rows}

    status: dict[str, Any] = {
        "provider": "CrispASR Rumble-2-Flash",
        "binary_path": str(exe),
        "model_path": str(model),
        "language": language or "auto",
        "gpu_backend": gpu_backend,
        "threads": max(1, int(threads)),
        "status": "not_started",
        "clips_available": sum(1 for x in manifest if x.get("status") == "ok"),
        "clips_selected": 0,
        "clips_completed": 0,
        "clips_failed": 0,
        "server_url": "",
        "server_start_seconds": 0.0,
        "server_start_seconds_total": float(previous_state.get("server_start_seconds_total", 0.0) or 0.0),
        "inference_seconds": 0.0,
        "error": "",
        "resumed_completed_clips": 0,
    }
    if not exe.is_file():
        raise FileNotFoundError(f"没有找到 CrispASR 可执行文件：{exe}")
    if not model.is_file():
        raise FileNotFoundError(f"没有找到 Rumble-2-Flash GGUF：{model}")

    selected = _choose_items(manifest, max_clips)
    status["clips_selected"] = len(selected)
    if not selected:
        status["status"] = "no_clips"
        status["error"] = "没有成功提取的 WAV 片段可供 Rumble 复核。"
        _write_rows_atomic(rows_path, [])
        _write_status(run_dir, status)
        _write_resume_state(state_path, status)
        return [], status

    # Reuse only completed rows whose clip ID and relative WAV path still match the current manifest.
    ordered_rows: dict[str, dict[str, str]] = {}
    pending: list[dict[str, Any]] = []
    for item in selected:
        clip_id = str(item.get("clip_id", ""))
        old = existing_by_id.get(clip_id)
        same_file = old is not None and str(old.get("file", "")) == str(item.get("file", ""))
        if old and old.get("status") == "completed" and same_file:
            ordered_rows[clip_id] = old
        else:
            pending.append(item)
    status["resumed_completed_clips"] = len(ordered_rows)
    status["clips_completed"] = len(ordered_rows)
    status["clips_failed"] = 0
    status["inference_seconds"] = round(sum(float(r.get("latency_seconds") or 0.0)
                                             for r in ordered_rows.values()), 2)

    def persist_rows() -> list[dict[str, str]]:
        ordered = [ordered_rows[str(item.get("clip_id", ""))]
                   for item in selected if str(item.get("clip_id", "")) in ordered_rows]
        _write_rows_atomic(rows_path, ordered)
        status["clips_completed"] = sum(1 for row in ordered if row.get("status") == "completed")
        status["clips_failed"] = sum(1 for row in ordered if row.get("status") != "completed")
        status["inference_seconds"] = round(sum(float(r.get("latency_seconds") or 0.0)
                                                 for r in ordered if r.get("status") == "completed"), 2)
        _write_resume_state(state_path, status)
        _write_status(run_dir, status)
        return ordered

    if not pending:
        status["status"] = "completed"
        status["error"] = ""
        status["clips_failed"] = 0
        status["server_start_seconds"] = 0.0
        status["server_url"] = ""
        rows = persist_rows()
        print(f"  Rumble 断点续跑：{len(rows)}/{len(selected)} 个片段已完成，无需重新启动模型。", flush=True)
        return rows, status

    port = _free_loopback_port()
    base_url = f"http://127.0.0.1:{port}"
    status["server_url"] = base_url
    log_path = run_dir / "rumble_server.log"
    # Keep previous server logs for diagnosis; current attempt gets a distinct log after resume.
    if log_path.exists():
        log_path = run_dir / f"rumble_server_resume_{int(time.time())}.log"
    log_handle = log_path.open("w", encoding="utf-8", errors="replace")
    env = os.environ.copy()
    env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
    env.setdefault("CRISPASR_QWEN3_SYSTEM_PREFIX", "<digits><nofiller><verbatim>")
    cmd = [
        str(exe), "--backend", "qwen3", "-m", str(model), "--server",
        "--host", "127.0.0.1", "--port", str(port),
        "--gpu-backend", gpu_backend, "-t", str(max(1, threads)), "-l", "auto",
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc: subprocess.Popen[Any] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(exe.parent),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        started = time.monotonic()
        _wait_until_ready(base_url, proc, startup_timeout, log_path)
        status["server_start_seconds"] = round(time.monotonic() - started, 2)
        status["server_start_seconds_total"] = round(float(status["server_start_seconds_total"]) + status["server_start_seconds"], 2)
        status["status"] = "running"
        _write_resume_state(state_path, status)

        for n, item in enumerate(pending, 1):
            clip_path = run_dir / str(item["file"])
            try:
                clip_duration = max(0.0, float(item.get("duration_seconds") or 0.0))
            except (TypeError, ValueError):
                clip_duration = 0.0
            minimum_clip_bytes = max(1000, int(clip_duration * 16000 * 2 * 0.50))
            if not clip_path.is_file() or clip_path.stat().st_size < minimum_clip_bytes:
                base_row = {
                    "clip_id": str(item.get("clip_id", "")), "file": str(item.get("file", "")),
                    "kind": str(item.get("kind", "")), "cue_ids": str(item.get("cue_ids", "")),
                    "srt_expected_text": str(item.get("expected_text", "")),
                    "clip_start": str(item.get("start", "")), "clip_end": str(item.get("end", "")),
                    "detected_language": language or "auto", "asr_text": "", "segments_json": "[]",
                    "text_similarity_ratio": "0.000", "status": "failed", "provider": "CrispASR Rumble-2-Flash",
                    "latency_seconds": "", "error": "音频片段文件不存在或为空，待重试。",
                }
                ordered_rows[base_row["clip_id"]] = base_row
                persist_rows()
                continue
            started_call = time.monotonic()
            base_row = {
                "clip_id": str(item.get("clip_id", "")),
                "file": str(item.get("file", "")),
                "kind": str(item.get("kind", "")),
                "cue_ids": str(item.get("cue_ids", "")),
                "srt_expected_text": str(item.get("expected_text", "")),
                "clip_start": str(item.get("start", "")),
                "clip_end": str(item.get("end", "")),
                "detected_language": language or "auto",
                "asr_text": "",
                "segments_json": "[]",
                "text_similarity_ratio": "0.000",
                "status": "failed",
                "provider": "CrispASR Rumble-2-Flash",
                "latency_seconds": "",
                "error": "",
            }
            try:
                transcript, detected, segments = _post_transcription(base_url, clip_path, language or "auto", request_timeout)
                latency = time.monotonic() - started_call
                ratio = _similarity(base_row["srt_expected_text"], transcript)
                base_row.update({
                    "detected_language": detected,
                    "asr_text": transcript,
                    "segments_json": json.dumps(segments, ensure_ascii=False),
                    "text_similarity_ratio": f"{ratio:.3f}",
                    "status": "completed",
                    "latency_seconds": f"{latency:.2f}",
                })
            except Exception as exc:
                base_row["error"] = f"{type(exc).__name__}: {exc}"
            ordered_rows[base_row["clip_id"]] = base_row
            rows = persist_rows()  # durable checkpoint after every clip
            if n == 1 or n % 10 == 0 or n == len(pending):
                print(f"  Rumble 交叉识别：本次 {n}/{len(pending)}；累计完成 {status['clips_completed']}/{len(selected)}；失败 {status['clips_failed']}。", flush=True)

        rows = persist_rows()
        if status["clips_failed"] == 0 and status["clips_completed"] == len(selected):
            status["status"] = "completed"
        elif status["clips_completed"] > 0:
            status["status"] = "partial"
        else:
            status["status"] = "failed"
        status["error"] = "" if status["status"] == "completed" else "部分片段失败；再次运行会保留成功片段并重试失败片段。"
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
        try:
            log_handle.close()
        except Exception:
            pass
        rows = persist_rows()
        _write_status(run_dir, status)
    return rows, status


def _write_status(run_dir: Path, status: dict[str, Any]) -> None:
    lines = [
        "Rumble-2-Flash 第二套 ASR 状态", "=" * 64,
        f"状态：{status.get('status', 'unknown')}",
        f"CrispASR 程序：{status.get('binary_path', '')}",
        f"Rumble 模型：{status.get('model_path', '')}",
        f"识别语言：{status.get('language', 'auto')}",
        f"GPU 后端：{status.get('gpu_backend', '')}",
        f"服务地址：{status.get('server_url', '')}",
        f"模型启动时间累计：{status.get('server_start_seconds_total', status.get('server_start_seconds', 0))} 秒",
        f"可用音频片段：{status.get('clips_available', 0)}",
        f"本轮选中片段：{status.get('clips_selected', 0)}",
        f"识别成功：{status.get('clips_completed', 0)}",
        f"识别失败：{status.get('clips_failed', 0)}",
        f"推理累计时间：{status.get('inference_seconds', 0)} 秒",
        f"已从检查点复用成功片段：{status.get('resumed_completed_clips', 0)}",
        f"错误：{status.get('error') or '无'}",
        "说明：Rumble 结果是独立 ASR 交叉意见。verbose_json 时间戳仅在服务端实际返回 segments 时保存；粗粒度片段不能用于逐条字幕自动替换。",
    ]
    (run_dir / "rumble_status.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
