#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local, human-confirmed learning memory for the ASR Workbench.

No model weights are changed. The module stores unverified ASR disagreements,
registers only explicitly user-confirmed subtitle corrections, extracts short
audio/text examples, and surfaces matching historical corrections in later runs.
Uses only the Python standard library plus FFmpeg for audio snippets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE / "learning" / "asr_learning.sqlite3"
SRT_TIME_RE = re.compile(r"(\d{1,}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,}:\d{2}:\d{2}[,.]\d{1,3})")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.I)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm(text: str) -> str:
    return " ".join(TOKEN_RE.findall(str(text or "").lower().replace("’", "'")))


def parse_time(value: str) -> float:
    value = value.replace(".", ",")
    hms, ms = value.split(",", 1)
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 3600 + m * 60 + s + int(ms.ljust(3, "0")[:3]) / 1000.0


def parse_seconds_or_srt(value: str | float | int) -> float:
    raw = str(value or "0").strip()
    try:
        return float(raw)
    except ValueError:
        return parse_time(raw)


def fmt_time(value: float) -> str:
    total = max(0, int(round(value * 1000)))
    h, rem = divmod(total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_srt(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="utf-8", errors="replace")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    cues: list[dict[str, Any]] = []
    for block in re.split(r"\n\s*\n", raw):
        lines = [line.strip() for line in block.splitlines()]
        ti = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if ti is None:
            continue
        match = SRT_TIME_RE.search(lines[ti])
        if not match:
            continue
        text = " ".join(x for x in lines[ti + 1:] if x).strip()
        if not text:
            continue
        start, end = parse_time(match.group(1)), parse_time(match.group(2))
        if end <= start:
            continue
        cues.append({"start": start, "end": end, "text": text})
    return cues


def db_connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript("""
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        language TEXT NOT NULL,
        media_path TEXT NOT NULL,
        created_at TEXT NOT NULL,
        candidate_csv TEXT,
        candidate_count INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS candidates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fingerprint TEXT NOT NULL UNIQUE,
        run_id TEXT NOT NULL,
        language TEXT NOT NULL,
        media_path TEXT NOT NULL,
        variant TEXT NOT NULL,
        start REAL,
        end REAL,
        candidate_text TEXT NOT NULL,
        primary_text TEXT NOT NULL,
        classification TEXT NOT NULL,
        recommended_action TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'unverified',
        created_at TEXT NOT NULL,
        FOREIGN KEY(run_id) REFERENCES runs(run_id)
    );
    CREATE TABLE IF NOT EXISTS corrections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fingerprint TEXT NOT NULL UNIQUE,
        language TEXT NOT NULL,
        operation TEXT NOT NULL,
        wrong_text TEXT NOT NULL,
        correct_text TEXT NOT NULL,
        start REAL NOT NULL,
        end REAL NOT NULL,
        context_before TEXT NOT NULL DEFAULT '',
        context_after TEXT NOT NULL DEFAULT '',
        media_path TEXT NOT NULL,
        baseline_srt TEXT NOT NULL,
        corrected_srt TEXT NOT NULL,
        audio_path TEXT NOT NULL DEFAULT '',
        audio_stream_index INTEGER NOT NULL DEFAULT 0,
        occurrence_count INTEGER NOT NULL DEFAULT 1,
        confirmed_by_user INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        last_seen TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_candidates_language_status ON candidates(language, status);
    CREATE INDEX IF NOT EXISTS idx_corrections_language ON corrections(language);
    """)
    con.commit()
    return con


def candidate_fingerprint(run_id: str, row: dict[str, str]) -> str:
    data = "|".join([
        run_id, row.get("variant", ""), row.get("candidate_start", ""),
        row.get("candidate_end", ""), norm(row.get("candidate_text", "")),
        norm(row.get("primary_text", "")), row.get("classification", ""),
    ])
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def collect_candidates(db_path: Path, csv_path: Path, run_id: str, language: str, media_path: str) -> dict[str, int]:
    if not csv_path.is_file():
        return {"read": 0, "stored": 0, "duplicates": 0}
    con = db_connect(db_path)
    stored = duplicates = read = 0
    now = utc_now()
    con.execute("""INSERT INTO runs(run_id, language, media_path, created_at, candidate_csv, candidate_count)
        VALUES (?, ?, ?, ?, ?, 0)
        ON CONFLICT(run_id) DO UPDATE SET language=excluded.language, media_path=excluded.media_path,
        candidate_csv=excluded.candidate_csv""",
        (run_id, language, media_path, now, str(csv_path)))
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            read += 1
            classification = (row.get("classification") or "").strip()
            if not classification or classification.startswith("MATCHED"):
                continue
            try:
                start = float(row.get("candidate_start") or 0)
                end = float(row.get("candidate_end") or 0)
            except ValueError:
                start = end = 0.0
            candidate_text = (row.get("candidate_text") or "").strip()
            primary_text = (row.get("primary_text") or "").strip()
            fp = candidate_fingerprint(run_id, row)
            cur = con.execute("""INSERT OR IGNORE INTO candidates
                (fingerprint, run_id, language, media_path, variant, start, end,
                 candidate_text, primary_text, classification, recommended_action, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unverified', ?)""",
                (fp, run_id, language, media_path, row.get("variant", ""), start, end,
                 candidate_text, primary_text, classification, row.get("recommended_action", ""), now))
            if cur.rowcount:
                stored += 1
            else:
                duplicates += 1
    con.execute("UPDATE runs SET candidate_count=? WHERE run_id=?", (stored, run_id))
    con.commit()
    con.close()
    return {"read": read, "stored": stored, "duplicates": duplicates}



def collect_rumble_candidates(db_path: Path, csv_path: Path, run_id: str, language: str, media_path: str) -> dict[str, int]:
    """Store completed Rumble rows with material transcript disagreement as unverified candidates."""
    if not csv_path.is_file():
        return {"read": 0, "stored": 0, "duplicates": 0}
    con = db_connect(db_path)
    now = utc_now()
    con.execute("""INSERT INTO runs(run_id, language, media_path, created_at, candidate_csv, candidate_count)
        VALUES (?, ?, ?, ?, ?, 0)
        ON CONFLICT(run_id) DO UPDATE SET candidate_csv=excluded.candidate_csv""",
        (run_id, language, media_path, now, str(csv_path)))
    read = stored = duplicates = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            read += 1
            if (row.get("status") or "").lower() != "completed":
                continue
            try:
                similarity = float(row.get("text_similarity_ratio") or 0)
                start = parse_seconds_or_srt(row.get("clip_start") or 0)
                end = parse_seconds_or_srt(row.get("clip_end") or 0)
            except ValueError:
                continue
            if similarity >= 0.70:
                continue
            variant = "rumble_2_flash"
            candidate_text = (row.get("asr_text") or "").strip()
            primary_text = (row.get("srt_expected_text") or "").strip()
            classification = "RUMBLE_LOW_SIMILARITY" if similarity < 0.40 else "RUMBLE_MODERATE_SIMILARITY"
            synthetic = {
                "variant": variant, "candidate_start": f"{start:.3f}", "candidate_end": f"{end:.3f}",
                "candidate_text": candidate_text, "primary_text": primary_text,
                "classification": classification,
            }
            fp = candidate_fingerprint(run_id, synthetic)
            cur = con.execute("""INSERT OR IGNORE INTO candidates
                (fingerprint, run_id, language, media_path, variant, start, end,
                 candidate_text, primary_text, classification, recommended_action, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unverified', ?)""",
                (fp, run_id, language, media_path, variant, start, end, candidate_text, primary_text,
                 classification, "请试听该片段；低相似度只是分歧信号，不表示 Rumble 一定正确。", now))
            if cur.rowcount:
                stored += 1
            else:
                duplicates += 1
    con.execute("UPDATE runs SET candidate_count=candidate_count+? WHERE run_id=?", (stored, run_id))
    con.commit()
    con.close()
    return {"read": read, "stored": stored, "duplicates": duplicates}

def _overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def _gap(a: dict[str, Any], b: dict[str, Any]) -> float:
    if a["end"] < b["start"]:
        return b["start"] - a["end"]
    if b["end"] < a["start"]:
        return a["start"] - b["end"]
    return 0.0


def _contains_phrase(text: str, phrase: str) -> bool:
    hay, needle = norm(text), norm(phrase)
    if not hay or not needle:
        return False
    if len(needle.split()) == 1 and len(needle) < 4:
        return False  # Avoid noisy matches such as a, to, it, or be.
    return f" {needle} " in f" {hay} "


def write_memory_matches(db_path: Path, sources: list[tuple[str, Path]], language: str, out_csv: Path, out_txt: Path) -> dict[str, int]:
    con = db_connect(db_path)
    memories = con.execute("SELECT * FROM corrections WHERE language=? AND confirmed_by_user=1 AND wrong_text<>'' ORDER BY occurrence_count DESC", (language,)).fetchall()
    rows: list[dict[str, str]] = []
    source_count = 0
    for label, srt_path in sources:
        if not srt_path.is_file():
            continue
        source_count += 1
        for cue in parse_srt(srt_path):
            for mem in memories:
                if _contains_phrase(cue["text"], mem["wrong_text"]):
                    rows.append({
                        "source": label, "srt": str(srt_path),
                        "start": f"{cue['start']:.3f}", "end": f"{cue['end']:.3f}",
                        "current_text": cue["text"], "historical_wrong_text": mem["wrong_text"],
                        "historical_correct_text": mem["correct_text"],
                        "historical_context": (mem["context_before"] + " [当前片段] " + mem["context_after"]).strip(),
                        "previous_confirmed_occurrences": str(mem["occurrence_count"]),
                        "historical_audio": mem["audio_path"],
                        "decision": "HISTORY_MATCH_NEEDS_AUDIO_CONFIRMATION",
                    })
    con.close()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["source", "srt", "start", "end", "current_text", "historical_wrong_text",
              "historical_correct_text", "historical_context", "previous_confirmed_occurrences", "historical_audio", "decision"]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    out_txt.write_text(
        "本地 ASR 历史纠错记忆匹配\n" + "=" * 52 + "\n" +
        f"检索来源字幕：{source_count}\n" +
        f"已确认记忆条目：{len(memories)}\n" +
        f"命中位置：{len(rows)}\n" +
        "这些命中只是历史纠错提醒，不会自动改写字幕；仍需听取当前音频确认。\n" +
        f"明细：{out_csv}\n", encoding="utf-8-sig")
    return {"memory_items": len(memories), "sources": source_count, "matches": len(rows)}


def _context(cues: list[dict[str, Any]], idx: int, before: bool) -> str:
    j = idx - 1 if before else idx + 1
    if 0 <= j < len(cues):
        return cues[j]["text"]
    return ""


def _correction_fingerprint(language: str, operation: str, wrong: str, correct: str,
                             context_before: str, context_after: str) -> str:
    key = "|".join([language, operation, norm(wrong), norm(correct), norm(context_before), norm(context_after)])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _extract_example(ffmpeg: str, media: Path, stream_index: int, start: float, end: float, out_path: Path) -> str:
    if not shutil.which(ffmpeg) and not Path(ffmpeg).is_file():
        return ""
    clip_start = max(0.0, start - 0.35)
    clip_end = max(start + 0.25, end + 0.45)
    duration = min(30.0, clip_end - clip_start)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{clip_start:.3f}",
           "-i", str(media), "-map", f"0:a:{stream_index}", "-t", f"{duration:.3f}",
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_path)]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90, check=False)
        if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 1000:
            return str(out_path.resolve())
    except (OSError, subprocess.SubprocessError):
        pass
    out_path.unlink(missing_ok=True)
    return ""


def register_reviewed_srt(db_path: Path, baseline_srt: Path, corrected_srt: Path, media: Path,
                          language: str, stream_index: int, ffmpeg: str) -> dict[str, int]:
    if not baseline_srt.is_file() or not corrected_srt.is_file():
        raise FileNotFoundError("Baseline SRT or corrected SRT does not exist.")
    if not media.is_file():
        raise FileNotFoundError(f"Media file does not exist: {media}")
    baseline, corrected = parse_srt(baseline_srt), parse_srt(corrected_srt)
    if not corrected:
        raise ValueError("Corrected SRT has no valid subtitle cues; nothing was registered.")
    con = db_connect(db_path)
    added = repeated = skipped = 0
    used_old: set[int] = set()
    examples_dir = db_path.parent / "examples"
    now = utc_now()

    for ni, new in enumerate(corrected):
        candidates: list[tuple[float, float, float, int]] = []
        for oi, old in enumerate(baseline):
            if oi in used_old:
                continue
            ov = _overlap(new, old)
            gap = _gap(new, old)
            if ov <= 0 and gap > 0.45:
                continue
            shorter = max(0.05, min(new["end"] - new["start"], old["end"] - old["start"]))
            overlap_ratio = ov / shorter
            sim = SequenceMatcher(None, norm(new["text"]), norm(old["text"]), autojunk=False).ratio()
            score = overlap_ratio + 0.12 * sim - 0.04 * gap
            candidates.append((score, overlap_ratio, gap, oi))
        candidates.sort(reverse=True)
        chosen: int | None = None
        if candidates:
            best = candidates[0]
            # When one revised cue spans several baseline cues, alignment is ambiguous; don't learn from it.
            strong_overlaps = [x for x in candidates if x[1] >= 0.35]
            if len(strong_overlaps) <= 1 and (best[1] >= 0.25 or best[2] <= 0.20):
                chosen = best[3]
            else:
                skipped += 1
        old_text = baseline[chosen]["text"] if chosen is not None else ""
        if chosen is not None:
            used_old.add(chosen)
        if norm(old_text) == norm(new["text"]):
            # The user may have listened and confirmed that the original wording was
            # already correct. Resolve an exact matching disagreement without storing
            # a redundant correction or extracting unnecessary audio.
            if chosen is not None:
                nearby = con.execute("""SELECT id, candidate_text, primary_text FROM candidates
                    WHERE language=? AND media_path=? AND status='unverified'
                      AND start<=? AND end>=?""",
                    (language, str(media), new["end"] + 1.0, new["start"] - 1.0)).fetchall()
                for candidate in nearby:
                    confirmed_text = norm(new["text"])
                    if confirmed_text and confirmed_text in {norm(candidate["candidate_text"]), norm(candidate["primary_text"])}:
                        con.execute("UPDATE candidates SET status='resolved_by_manual_review' WHERE id=?", (candidate["id"],))
            skipped += 1
            continue
        operation = "correction" if old_text else "insertion"
        before = _context(corrected, ni, True)
        after = _context(corrected, ni, False)
        fp = _correction_fingerprint(language, operation, old_text, new["text"], before, after)
        existing = con.execute("SELECT id, audio_path FROM corrections WHERE fingerprint=?", (fp,)).fetchone()
        example_path = ""
        if existing and existing["audio_path"]:
            example_path = str(existing["audio_path"])
        else:
            wav_path = examples_dir / f"{fp[:20]}.wav"
            example_path = _extract_example(ffmpeg, media, stream_index, new["start"], new["end"], wav_path)
        if existing:
            con.execute("UPDATE corrections SET occurrence_count=occurrence_count+1, last_seen=?, audio_path=CASE WHEN audio_path='' THEN ? ELSE audio_path END WHERE id=?",
                        (now, example_path, existing["id"]))
            repeated += 1
        else:
            con.execute("""INSERT INTO corrections
                (fingerprint, language, operation, wrong_text, correct_text, start, end,
                 context_before, context_after, media_path, baseline_srt, corrected_srt,
                 audio_path, audio_stream_index, occurrence_count, confirmed_by_user, created_at, last_seen)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)""",
                (fp, language, operation, old_text, new["text"], new["start"], new["end"],
                 before, after, str(media), str(baseline_srt), str(corrected_srt), example_path,
                 stream_index, now, now))
            added += 1

        # A human-confirmed correction can resolve the matching disagreement record
        # from this media run, but only on near-identical timing and exact text evidence.
        nearby = con.execute("""SELECT id, candidate_text, primary_text FROM candidates
            WHERE language=? AND media_path=? AND status='unverified'
              AND start<=? AND end>=?""",
            (language, str(media), new["end"] + 1.0, new["start"] - 1.0)).fetchall()
        for candidate in nearby:
            cand_text = norm(candidate["candidate_text"])
            prim_text = norm(candidate["primary_text"])
            if ((cand_text and cand_text in {norm(new["text"]), norm(old_text)}) or
                    (prim_text and prim_text in {norm(new["text"]), norm(old_text)})):
                con.execute("UPDATE candidates SET status='resolved_by_manual_review' WHERE id=?", (candidate["id"],))
    con.commit()
    total = con.execute("SELECT COUNT(*) FROM corrections WHERE confirmed_by_user=1").fetchone()[0]
    audio_total = con.execute("SELECT COUNT(*) FROM corrections WHERE confirmed_by_user=1 AND audio_path<>''").fetchone()[0]
    con.close()
    return {"new_confirmed_items": added, "repeated_items": repeated, "total_skipped_or_unchanged": skipped,
            "total_confirmed_memory": int(total), "items_with_audio": int(audio_total)}


def stats(db_path: Path) -> dict[str, int]:
    con = db_connect(db_path)
    out = {
        "runs": con.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
        "unverified_candidates": con.execute("SELECT COUNT(*) FROM candidates WHERE status='unverified'").fetchone()[0],
        "resolved_candidates": con.execute("SELECT COUNT(*) FROM candidates WHERE status='resolved_by_manual_review'").fetchone()[0],
        "confirmed_corrections": con.execute("SELECT COUNT(*) FROM corrections WHERE confirmed_by_user=1").fetchone()[0],
        "audio_text_examples": con.execute("SELECT COUNT(*) FROM corrections WHERE confirmed_by_user=1 AND audio_path<>''").fetchone()[0],
    }
    con.close()
    return {k: int(v) for k, v in out.items()}


def export_training(db_path: Path, out_path: Path, language: str | None = None) -> int:
    con = db_connect(db_path)
    query = "SELECT * FROM corrections WHERE confirmed_by_user=1 AND correct_text<>'' AND audio_path<>''"
    params: tuple[Any, ...] = ()
    if language:
        query += " AND language=?"
        params = (language,)
    query += " ORDER BY id"
    rows = con.execute(query, params).fetchall()
    con.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            audio = Path(row["audio_path"])
            if not audio.is_file():
                continue
            item = {
                "audio": str(audio.resolve()), "text": row["correct_text"],
                "language": row["language"], "start": row["start"], "end": row["end"],
                "source_media": row["media_path"], "previous_text": row["wrong_text"],
                "context_before": row["context_before"], "context_after": row["context_after"],
                "human_confirmed": True,
            }
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            written += 1
    return written


def cmd_collect(args: argparse.Namespace) -> int:
    result = collect_candidates(args.db, args.csv, args.run_id, args.language, str(args.media))
    print(f"未确认分歧已存入本地记忆库：读取 {result['read']}；新增 {result['stored']}；重复 {result['duplicates']}")
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    if not args.confirm_reviewed:
        print("拒绝写入：必须显式传入 --confirm-reviewed，表示字幕已经人工听音核实。", file=sys.stderr)
        return 2
    result = register_reviewed_srt(args.db, args.baseline_srt, args.corrected_srt, args.media,
                                   args.language, args.audio_stream_index, args.ffmpeg)
    print("人工确认记录已写入本地 ASR 记忆库。")
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local ASR learning memory (human-confirmed corrections only).")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect-candidates", help="Store unverified ASR disagreement rows from a comparison CSV")
    c.add_argument("--csv", type=Path, required=True)
    c.add_argument("--run-id", required=True)
    c.add_argument("--language", default="en")
    c.add_argument("--media", type=Path, required=True)
    c.set_defaults(func=cmd_collect)
    r = sub.add_parser("register", help="Register a manually reviewed final SRT as trusted learning data")
    r.add_argument("--baseline-srt", type=Path, required=True)
    r.add_argument("--corrected-srt", type=Path, required=True)
    r.add_argument("--media", type=Path, required=True)
    r.add_argument("--language", default="en")
    r.add_argument("--audio-stream-index", type=int, default=0)
    r.add_argument("--ffmpeg", default="ffmpeg")
    r.add_argument("--confirm-reviewed", action="store_true")
    r.set_defaults(func=cmd_register)
    s = sub.add_parser("stats", help="Show local learning memory counts")
    s.set_defaults(func=lambda a: (print(json.dumps(stats(a.db), ensure_ascii=False, indent=2)) or 0))
    e = sub.add_parser("export-training", help="Export confirmed audio/text pairs as JSONL metadata")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--language", default=None)
    e.set_defaults(func=lambda a: (print(f"已导出 {export_training(a.db, a.out, a.language)} 条已确认音频-文本配对：{a.out}") or 0))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ASR 学习库错误：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
