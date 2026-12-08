#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automatic, explicitly unverified consensus memory for English ASR V2.3.

Stores high-consensus pseudo-labels and disagreement metadata locally. These
records are NOT human ground truth and are deliberately excluded from any
'confirmed training data' export. They can be retrieved as repeated-pattern
hints in future runs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sqlite3
import subprocess
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.I)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _norm(text: str) -> str:
    return ' '.join(TOKEN_RE.findall(str(text or '').lower().replace('’', "'")))


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=30)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA journal_mode=WAL')
    con.executescript('''
    CREATE TABLE IF NOT EXISTS runs (
      run_id TEXT PRIMARY KEY, media_path TEXT NOT NULL, created_at TEXT NOT NULL,
      accepted_count INTEGER NOT NULL DEFAULT 0, review_count INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS pseudo_examples (
      id INTEGER PRIMARY KEY AUTOINCREMENT, fingerprint TEXT NOT NULL UNIQUE,
      run_id TEXT NOT NULL, language TEXT NOT NULL, media_path TEXT NOT NULL,
      start REAL NOT NULL, end REAL NOT NULL, text TEXT NOT NULL, wrong_text TEXT NOT NULL DEFAULT '',
      sources_json TEXT NOT NULL, families_json TEXT NOT NULL, agreement REAL NOT NULL,
      vote_count INTEGER NOT NULL, label_status TEXT NOT NULL DEFAULT 'unverified_pseudo_label',
      audio_path TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
      FOREIGN KEY(run_id) REFERENCES runs(run_id)
    );
    CREATE TABLE IF NOT EXISTS disagreements (
      id INTEGER PRIMARY KEY AUTOINCREMENT, fingerprint TEXT NOT NULL UNIQUE,
      run_id TEXT NOT NULL, media_path TEXT NOT NULL, start REAL NOT NULL, end REAL NOT NULL,
      action TEXT NOT NULL, candidate_text TEXT NOT NULL, primary_text TEXT NOT NULL,
      models TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL,
      FOREIGN KEY(run_id) REFERENCES runs(run_id)
    );
    CREATE INDEX IF NOT EXISTS idx_pseudo_text ON pseudo_examples(language, label_status);
    CREATE INDEX IF NOT EXISTS idx_disagreement_time ON disagreements(run_id, start);
    ''')
    con.commit()
    return con


def _extract_audio(ffmpeg: str, media: Path, stream_index: int, start: float, end: float, out_path: Path) -> str:
    if end <= start:
        return ''
    out_path.parent.mkdir(parents=True, exist_ok=True)
    left = max(0.0, start - 0.45)
    duration = min(16.0, max(0.35, end - left + 0.65))
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-ss', f'{left:.3f}', '-i', str(media),
           '-map', f'0:a:{stream_index}', '-t', f'{duration:.3f}', '-vn', '-ac', '1', '-ar', '16000',
           '-c:a', 'pcm_s16le', str(out_path)]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90, check=False)
        if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 1000:
            return str(out_path.resolve())
    except (OSError, subprocess.SubprocessError):
        pass
    out_path.unlink(missing_ok=True)
    return ''


def record_run(db_path: Path, run_id: str, media: Path, language: str, actions: list[dict[str, Any]],
               report_csv: Path, ffmpeg: str, stream_index: int = 0) -> dict[str, int]:
    con = _connect(db_path)
    now = _now()
    review_rows: list[dict[str, str]] = []
    if report_csv.is_file():
        with report_csv.open('r', encoding='utf-8-sig', newline='') as fh:
            review_rows = list(csv.DictReader(fh))
    con.execute('''INSERT INTO runs(run_id, media_path, created_at, accepted_count, review_count)
                   VALUES(?,?,?,?,?) ON CONFLICT(run_id) DO UPDATE SET media_path=excluded.media_path,
                   accepted_count=excluded.accepted_count, review_count=excluded.review_count''',
                (run_id, str(media), now, 0, 0))
    accepted = duplicates = disagreements = 0
    audio_dir = db_path.parent / 'auto_examples'
    for item in actions:
        try:
            start, end = float(item['start']), float(item['end'])
        except (KeyError, TypeError, ValueError):
            continue
        text = str(item.get('text') or '').strip()
        if not text or end <= start:
            continue
        sources = sorted(set(item.get('sources') or []))
        families = sorted(set(item.get('families') or []))
        agreement = float(item.get('agreement') or 0.0)
        wrong_text = str(item.get('wrong_text') or '')
        fingerprint = hashlib.sha256('|'.join([language, str(media), _norm(text), f'{start:.2f}', f'{end:.2f}', ','.join(families)]).encode('utf-8')).hexdigest()
        existing = con.execute('SELECT id, audio_path FROM pseudo_examples WHERE fingerprint=?', (fingerprint,)).fetchone()
        audio_path = str(existing['audio_path']) if existing else ''
        if not audio_path:
            audio_path = _extract_audio(ffmpeg, media, stream_index, start, end, audio_dir / f'{fingerprint[:20]}.wav')
        cur = con.execute('''INSERT OR IGNORE INTO pseudo_examples
            (fingerprint, run_id, language, media_path, start, end, text, wrong_text,
             sources_json, families_json, agreement, vote_count, label_status, audio_path, created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (fingerprint, run_id, language, str(media), start, end, text, wrong_text,
             json.dumps(sources, ensure_ascii=False), json.dumps(families, ensure_ascii=False),
             agreement, len(families), 'unverified_pseudo_label', audio_path, now))
        if cur.rowcount:
            accepted += 1
        else:
            duplicates += 1

    for row in review_rows:
        action = str(row.get('action') or '')
        if not (action.startswith('REVIEW_') or action.endswith('_REVIEW')):
            continue
        try:
            start, end = float(row.get('start') or 0), float(row.get('end') or 0)
        except ValueError:
            continue
        candidate = str(row.get('candidate_text') or '')
        primary = str(row.get('primary_text') or '')
        models = str(row.get('models') or '')
        reason = str(row.get('reason') or '')
        fp = hashlib.sha256('|'.join([run_id, action, f'{start:.3f}', f'{end:.3f}', _norm(candidate), _norm(primary)]).encode('utf-8')).hexdigest()
        cur = con.execute('''INSERT OR IGNORE INTO disagreements
            (fingerprint, run_id, media_path, start, end, action, candidate_text, primary_text, models, reason, created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
            (fp, run_id, str(media), start, end, action, candidate, primary, models, reason, now))
        if cur.rowcount:
            disagreements += 1
    review_count = sum(1 for r in review_rows if str(r.get('action', '')).startswith('REVIEW_') or str(r.get('action', '')).endswith('_REVIEW'))
    con.execute('UPDATE runs SET accepted_count=?, review_count=? WHERE run_id=?', (accepted, review_count, run_id))
    con.commit()
    con.close()
    return {'pseudo_examples_added': accepted, 'duplicates': duplicates, 'disagreements_added': disagreements,
            'review_rows': review_count}


def write_memory_matches(db_path: Path, current_srt: Path, out_csv: Path, language: str = 'en', threshold: float = 0.92, exclude_run_id: str = '') -> int:
    """Find repeated transcript phrases from prior auto-consensus memory; hint only, never an extra vote."""
    if not current_srt.is_file() or not db_path.is_file():
        return 0
    # Lightweight SRT parser to avoid dependency on the ASR runner.
    raw = current_srt.read_text(encoding='utf-8-sig', errors='replace')
    current: list[dict[str, Any]] = []
    blocks = re.split(r'\r?\n\s*\r?\n', raw.strip())
    time_re = re.compile(r'(\d+:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d+:\d{2}:\d{2}[,.]\d{1,3})')
    def tsec(v: str) -> float:
        hms, ms = v.replace('.', ',').split(',', 1)
        h, m, s = (int(x) for x in hms.split(':'))
        return h*3600 + m*60 + s + int(ms.ljust(3, '0')[:3])/1000
    for block in blocks:
        lines = [x.strip() for x in block.splitlines() if x.strip()]
        pos = next((i for i, x in enumerate(lines) if '-->' in x), None)
        if pos is None:
            continue
        mt = time_re.search(lines[pos])
        if mt:
            text = ' '.join(lines[pos+1:]).strip()
            if text:
                current.append({'start': tsec(mt.group(1)), 'end': tsec(mt.group(2)), 'text': text})
    con = _connect(db_path)
    memories = con.execute("SELECT * FROM pseudo_examples WHERE language=? AND (? = '' OR run_id <> ?) ORDER BY created_at DESC LIMIT 5000", (language, exclude_run_id, exclude_run_id)).fetchall()
    con.close()
    matches: list[dict[str, str]] = []
    for cue in current:
        norm_current = _norm(cue['text'])
        if len(norm_current.split()) < 3:
            continue
        best = None
        best_score = 0.0
        for memory in memories:
            norm_mem = _norm(memory['text'])
            if not norm_mem:
                continue
            score = SequenceMatcher(None, norm_current, norm_mem, autojunk=False).ratio()
            if score > best_score:
                best, best_score = memory, score
        if best is not None and best_score >= threshold:
            matches.append({'start': f"{cue['start']:.3f}", 'end': f"{cue['end']:.3f}",
                            'current_text': cue['text'], 'similar_pseudo_text': best['text'],
                            'similarity': f'{best_score:.3f}', 'source_models': best['sources_json'],
                            'previous_audio': best['audio_path'],
                            'warning': '历史伪标签仅作为模式提示，不计作独立模型投票，也不自动改写字幕。'})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ['start','end','current_text','similar_pseudo_text','similarity','source_models','previous_audio','warning']
    with out_csv.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader(); writer.writerows(matches)
    return len(matches)


def stats(db_path: Path) -> dict[str, int]:
    if not db_path.is_file():
        return {'runs': 0, 'pseudo_examples': 0, 'disagreements': 0, 'audio_examples': 0}
    con = _connect(db_path)
    result = {
        'runs': int(con.execute('SELECT COUNT(*) FROM runs').fetchone()[0]),
        'pseudo_examples': int(con.execute('SELECT COUNT(*) FROM pseudo_examples').fetchone()[0]),
        'disagreements': int(con.execute('SELECT COUNT(*) FROM disagreements').fetchone()[0]),
        'audio_examples': int(con.execute("SELECT COUNT(*) FROM pseudo_examples WHERE audio_path<>''").fetchone()[0]),
    }
    con.close()
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description='ASR V2.3 automatic pseudo-memory statistics')
    ap.add_argument('--db', default=str(Path(__file__).resolve().parent / 'learning' / 'asr_v23_auto_memory.sqlite3'))
    ap.add_argument('command', choices=['stats'])
    args = ap.parse_args()
    result = stats(Path(args.db))
    print('ASR V2.3 自动经验库统计')
    print('=' * 48)
    for key, value in result.items():
        print(f'{key}: {value}')
    print('注意：pseudo_examples 是多模型一致性伪标签，不是人工真值，也不是已训练的模型权重。')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
