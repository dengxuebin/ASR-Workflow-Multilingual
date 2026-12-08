
"""CrispASR CLI feature probes for model-specific live subtitle output.

Parakeet's progressive SRT flush is controlled by --flush-after, not Whisper's
-pr/--print-realtime. Probe the actual executable so older/local builds are not
given an unknown option.
"""
from __future__ import annotations

import re
import subprocess
from functools import lru_cache
from pathlib import Path

def _identity(executable: str) -> tuple[str, int, int]:
    path = Path(executable).expanduser().resolve()
    try:
        stat = path.stat()
        return str(path), int(stat.st_mtime_ns), int(stat.st_size)
    except OSError:
        return str(path), 0, 0

@lru_cache(maxsize=16)
def _help_for_identity(path_text: str, mtime_ns: int, size: int) -> str:
    """Return help text for one exact executable identity; empty means unknown."""
    path = Path(path_text)
    try:
        result = subprocess.run(
            [str(path), "--help"],
            cwd=str(path.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
        return result.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""

def crispasr_help_text(executable: str | Path) -> str:
    path_text, mtime_ns, size = _identity(str(executable))
    return _help_for_identity(path_text, mtime_ns, size)

def supports_crispasr_flag(executable: str | Path, flag: str) -> bool:
    """Check whether the installed binary's own --help advertises an option."""
    if not flag or not flag.startswith("--"):
        raise ValueError("flag must be a long option such as --flush-after")
    help_text = crispasr_help_text(executable)
    return re.search(r"(?<![A-Za-z0-9_-])" + re.escape(flag) + r"(?![A-Za-z0-9_-])", help_text) is not None

def parakeet_live_output_args(executable: str | Path, *, use_vad: bool) -> list[str]:
    """Parakeet SRT stdout flushes after each VAD segment when supported."""
    if not use_vad:
        return []
    if supports_crispasr_flag(executable, "--flush-after"):
        return ["--flush-after", "1"]
    return []

def parakeet_live_output_status(executable: str | Path) -> str:
    if supports_crispasr_flag(executable, "--flush-after"):
        return "supported"
    return "unsupported_or_not_advertised"
