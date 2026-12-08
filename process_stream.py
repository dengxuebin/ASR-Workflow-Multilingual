"""Low-level subprocess output reader for live progress and transcript text.

Use os.read() on the pipe file descriptor: Buffered/FileIO read(size) can wait for
the requested size on some Windows pipe configurations, hiding short realtime
subtitle lines until more bytes arrive. os.read() returns the bytes currently
available, so Whisper's flushed -pr transcript segments are forwarded promptly.
"""
from __future__ import annotations

import codecs
import os
import queue
import threading
from typing import BinaryIO, Iterator

_EOF = object()


def iter_process_output_chunks(
    stream: BinaryIO,
    *,
    heartbeat_seconds: float = 15.0,
) -> Iterator[str | None]:
    """Yield decoded pipe output promptly; yield None for idle heartbeat ticks.

    The caller owns and closes the stream. The daemon reader thread forwards
    each available pipe read immediately and preserves split UTF-8 sequences.
    """
    interval = max(0.1, float(heartbeat_seconds))
    messages: queue.Queue[bytes | BaseException | object] = queue.Queue()
    fd = stream.fileno()

    def read_pipe() -> None:
        try:
            while True:
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                messages.put(chunk)
        except BaseException as exc:
            messages.put(exc)
        finally:
            messages.put(_EOF)

    reader = threading.Thread(target=read_pipe, name="asr-subprocess-output", daemon=True)
    reader.start()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    while True:
        try:
            item = messages.get(timeout=interval)
        except queue.Empty:
            yield None
            continue

        if item is _EOF:
            tail = decoder.decode(b"", final=True)
            if tail:
                yield tail
            break
        if isinstance(item, BaseException):
            raise RuntimeError(f"Failed while reading subprocess output: {item}") from item
        assert isinstance(item, bytes)
        decoded = decoder.decode(item)
        if decoded:
            yield decoded


class CarriageReturnNormalizer:
    """Convert terminal progress updates (CR/CRLF) into visible log lines."""

    def __init__(self) -> None:
        self._pending_cr = False

    def feed(self, text: str) -> str:
        if not text:
            return ""
        prefix = ""
        if self._pending_cr:
            prefix = "\n"
            self._pending_cr = False
            if text.startswith("\n"):
                text = text[1:]
        if text.endswith("\r"):
            self._pending_cr = True
            text = text[:-1]
        return prefix + text.replace("\r\n", "\n").replace("\r", "\n")

    def finish(self) -> str:
        if self._pending_cr:
            self._pending_cr = False
            return "\n"
        return ""
