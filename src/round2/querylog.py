# Client-side TigerGraph request log (submission item 6). One JSON line per HTTP call, written
# and flushed as the call returns, with UTC timestamps that trace steps can be matched against.
# Credentials never reach this file: entries hold endpoints, query names and parameters only.
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO


def utc_stamp(moment: datetime) -> str:
    # Millisecond precision, always UTC with a Z suffix: "2026-11-27T10:15:03.120Z".
    return (
        moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"
    )


@dataclass(frozen=True, slots=True)
class QueryLogEntry:
    started_at: str
    finished_at: str
    ms: int
    api: str
    method: str
    endpoint: str
    query: str
    params: dict[str, Any]
    status: int | None
    rows: int | None
    error: str | None
    tag: str | None


class QueryLog:
    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._handle: TextIO | None = None
        self.entries: list[QueryLogEntry] = []

    def write(self, entry: QueryLogEntry) -> None:
        with self._lock:
            self.entries.append(entry)
            if self._path is None:
                return
            if self._handle is None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._handle = self._path.open("a", encoding="utf-8")
            self._handle.write(json.dumps(asdict(entry), ensure_ascii=False, sort_keys=True) + "\n")
            self._handle.flush()

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._handle.close()
                self._handle = None
