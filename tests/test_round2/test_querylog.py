from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from src.round2.querylog import QueryLog, QueryLogEntry, utc_stamp


def _entry(query: str) -> QueryLogEntry:
    return QueryLogEntry(
        started_at="2026-11-27T10:00:00.000Z",
        finished_at="2026-11-27T10:00:00.040Z",
        ms=40,
        api="restpp",
        method="GET",
        endpoint="/restpp/query/StelliumR2/x",
        query=query,
        params={"year": 2024},
        status=200,
        rows=3,
        error=None,
        tag="r2-pub-001",
    )


def test_utc_stamp_converts_zones_and_keeps_milliseconds() -> None:
    pdt = timezone(timedelta(hours=-7))
    moment = datetime(2028, 7, 16, 18, 30, 5, 123456, tzinfo=pdt)
    assert utc_stamp(moment) == "2028-07-17T01:30:05.123Z"
    assert utc_stamp(datetime(2026, 1, 1, tzinfo=UTC)) == "2026-01-01T00:00:00.000Z"


def test_entries_are_appended_live_as_json_lines(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "query_log.jsonl"
    log = QueryLog(path)
    log.write(_entry("first"))
    # Flushed per line: readable before the log is closed.
    assert json.loads(path.read_text(encoding="utf-8"))["query"] == "first"
    log.write(_entry("second"))
    log.close()
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["query"] for line in lines] == ["first", "second"]
    assert lines[0]["params"] == {"year": 2024}
    assert [entry.query for entry in log.entries] == ["first", "second"]


def test_reopening_appends_instead_of_truncating(tmp_path: Path) -> None:
    path = tmp_path / "query_log.jsonl"
    first = QueryLog(path)
    first.write(_entry("a"))
    first.close()
    second = QueryLog(path)
    second.write(_entry("b"))
    second.close()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_memory_only_log_keeps_entries() -> None:
    log = QueryLog(None)
    log.write(_entry("only"))
    log.close()
    assert len(log.entries) == 1
