# Source-record header parser: issuer, publication time and zone normalised to UTC.
from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.round2.corpus import Doc
from src.round2.records import parse_record, to_utc

_NOTICE = "[Synthetic document: this record describes fictional LA 2028 events.]\n\n"


def _record(doc_id: str, header: str, body: str) -> Doc:
    return Doc(doc_id, "Title", _NOTICE + header + "\n\n" + body, None, None, True, 90)


def test_parse_record_normalises_pdt_to_utc() -> None:
    doc = _record(
        "SYN-LA28-S031",
        "Source: LA28 athletics photo-finish jury (signed result)\n"
        "Published: 2028-07-23 22:15 PDT (UTC−07:00)",
        "The jury confirms the final placings.",
    )
    record = parse_record(doc)
    assert record is not None
    assert record.source == "LA28 athletics photo-finish jury (signed result)"
    assert (record.zone, record.utc_offset_minutes) == ("PDT", -420)
    assert record.published_utc == datetime(2028, 7, 24, 5, 15, tzinfo=UTC)
    assert record.body == "The jury confirms the final placings."


def test_parse_record_reads_positive_offsets() -> None:
    doc = _record(
        "SYN-LA28-S032",
        "Source: International cycling federation (transfer notice)\n"
        "Published: 2029-01-20 10:00 CET (UTC+01:00)",
        "Transfer approved.",
    )
    record = parse_record(doc)
    assert record is not None and record.published_utc == datetime(2029, 1, 20, 9, 0, tzinfo=UTC)


def test_articles_are_not_records_and_bad_headers_fail_loudly() -> None:
    assert parse_record(Doc("Q1", "T", "text", None, None, False, 1)) is None
    with pytest.raises(ValueError, match="without Source and Published"):
        parse_record(_record("SYN-LA28-S099", "Source: somebody", "body"))


def test_to_utc_handles_day_rollover() -> None:
    assert to_utc("2028-07-15 18:30", -420) == datetime(2028, 7, 16, 1, 30, tzinfo=UTC)
