# LA 2028 source records: the deterministic header (issuer and publication time with its
# zone, normalised to UTC) and the claim text. How authoritative a record is, what it is about
# and which times it mentions are extracted later; this module only reads what is written.
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

from src.round2.corpus import Doc

_SOURCE = re.compile(r"^Source:\s*(.+)$", re.MULTILINE)
_PUBLISHED = re.compile(
    r"^Published:\s*(?P<local>\d{4}-\d{2}-\d{2} \d{2}:\d{2})\s*(?P<zone>[A-Z]{2,5})?"
    r"\s*\(UTC(?P<sign>[+\-−])(?P<hours>\d{2}):(?P<minutes>\d{2})\)",
    re.MULTILINE,
)
_NOTICE = re.compile(r"^\[Synthetic document:[^\]]*\]\s*", re.DOTALL)


@dataclass(frozen=True, slots=True)
class SourceRecord:
    doc_id: str
    title: str
    source: str
    published_local: str
    zone: str | None
    utc_offset_minutes: int
    published_utc: datetime
    body: str


def to_utc(local: str, offset_minutes: int) -> datetime:
    naive = datetime.strptime(local, "%Y-%m-%d %H:%M")
    aware = naive.replace(tzinfo=timezone(timedelta(minutes=offset_minutes)))
    return aware.astimezone(UTC)


def parse_record(doc: Doc) -> SourceRecord | None:
    if not doc.is_source_record:
        return None
    text = _NOTICE.sub("", doc.text.strip())
    source = _SOURCE.search(text)
    published = _PUBLISHED.search(text)
    if source is None or published is None:
        raise ValueError(f"{doc.doc_id}: source record without Source and Published lines")
    sign = 1 if published.group("sign") == "+" else -1
    offset = sign * (int(published.group("hours")) * 60 + int(published.group("minutes")))
    body = text[published.end() :].strip()
    return SourceRecord(
        doc_id=doc.doc_id,
        title=doc.title,
        source=source.group(1).strip(),
        published_local=published.group("local"),
        zone=published.group("zone"),
        utc_offset_minutes=offset,
        published_utc=to_utc(published.group("local"), offset),
        body=body,
    )
