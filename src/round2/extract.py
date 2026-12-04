# Build-time reading of the LA 2028 source records: one LLM call per record, at temperature 0,
# that names the LA 2028 events and athletes the record is about (chosen from the graph's own
# event list), the kind of issuer, how final the record says it is, and every time it states.
# Code then converts the times to UTC and ranks authority. Results are cached by record hash,
# prompt version and model, so a rebuild reads the same facts without calling the model again.
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.round2.events import EventDoc
from src.round2.llm import ChatClient
from src.round2.records import SourceRecord

PROMPT_VERSION = "records-v1"
CACHE_PATH = Path("data/round2/record_extractions.json")

ISSUER_KINDS = (
    "games_official",
    "federation",
    "venue_system",
    "media_feed",
    "news_or_blog",
    "aggregator",
    "commercial",
    "individual",
)
FINALITY = (
    "final_signed",
    "official_data",
    "official_schedule",
    "provisional",
    "draft",
    "projection",
    "unverified_claim",
    "republished_copy",
    "report",
)
# Authority is ordered by how final a record says its content is, then by who issued it.
# Publication time never enters it: a later copy of old data is not more authoritative.
_FINALITY_RANK = {
    "final_signed": 6,
    "official_data": 5,
    "official_schedule": 4,
    "report": 2,
    "provisional": 2,
    "draft": 1,
    "projection": 1,
    "republished_copy": 1,
    "unverified_claim": 0,
}
_ISSUER_RANK = {
    "games_official": 3,
    "federation": 3,
    "venue_system": 2,
    "media_feed": 1,
    "aggregator": 0,
    "news_or_blog": 0,
    "commercial": 0,
    "individual": 0,
}
_ZONES = {
    "UTC": 0,
    "GMT": 0,
    "Z": 0,
    "PDT": -420,
    "PST": -480,
    "MDT": -360,
    "CDT": -300,
    "EDT": -240,
    "EST": -300,
    "BST": 60,
    "CET": 60,
    "CEST": 120,
}


@dataclass(frozen=True, slots=True)
class TimeMention:
    text: str
    local: str
    zone: str
    utc: str


@dataclass(frozen=True, slots=True)
class RecordFacts:
    doc_id: str
    event_ids: tuple[str, ...]
    athletes: tuple[str, ...]
    issuer_kind: str
    finality: str
    authority: int
    data_as_of_utc: str
    effective_utc: str
    times: tuple[TimeMention, ...]


# Only these issuers can sign, certify or officially publish; anyone else repeating such words
# is at most reporting them.
_OFFICIAL_ISSUERS = frozenset({"games_official", "federation", "venue_system"})
_REPORT_RANK = _FINALITY_RANK["report"]


def authority_of(issuer_kind: str, finality: str) -> int:
    rank = _FINALITY_RANK.get(finality, 0)
    if issuer_kind not in _OFFICIAL_ISSUERS:
        rank = min(rank, _REPORT_RANK)
    return rank * 10 + _ISSUER_RANK.get(issuer_kind, 0)


def to_utc_text(local: str | None, zone: str | None, fallback_minutes: int) -> str:
    # "2028-07-23 21:07" in PDT -> "2028-07-24 04:07"; empty when the time cannot be read.
    if not local:
        return ""
    try:
        moment = datetime.strptime(local.strip()[:16], "%Y-%m-%d %H:%M")
    except ValueError:
        return ""
    offset = _ZONES.get((zone or "").strip().upper(), fallback_minutes)
    return (moment - timedelta(minutes=offset)).strftime("%Y-%m-%d %H:%M")


_TIME_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "local": {"type": "string"},
        "zone": {"type": "string"},
    },
    "required": ["text", "local", "zone"],
}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "event_ids": {"type": "array", "items": {"type": "string"}},
        "athletes": {"type": "array", "items": {"type": "string"}},
        "issuer_kind": {"type": "string", "enum": list(ISSUER_KINDS)},
        "finality": {"type": "string", "enum": list(FINALITY)},
        "data_as_of": {"anyOf": [_TIME_SCHEMA, {"type": "null"}]},
        "effective_at": {"anyOf": [_TIME_SCHEMA, {"type": "null"}]},
        "times": {"type": "array", "items": _TIME_SCHEMA},
    },
    "required": [
        "event_ids",
        "athletes",
        "issuer_kind",
        "finality",
        "data_as_of",
        "effective_at",
        "times",
    ],
}

_INSTRUCTIONS = """You read one short source record about the fictional LA 2028 Olympics and
return JSON describing it. Judge only from the record's own wording and its stated source.

- event_ids: ids from the event list below that the record is about (usually one; none if it
  names no event and none can be identified from its content).
- athletes: every athlete named in the record, full name as written.
- issuer_kind: games_official (a jury, the competition director, operations, timing body),
  federation, venue_system (scoreboard, control desk, access log), media_feed, news_or_blog,
  aggregator, commercial (tourism, ticketing), individual (fan, spectator, volunteer).
- finality: final_signed (signed, certified, confirmed, binding), official_data, official_schedule,
  provisional (marked provisional or preliminary), draft, projection (estimated or modelled),
  unverified_claim (a personal account nobody verified), republished_copy (repeats data taken
  from an earlier source), report (any other news or summary).
- data_as_of: the time the record's data describes when it differs from its publication time
  (for example a photo taken at 21:07, a copy of a draft dated 15 June); otherwise null.
- effective_at: a time the record says its decision or change takes effect; otherwise null.
- times: every date or time the record states, with "local" as YYYY-MM-DD HH:MM (use 00:00 for a
  date with no time) and "zone" as written (PDT, UTC, CET) or the publication zone if none.
"""


def event_catalog(events: Iterable[EventDoc]) -> list[str]:
    return [
        f"{event.doc_id} | {event.sport} | {event.name} | {event.venue or ''} | {event.dates or ''}"
        for event in sorted(events, key=lambda event: event.doc_id)
        if event.synthetic
    ]


def messages_for(record: SourceRecord, catalog: Sequence[str]) -> list[dict[str, str]]:
    listing = "\n".join(catalog)
    return [
        {
            "role": "system",
            "content": f"{_INSTRUCTIONS}\nLA 2028 events (id | sport | event | "
            f"venue | dates):\n{listing}",
        },
        {
            "role": "user",
            "content": (
                f"Record {record.doc_id}\nTitle: {record.title}\nSource: {record.source}\n"
                f"Published: {record.published_local} {record.zone or ''}\n\n{record.body}"
            ),
        },
    ]


def cache_key(record: SourceRecord, catalog: Sequence[str], model: str) -> str:
    material = json.dumps(
        [PROMPT_VERSION, model, record.doc_id, record.title, record.source, record.body, catalog],
        ensure_ascii=False,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def facts_from(record: SourceRecord, raw: Mapping[str, Any], known_events: set[str]) -> RecordFacts:
    # The model's ids are checked against the graph; anything else it returns is dropped.
    def mention(item: Any) -> TimeMention | None:
        if not isinstance(item, Mapping):
            return None
        local, zone = str(item.get("local") or ""), str(item.get("zone") or record.zone or "")
        utc = to_utc_text(local, zone, record.utc_offset_minutes)
        return TimeMention(str(item.get("text") or ""), local, zone, utc) if utc else None

    issuer = raw.get("issuer_kind") if raw.get("issuer_kind") in ISSUER_KINDS else "individual"
    finality = raw.get("finality") if raw.get("finality") in FINALITY else "report"
    as_of, effective = mention(raw.get("data_as_of")), mention(raw.get("effective_at"))
    times = tuple(m for m in (mention(item) for item in raw.get("times") or []) if m)
    return RecordFacts(
        doc_id=record.doc_id,
        event_ids=tuple(sorted({str(e) for e in raw.get("event_ids") or [] if e in known_events})),
        athletes=tuple(
            sorted({str(name).strip() for name in raw.get("athletes") or [] if str(name).strip()})
        ),
        issuer_kind=str(issuer),
        finality=str(finality),
        authority=authority_of(str(issuer), str(finality)),
        data_as_of_utc=as_of.utc if as_of else "",
        effective_utc=effective.utc if effective else "",
        times=times,
    )


def _load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def extract_records(
    records: Sequence[SourceRecord],
    events: Sequence[EventDoc],
    *,
    chat: ChatClient | None,
    model: str,
    cache_path: Path = CACHE_PATH,
) -> dict[str, RecordFacts]:
    catalog = event_catalog(events)
    known = {event.doc_id for event in events if event.synthetic}
    cache = _load_cache(cache_path)
    out: dict[str, RecordFacts] = {}
    changed = False
    for record in records:
        key = cache_key(record, catalog, model)
        entry = cache.get(record.doc_id)
        if not (isinstance(entry, Mapping) and entry.get("key") == key):
            if chat is None:
                raise RuntimeError(
                    f"{record.doc_id}: no cached extraction for this prompt and model, and no "
                    "LLM client to make one"
                )
            result = chat.chat(messages_for(record, catalog), model=model, schema=SCHEMA)
            entry = {"key": key, "model": model, "raw": result.data}
            cache[record.doc_id] = entry
            changed = True
        out[record.doc_id] = facts_from(record, entry["raw"], known)
    if changed:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        ordered = {doc_id: cache[doc_id] for doc_id in sorted(cache)}
        cache_path.write_text(json.dumps(ordered, indent=1, ensure_ascii=False) + "\n", "utf-8")
    return out


def facts_to_json(facts: RecordFacts) -> dict[str, Any]:
    return asdict(facts)
