# Source-record reading: validation of the model's answer, time zones, authority and the cache.
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from src.round2.corpus import Doc
from src.round2.events import EventDoc, parse_event
from src.round2.extract import (
    SCHEMA,
    authority_of,
    extract_records,
    facts_from,
    to_utc_text,
)
from src.round2.llm import CohereChat, LlmResult
from src.round2.records import SourceRecord

_RECORD = SourceRecord(
    doc_id="SYN-LA28-S011",
    title="LA 2028 men's 100 metres – scoreboard capture",
    source="Venue scoreboard operator",
    published_local="2028-07-23 21:09",
    zone="PDT",
    utc_offset_minutes=-420,
    published_utc=datetime(2028, 7, 24, 4, 9, tzinfo=UTC),
    body="Capture at 21:07 PDT. PROVISIONAL RESULTS: 3 Aurélien Bouchardy.",
)


def _event() -> EventDoc:
    doc = Doc(
        "SYN-LA28-004",
        "Athletics at the 2028 Summer Olympics – Men's 100 metres",
        "[Infobox Olympic event]\n  gold: Ondřej Bondarchuk\n  goldNOC: BUL\n\nFinal.",
        None,
        None,
        True,
        30,
    )
    event = parse_event(doc)
    assert event is not None
    return event


_RAW = {
    "event_ids": ["SYN-LA28-004", "SYN-LA28-999"],
    "athletes": ["Aurélien Bouchardy", " "],
    "issuer_kind": "venue_system",
    "finality": "provisional",
    "data_as_of": {"text": "21:07 PDT", "local": "2028-07-23 21:07", "zone": "PDT"},
    "effective_at": None,
    "times": [
        {"text": "21:07 PDT", "local": "2028-07-23 21:07", "zone": "PDT"},
        {"text": "garbled", "local": "soon", "zone": "PDT"},
    ],
}


class _Chat(CohereChat):
    def __init__(self, raw: Mapping[str, Any]) -> None:
        self.raw = raw
        self.calls = 0

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str = "m",
        schema: Mapping[str, Any] | None = None,
        max_tokens: int = 800,
    ) -> LlmResult:
        self.calls += 1
        assert schema == SCHEMA
        assert "SYN-LA28-004 | Athletics | Men's 100 metres" in messages[0]["content"]
        return LlmResult(json.dumps(self.raw), self.raw, 900, 80, 500, model, "CH_A")


def test_utc_conversion_by_zone_with_publication_zone_fallback() -> None:
    assert to_utc_text("2028-07-15 18:30", "PDT", 0) == "2028-07-16 01:30"
    assert to_utc_text("2028-07-16 01:30", "UTC", -420) == "2028-07-16 01:30"
    assert to_utc_text("2029-01-20 10:00", "CET", 0) == "2029-01-20 09:00"
    assert to_utc_text("2028-07-23 21:07", "", -420) == "2028-07-24 04:07"
    assert to_utc_text("next week", "PDT", -420) == ""


def test_authority_orders_finality_and_caps_third_parties() -> None:
    signed = authority_of("games_official", "final_signed")
    provisional = authority_of("venue_system", "provisional")
    blog_claiming_final = authority_of("news_or_blog", "final_signed")
    assert signed > provisional > authority_of("individual", "unverified_claim")
    assert blog_claiming_final <= authority_of("news_or_blog", "report")
    assert authority_of("commercial", "official_schedule") < authority_of(
        "games_official", "official_schedule"
    )


def test_model_answer_is_validated() -> None:
    facts = facts_from(_RECORD, _RAW, {"SYN-LA28-004"})
    assert facts.event_ids == ("SYN-LA28-004",)
    assert facts.athletes == ("Aurélien Bouchardy",)
    assert facts.data_as_of_utc == "2028-07-24 04:07"
    assert [time.utc for time in facts.times] == ["2028-07-24 04:07"]
    odd = facts_from(_RECORD, {"issuer_kind": "oracle", "finality": "gospel"}, set())
    assert (odd.issuer_kind, odd.finality, odd.event_ids) == ("individual", "report", ())


def test_cache_is_written_once_and_reused(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    chat = _Chat(_RAW)
    first = extract_records([_RECORD], [_event()], chat=chat, model="m", cache_path=cache)
    again = extract_records([_RECORD], [_event()], chat=None, model="m", cache_path=cache)
    assert first == again and chat.calls == 1
    stored = json.loads(cache.read_text(encoding="utf-8"))
    assert stored["SYN-LA28-S011"]["model"] == "m"
    with pytest.raises(RuntimeError, match="no cached extraction"):
        extract_records([_RECORD], [_event()], chat=None, model="other", cache_path=cache)
