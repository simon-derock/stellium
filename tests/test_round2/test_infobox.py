# Generic infobox parser shared by every corpus document type.
from __future__ import annotations

from src.round2.infobox import parse_infobox, split_box

_EVENT = (
    "[Infobox Olympic event]\n"
    "  event: Men's sabre\n"
    "  games: 2028 Summer\n"
    "  bronze: Mathis Delaunay\n"
    "  bronze2: Marek Wróblewski\n"
    "  empty:\n"
    "\n"
    "The men's sabre took place on 16 July.\n\nResults table\nRank | Athlete"
)


def test_parse_infobox_reads_kind_fields_and_body() -> None:
    box = parse_infobox(_EVENT)
    assert box is not None
    assert box.kind == "olympic event"
    assert box.get("bronze2") == "Marek Wróblewski"
    assert box.get("empty") is None and box.get("absent") is None
    assert box.body.startswith("The men's sabre")


def test_parse_infobox_is_case_insensitive_and_keeps_slash_keys() -> None:
    box = parse_infobox("[infobox officeholder]\n  jr/sr: United States Senator\n\nBody")
    assert box is not None and box.kind == "officeholder"
    assert box.get("jr/sr") == "United States Senator"


def test_document_without_box_is_all_body() -> None:
    assert parse_infobox("Robert Legato (born 1956) is an editor.") is None
    assert split_box("plain text") == ("", "plain text")
