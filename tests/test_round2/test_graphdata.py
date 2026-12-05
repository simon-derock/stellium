# Corpus to graph rows on a tiny corpus with one document of every kind.
from __future__ import annotations

import pytest

from src.round2.corpus import Doc
from src.round2.extract import RecordFacts, TimeMention
from src.round2.graphdata import GraphData, build_graph, check_against_schema, doc_kind
from src.round2.schema import UNKNOWN_NUMBER

_EVENT = Doc(
    "SYN-LA28-E001",
    "Fencing at the 2028 Summer Olympics – Men's sabre",
    "[Infobox Olympic event]\n"
    "  venue: Anaheim Convention Center\n"
    "  competitors: 32\n"
    "  gold: Áron Kovács\n  goldNOC: HUN\n"
    "  silver: Oh Sang-min\n  silverNOC: KOR\n"
    "  bronze: Luca Ferri\n  bronzeNOC: ITA\n"
    "  bronze2: Sam Okafor\n  bronze2NOC: USA\n"
    "\n"
    "The men's sabre was held on 1 August.\n\n"
    "Results table\n"
    "Rank | Athlete | Nation | Score\n"
    "1 | Áron Kovács | HUN | 15\n"
    "DSQ | Ivan Petrov | BUL | 9",
    None,
    None,
    True,
    120,
)
_RELAY = Doc(
    "Q1",
    "Athletics at the 2024 Summer Olympics – Men's 4 × 100 metres relay",
    "[Infobox Olympic event]\n  nations: 16\n  gold: CANAaron Brown\n  goldNOC: CAN\n\nRace.",
    "https://en.wikipedia.org/wiki/x",
    "Q1",
    False,
    50,
)
_FILM = Doc(
    "Q2",
    "Splash (film)",
    "[Infobox film]\n  director: Ron Howard\n  released: 1984\n  budget: $8 million\n\nPlot.",
    None,
    "Q2",
    False,
    40,
)
_HOWARD = Doc(
    "Q3", "Ron Howard", "[Infobox person]\n  name: Ron Howard\n\nDirector.", None, None, False, 20
)
_KING = Doc(
    "Q4",
    "Angus King",
    "[Infobox officeholder]\n"
    "  name: Angus King\n"
    "  office: 72nd Governor of Maine\n"
    "  term_start: January 5, 1995\n"
    "  term_end: January 8, 2003\n"
    "  predecessor: Jock McKernan\n"
    "  successor: John Baldacci\n"
    "\nGovernor.",
    None,
    None,
    False,
    30,
)
_MCKERNAN = Doc(
    "Q5",
    "John R. McKernan Jr. (politician)",
    "[Infobox officeholder]\n"
    "  name: Jock McKernan\n"
    "  office: 71st Governor of Maine\n"
    "  term_start: January 7, 1987\n"
    "  term_end: January 5, 1995\n"
    "  successor: Angus King\n"
    "\nGovernor.",
    None,
    None,
    False,
    30,
)
_RECORD = Doc(
    "SYN-LA28-S001",
    "Scoreboard capture",
    "[Synthetic document: this record describes fictional LA 2028 events.]\n\n"
    "Source: Venue scoreboard (provisional)\n"
    "Published: 2028-08-01 21:07 PDT (UTC−07:00)\n\n"
    "Bronze: Luca Ferri.",
    None,
    None,
    True,
    25,
)
_CORPUS = [_EVENT, _RELAY, _FILM, _HOWARD, _KING, _MCKERNAN, _RECORD]


@pytest.fixture(scope="module")
def graph() -> GraphData:
    built = build_graph(_CORPUS)
    check_against_schema(built)
    return built


def _edges(graph: GraphData, kind: str) -> list[tuple[str, str, dict[str, object]]]:
    rows = [row for row in graph.edges.values() if row.kind == kind]
    return [(row.source_id, row.target_id, dict(row.attrs)) for row in rows]


def test_every_document_is_a_vertex_with_its_kind(graph: GraphData) -> None:
    kinds = {doc_id: attrs["kind"] for doc_id, attrs in graph.vertices["Document"].items()}
    assert kinds == {
        "SYN-LA28-E001": "event",
        "Q1": "event",
        "Q2": "film",
        "Q3": "other",
        "Q4": "officeholder",
        "Q5": "officeholder",
        "SYN-LA28-S001": "record",
    }
    assert doc_kind(_HOWARD) == ("other", None)


def test_event_facets_and_unknown_counts(graph: GraphData) -> None:
    sabre = graph.vertices["Event"]["SYN-LA28-E001"]
    assert (sabre["competitors"], sabre["nations"], sabre["gender"]) == (32, UNKNOWN_NUMBER, "men")
    relay = graph.vertices["Event"]["Q1"]
    assert relay["numbers"] == ["4", "100"] and relay["nations"] == 16
    assert set(graph.vertices["Games"]) == {"2028 Summer", "2024 Summer"}
    assert ("SYN-LA28-E001", "anaheim convention center", {}) in _edges(graph, "HELD_AT")


def test_shared_bronzes_are_parallel_edges_and_team_medals_skip_careers(graph: GraphData) -> None:
    medals = [(src, attrs["colour"], attrs["slot"]) for src, _, attrs in _edges(graph, "MEDAL_FOR")]
    assert ("ITA", "bronze", 1) in medals and ("USA", "bronze", 2) in medals
    won = _edges(graph, "WON")
    assert ("aron kovacs", "SYN-LA28-E001", {"colour": "gold", "noc": "HUN", "slot": 1}) in won
    # The relay gold is a flattened team field: credited to CAN, never to an athlete.
    assert all(target != "Q1" for _, target, _ in won)
    relay_gold = [attrs for src, target, attrs in _edges(graph, "MEDAL_FOR") if target == "Q1"]
    assert relay_gold == [{"colour": "gold", "slot": 1, "team": True, "holder": "CANAaron Brown"}]


def test_result_rows_keep_disqualifications(graph: GraphData) -> None:
    rows = graph.vertices["ResultRow"]
    assert rows["SYN-LA28-E001#r1"] == {
        "place": UNKNOWN_NUMBER,
        "status": "DSQ",
        "athlete": "Ivan Petrov",
        "noc": "BUL",
        "mark": "9",
    }
    assert ("ivan petrov", "SYN-LA28-E001#r1", {}) in _edges(graph, "ACHIEVED")


def test_people_resolve_to_their_article_across_name_forms(graph: GraphData) -> None:
    people = graph.vertices["Person"]
    assert people["ron howard"] == {"name": "Ron Howard", "doc_id": "Q3"}
    assert people["john r. mckernan jr."] == {"name": "John R. McKernan Jr.", "doc_id": "Q5"}
    assert "jock mckernan" not in people
    assert people["john baldacci"]["doc_id"] == ""
    succeeded = [(src, target) for src, target, _ in _edges(graph, "SUCCEEDED")]
    # King's page and McKernan's page both state the handover: two edges, one per source.
    assert succeeded.count(("angus king", "john r. mckernan jr.")) == 2
    assert ("john baldacci", "angus king") in succeeded
    assert ("ron howard", "Q2", {}) in _edges(graph, "DIRECTED")


def test_film_money_and_record_times(graph: GraphData) -> None:
    splash = graph.vertices["Film"]["Q2"]
    assert (splash["budget_low"], splash["gross_low"], splash["year"]) == (
        8_000_000,
        UNKNOWN_NUMBER,
        1984,
    )
    record = graph.vertices["SourceRecord"]["SYN-LA28-S001"]
    assert record["published_utc"] == "2028-08-02 04:07:00"
    assert ("SYN-LA28-S001", "venue scoreboard (provisional)", {}) in _edges(graph, "PUBLISHED_BY")


def test_sections_hang_off_their_document(graph: GraphData) -> None:
    sections = {
        target: graph.vertices["Section"][target]["heading"]
        for src, target, _ in _edges(graph, "HAS_SECTION")
        if src == "SYN-LA28-E001"
    }
    assert sections == {"SYN-LA28-E001#s0": "", "SYN-LA28-E001#s1": "Results table"}


def test_counts_cover_vertices_and_edges(graph: GraphData) -> None:
    counts = graph.counts()
    assert counts["Document"] == len(_CORPUS)
    assert counts["DESCRIBED_IN"] == 2 + 1 + 2 + 1


def test_vertex_merge_fills_only_unset_attributes() -> None:
    graph = GraphData()
    graph.vertex("Person", "p", name="A", doc_id="")
    graph.vertex("Person", "p", name="B", doc_id="Q9")
    assert graph.vertices["Person"]["p"] == {"name": "A", "doc_id": "Q9"}


def test_schema_check_rejects_drift_and_dangling_edges() -> None:
    graph = GraphData()
    graph.vertex("Noc", "JPN", code="JPN", extra="x")
    with pytest.raises(ValueError, match="attributes"):
        check_against_schema(graph)
    dangling = GraphData()
    dangling.vertex("Noc", "JPN", code="JPN")
    dangling.edge(
        "MEDAL_FOR",
        ("Noc", "JPN"),
        ("Event", "nope"),
        colour="gold",
        slot=1,
        team=False,
        holder="x",
    )
    with pytest.raises(ValueError, match="missing target"):
        check_against_schema(dangling)
    wrong_pair = GraphData()
    wrong_pair.vertex("Noc", "JPN", code="JPN")
    wrong_pair.edge("HELD_AT", ("Noc", "JPN"), ("Noc", "JPN"))
    with pytest.raises(ValueError, match="not declared"):
        check_against_schema(wrong_pair)


def _facts(doc_id: str, events: tuple[str, ...], athletes: tuple[str, ...]) -> RecordFacts:
    return RecordFacts(
        doc_id=doc_id,
        event_ids=events,
        athletes=athletes,
        issuer_kind="venue_system",
        finality="provisional",
        authority=22,
        data_as_of_utc="2028-08-02 04:05",
        effective_utc="",
        times=(TimeMention("21:05 PDT", "2028-08-01 21:05", "PDT", "2028-08-02 04:05"),),
    )


def test_records_link_to_events_and_known_athletes_only() -> None:
    facts = {
        "SYN-LA28-S001": _facts("SYN-LA28-S001", ("SYN-LA28-E001",), ("Luca Ferri", "Reserve R1"))
    }
    graph = build_graph(_CORPUS, facts)
    check_against_schema(graph)
    assert ("SYN-LA28-S001", "SYN-LA28-E001", {}) in _edges(graph, "ABOUT")
    assert _edges(graph, "MENTIONS") == [("SYN-LA28-S001", "luca ferri", {})]
    record = graph.vertices["SourceRecord"]["SYN-LA28-S001"]
    assert record["named"] == ["Luca Ferri", "Reserve R1"]
    assert record["times"] == ["21:05 PDT = 2028-08-02 04:05 UTC"]
    assert record["authority"] == 22


def test_named_athletes_overrule_a_wrong_event_choice() -> None:
    # The model said the relay (not an LA 2028 event of these athletes); the record names two
    # sabre fencers, so it is about the sabre.
    facts = {"SYN-LA28-S001": _facts("SYN-LA28-S001", ("Q1",), ("Áron Kovács", "Ivan Petrov"))}
    graph = build_graph(_CORPUS, facts)
    assert [target for _, target, _ in _edges(graph, "ABOUT")] == ["SYN-LA28-E001"]


def test_records_without_facts_load_with_unknown_reading() -> None:
    record = build_graph(_CORPUS).vertices["SourceRecord"]["SYN-LA28-S001"]
    assert (record["authority"], record["finality"], record["times"]) == (UNKNOWN_NUMBER, "", [])


def test_sections_are_linked_in_reading_order_and_indexed_by_word(graph: GraphData) -> None:
    links = _edges(graph, "NEXT_SECTION")
    assert ("SYN-LA28-E001#s0", "SYN-LA28-E001#s1", {}) in links
    words = {
        target: attrs["tf"] for src, target, attrs in _edges(graph, "HAS_WORD") if src == "Q2#s0"
    }
    assert words["splash"] == 1 and "the" not in words
    section = graph.vertices["Section"]["Q2#s0"]
    assert section["length"] == sum(int(str(tf)) for tf in words.values())
    assert set(words) <= set(graph.vertices["Word"])


def test_titles_and_offices_keep_folded_keys_for_lookups(graph: GraphData) -> None:
    assert graph.vertices["Film"]["Q2"]["title_key"] == "splash"
    offices = [str(attrs["office_key"]) for attrs in graph.vertices["OfficeTerm"].values()]
    assert all(key == key.casefold() for key in offices) and any(offices)
