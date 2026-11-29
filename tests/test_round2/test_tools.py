# Structured tools on scripted graph rows: aggregation, ties, absence and provenance rules.
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.round2.plan import Args, FilmFilter
from src.round2.tools import (
    NOT_IN_CORPUS,
    PARTIAL,
    _resolve_name,
    athlete_medals,
    distinct_medal_nations,
    event_fact,
    event_winners,
    events_won_by_nation,
    extreme_event,
    film_facts,
    films_by_director,
    nation_medal_leader,
    participation_trend,
    repeat_winners,
    succession,
)
from tests.test_round2.graphstub import event, medal, stub_tracer

_EVENTS = [
    event("E1", "Men's 60 kg", 2024, series="judo|60"),
    event("E2", "Men's 66 kg", 2024, series="judo|66"),
    event("E3", "Women's 48 kg", 2024, gender="women", series="judo|w48"),
]
_MEDALS = [
    medal("E1", "gold", "JPN", "Taro Sato"),
    medal("E1", "bronze", "FRA", "Luc Petit"),
    medal("E1", "bronze", "GEO", "Gia Beridze", slot=2),
    medal("E2", "gold", "FRA", "Jean Roux"),
    medal("E3", "gold", "JPN", "Aiko Mori"),
    medal("E3", "silver", "FRA", "Lea Blanc"),
]


def _medals_graph(events: list[dict[str, Any]], medals: list[dict[str, Any]]) -> Any:
    def respond(params: Mapping[str, Any]) -> list[Any]:
        kept = [
            row
            for row in events
            if params.get("yr", -1) < 0 or row["attributes"]["year"] == params["yr"]
        ]
        ids = {row["v_id"] for row in kept}
        return [{"events": kept}, {"medals": [m for m in medals if m["event_id"] in ids]}]

    return stub_tracer({"medals": respond, "events": lambda params: respond(params)[:1]})


def test_events_won_by_nation_lists_only_that_nation_and_cites_those_events() -> None:
    outcome = events_won_by_nation(_medals_graph(_EVENTS, _MEDALS), Args(year=2024, noc="JPN"))
    assert outcome.answer == [
        {"event": "Men's 60 kg", "gold": "Taro Sato"},
        {"event": "Women's 48 kg", "gold": "Aiko Mori"},
    ]
    assert outcome.citations == ("E1", "E3")


def test_leader_counts_by_colour_and_reports_ties() -> None:
    outcome = nation_medal_leader(_medals_graph(_EVENTS, _MEDALS), Args(year=2024))
    assert outcome.answer == {"noc": "JPN", "golds": 2}
    any_colour = nation_medal_leader(_medals_graph(_EVENTS, _MEDALS), Args(year=2024, colour="any"))
    assert any_colour.answer == {"noc": "FRA", "medals": 3}
    assert any_colour.citations == ("E1", "E2", "E3")
    tie = _MEDALS + [medal("E2", "silver", "JPN", "Ken Abe")]
    tied = nation_medal_leader(_medals_graph(_EVENTS, tie), Args(year=2024, colour="any"))
    assert tied.answer == [{"noc": "FRA", "medals": 3}, {"noc": "JPN", "medals": 3}]


def test_no_medals_is_not_in_corpus() -> None:
    outcome = nation_medal_leader(_medals_graph([], []), Args(sport="Curling", year=1900))
    assert outcome.status == NOT_IN_CORPUS and outcome.answer is None


def test_distinct_nations_counts_each_once() -> None:
    outcome = distinct_medal_nations(_medals_graph(_EVENTS, _MEDALS), Args(year=2024))
    assert outcome.answer == {"count": 2, "nations": ["FRA", "JPN"]}


def test_repeat_winners_need_two_games_in_one_series_and_skip_team_fields() -> None:
    events = [
        event("A", "Men's 60 kg", 2016, series="s60"),
        event("B", "Men's 60 kg", 2020, series="s60"),
        event("C", "Men's 66 kg", 2024, series="s66"),
        event("D", "Mixed team", 2020, gender="mixed", series="team"),
        event("F", "Mixed team", 2024, gender="mixed", series="team"),
    ]
    medals = [
        medal("A", "gold", "JPN", "Taro Sato"),
        medal("B", "gold", "JPN", "Taro Sato"),
        medal("C", "gold", "JPN", "Taro Sato"),
        medal("D", "gold", "FRA", "FRA team", team=True),
        medal("F", "gold", "FRA", "FRA team", team=True),
    ]
    outcome = repeat_winners(_medals_graph(events, medals), Args())
    assert outcome.answer == [
        {"athlete": "Taro Sato", "event": "Men's 60 kg", "years": [2016, 2020]}
    ]
    assert outcome.citations == ("A", "B")


def test_event_winners_partial_when_a_requested_edition_is_missing() -> None:
    events = [
        event("A", "Men's +100 kg", 2004),
        event("B", "Men's 100 kg", 2008),
        event("C", "Men's +100 kg", 2012),
    ]
    medals = [
        medal("A", "gold", "JPN", "Keiji Suzuki"),
        medal("B", "gold", "MGL", "Naidan Tuvshinbayar"),
        medal("C", "gold", "FRA", "Teddy Riner"),
    ]
    args = Args(event="men's +100 kg", gender="men", years=(2004, 2008, 2012))
    outcome = event_winners(_medals_graph(events, medals), args)
    assert outcome.status == PARTIAL
    assert outcome.answer == {
        "found": [{"year": 2004, "gold": "Keiji Suzuki"}, {"year": 2012, "gold": "Teddy Riner"}],
        "not_in_corpus": [2008],
    }
    assert outcome.citations == ("A", "C")


def test_event_winners_single_year_unawarded_and_missing_event() -> None:
    events = [event("A", "Men's 77 kg", 2016, sport="Weightlifting", unawarded=("gold: vacant",))]
    tracer = _medals_graph(events, [])
    vacant = event_winners(tracer, Args(event="men's 77 kg", year=2016))
    assert (vacant.status, vacant.answer, vacant.citations) == ("answered", "vacant", ("A",))
    missing = event_winners(tracer, Args(event="women's 4 × 100 metres relay", year=2028))
    assert missing.status == NOT_IN_CORPUS


def test_games_after_uses_the_games_in_the_graph() -> None:
    events = [
        event("A", "Women's floor", 2024, gender="women"),
        event("B", "Women's floor", 2028, gender="women"),
    ]
    medals = [medal("A", "gold", "USA", "Old Champ"), medal("B", "gold", "CHN", "New Champ")]
    games = [
        {"v_id": f"{year} Summer", "attributes": {"year": year, "season": "Summer"}}
        for year in (2020, 2024, 2028)
    ]

    def respond(params: Mapping[str, Any]) -> list[Any]:
        return [{"games": games}]

    stubbed = stub_tracer(
        {
            "games_list": respond,
            "medals": lambda params: [{"events": events}, {"medals": medals}],
        }
    )
    outcome = event_winners(
        stubbed, Args(event="women's floor", gender="women", games_after=2024, season="Summer")
    )
    assert outcome.answer == "New Champ"
    assert [step.query for step in stubbed.steps if step.tigergraph] == ["games_list", "medals"]


def test_trend_skips_unstated_values_and_reports_ties() -> None:
    events = [
        event("A", "Men's 80 kg", 2000, nations=14),
        event("B", "Men's 80 kg", 2004, nations=16),
        event("C", "Men's 80 kg", 2008, nations=-1),
        event("D", "Men's 80 kg", 2012, nations=16),
    ]
    outcome = participation_trend(_medals_graph(events, []), Args(event="men's 80 kg"))
    assert outcome.answer == {
        "rows": [
            {"year": 2000, "nations": 14},
            {"year": 2004, "nations": 16},
            {"year": 2012, "nations": 16},
        ],
        "max_year": [2004, 2012],
        "min_year": 2000,
    }
    assert outcome.citations == ("A", "B", "D")
    assert "1 edition(s) state none" in outcome.explanation


def test_extreme_event_cites_only_the_extreme_and_reports_coverage() -> None:
    events = [
        event("A", "Men's decathlon", 2024, nations=13),
        event("B", "Men's 100 metres", 2024, nations=70),
        event("C", "Men's marathon", 2024),
    ]
    outcome = extreme_event(_medals_graph(events, []), Args(year=2024, extreme="fewest"))
    assert outcome.answer == {"event": "Men's decathlon", "nations": 13}
    assert outcome.citations == ("A",)
    assert "2 of the 3" in outcome.explanation


def test_event_fact_unstated_attribute_is_not_in_corpus() -> None:
    events = [event("A", "Men's decathlon", 2024, competitors=22)]
    tracer = _medals_graph(events, [])
    assert event_fact(tracer, Args(event="men's decathlon", year=2024)).answer == 22
    assert (
        event_fact(tracer, Args(event="men's decathlon", year=2024, attribute="nations")).status
        == NOT_IN_CORPUS
    )


def _lookup(kind: str, rows: list[dict[str, str]]) -> Any:
    def respond(params: Mapping[str, Any]) -> list[Any]:
        needle = params["needle"]
        hits = [row for row in rows if needle in row["id"]]
        empty: dict[str, list[Any]] = {
            "athletes": [],
            "people": [],
            "films": [],
            "venues": [],
            "sources": [],
        }
        return [empty | {kind: hits}]

    return respond


def test_athlete_name_resolution_never_falls_back_to_a_surname() -> None:
    rows = [
        {"kind": "Athlete", "id": "caleb tolliver", "name": "Caleb Tolliver", "doc_id": ""},
        {"kind": "Athlete", "id": "tyler tolliver", "name": "Tyler Tolliver", "doc_id": ""},
    ]
    tracer = stub_tracer({"lookup": _lookup("athletes", rows)})
    outcome = athlete_medals(tracer, Args(athlete="Tolliver"))
    assert outcome.status == NOT_IN_CORPUS


def test_athlete_medals_filters_by_year_and_colour() -> None:
    record = [
        {
            "events": [
                event("A", "Women's beam", 2024, gender="women"),
                event("B", "Women's floor", 2028, gender="women"),
            ]
        },
        {
            "medals": [
                {
                    "athlete_id": "xinyi gu",
                    "athlete": "Xinyi Gu",
                    "event_id": "A",
                    "colour": "silver",
                    "slot": 1,
                    "noc": "CHN",
                },
                {
                    "athlete_id": "xinyi gu",
                    "athlete": "Xinyi Gu",
                    "event_id": "B",
                    "colour": "gold",
                    "slot": 1,
                    "noc": "CHN",
                },
            ]
        },
        {"results": []},
    ]
    rows = [{"kind": "Athlete", "id": "xinyi gu", "name": "Xinyi Gu", "doc_id": ""}]
    tracer = stub_tracer(
        {"lookup": _lookup("athletes", rows), "athlete_record": lambda params: record}
    )
    outcome = athlete_medals(tracer, Args(athlete="Gu Xinyi", year=2028))
    assert outcome.answer == [{"year": 2028, "event": "Women's floor", "medal": "gold"}]
    assert outcome.citations == ("B",)


def _film(film_id: str, title: str, year: int, budget: float, gross: float) -> dict[str, Any]:
    return {
        "v_id": film_id,
        "attributes": {
            "film_id": film_id,
            "title": title,
            "year": year,
            "budget_high": budget,
            "budget_low": budget,
            "budget_currency": "USD",
            "gross_low": gross,
            "gross_high": gross,
            "gross_currency": "USD",
        },
    }


def _films_tracer() -> Any:
    films = [
        _film("F1", "Duel", 1971, -1, -1),
        _film("F2", "Jaws", 1975, 9e6, 470e6),
        _film("F3", "Amistad", 1997, 39e6, 58e6),
    ]
    rows = [{"kind": "Person", "id": "steven spielberg", "name": "Steven Spielberg", "doc_id": ""}]
    return stub_tracer(
        {
            "lookup": _lookup("people", rows),
            "films_of": lambda params: [{"films": films}, {"directed": []}],
        }
    )


def test_film_year_filter_cites_survivors_only() -> None:
    args = Args(director="Steven Spielberg", film_filter=FilmFilter("year", "<", 1980))
    outcome = films_by_director(_films_tracer(), args)
    assert outcome.answer == [{"film": "Duel", "year": 1971}, {"film": "Jaws", "year": 1975}]
    assert outcome.citations == ("F1", "F2")


def test_film_ratio_filter_cites_every_comparable_film() -> None:
    args = Args(
        director="Steven Spielberg",
        film_filter=FilmFilter("gross_to_budget", "<", 2),
        answer_shape="single",
    )
    outcome = films_by_director(_films_tracer(), args)
    assert outcome.answer == "Amistad"
    assert outcome.citations == ("F2", "F3")


def _handover(
    successor: str, predecessor: str, term: str, *, explicit: bool = True
) -> dict[str, Any]:
    return {
        "successor_id": successor.casefold(),
        "successor": successor,
        "successor_doc": f"doc-{successor}",
        "predecessor_id": predecessor.casefold(),
        "predecessor": predecessor,
        "predecessor_doc": f"doc-{predecessor}",
        "office": "Governor of Missouri" if explicit else "Governor of Missouri",
        "office_explicit": explicit,
        "term_id": term,
    }


def test_succession_walks_paths_and_cites_each_page_read() -> None:
    handovers = [
        _handover("Matt Blunt", "Bob Holden", "doc-Matt Blunt#main"),
        _handover("Matt Blunt", "Bob Holden", "doc-Bob Holden#main"),
        _handover("Bob Holden", "Roger Wilson", "doc-Bob Holden#main"),
        _handover("Jay Nixon", "Matt Blunt", "doc-Matt Blunt#main"),
    ]
    rows = [
        {"kind": "Person", "id": "matt blunt", "name": "Matt Blunt", "doc_id": "doc-Matt Blunt"}
    ]
    tracer = stub_tracer(
        {"lookup": _lookup("people", rows), "succession": lambda params: [{"handovers": handovers}]}
    )
    args = Args(
        person="Matt Blunt",
        office="governor of Missouri",
        paths=(("predecessor",), ("predecessor", "predecessor"), ("successor",)),
    )
    outcome = succession(tracer, args)
    assert outcome.answer == ["Bob Holden", "Roger Wilson", "Jay Nixon"]
    assert outcome.citations == ("doc-Bob Holden", "doc-Matt Blunt")


def test_succession_missing_hop_is_partial() -> None:
    handovers = [_handover("Matt Blunt", "Bob Holden", "doc-Matt Blunt#main")]
    rows = [
        {"kind": "Person", "id": "matt blunt", "name": "Matt Blunt", "doc_id": "doc-Matt Blunt"}
    ]
    tracer = stub_tracer(
        {"lookup": _lookup("people", rows), "succession": lambda params: [{"handovers": handovers}]}
    )
    outcome = succession(
        tracer, Args(person="Matt Blunt", paths=(("predecessor",), ("successor",)))
    )
    assert (outcome.status, outcome.answer) == (PARTIAL, ["Bob Holden", None])


def _term(person: str, office: str, start: int, end: int, doc: str) -> dict[str, Any]:
    return {
        "term_id": f"{doc}#main",
        "office": office,
        "office_explicit": True,
        "start_year": start,
        "end_year": end,
        "start_text": f"January {start}",
        "end_text": f"January {end}" if end > 0 else "",
        "person_id": person.casefold(),
        "person": person,
    }


def test_office_holders_by_year_and_all() -> None:
    from src.round2.tools import office_holders

    terms = [
        _term("Bob Holden", "Governor of Missouri", 2001, 2005, "D1"),
        _term("Matt Blunt", "Governor of Missouri", 2005, 2009, "D2"),
        _term("Matt Blunt", "Secretary of State of Missouri", 2001, 2005, "D2"),
        _term("Jay Nixon", "Governor of Missouri", 2009, -1, "D3"),
    ]
    tracer = stub_tracer({"office_terms": lambda params: [{"terms": terms}]})
    in_2006 = office_holders(
        tracer, Args(office="Governor of Missouri", year=2006, answer_shape="single")
    )
    assert (in_2006.answer, in_2006.citations) == ("Matt Blunt", ("D2",))
    later = office_holders(tracer, Args(office="Governor of Missouri", year=2015))
    assert [row["person"] for row in later.answer] == ["Jay Nixon"]
    everyone = office_holders(tracer, Args(office="Governor of Missouri"))
    assert [row["person"] for row in everyone.answer] == ["Bob Holden", "Matt Blunt", "Jay Nixon"]
    assert (
        office_holders(tracer, Args(office="Governor of Missouri", year=1990)).status
        == NOT_IN_CORPUS
    )


def test_any_colour_lists_every_medallist_in_podium_order() -> None:
    events = [event("A", "Men's sabre", 2028, sport="Fencing")]
    medals = [
        medal("A", "bronze", "CRO", "Marek W", slot=2),
        medal("A", "gold", "CHN", "Yuchen Jing"),
        medal("A", "bronze", "FRA", "Mathis D"),
    ]
    outcome = event_winners(
        _medals_graph(events, medals), Args(event="men's sabre", year=2028, colour="any")
    )
    assert outcome.answer == [
        {"medal": "gold", "athlete": "Yuchen Jing", "noc": "CHN"},
        {"medal": "bronze", "athlete": "Mathis D", "noc": "FRA"},
        {"medal": "bronze", "athlete": "Marek W", "noc": "CRO"},
    ]


def test_a_short_given_name_resolves_to_its_full_form() -> None:
    rows = [{"kind": "Person", "id": "douglas wilder", "name": "Douglas Wilder", "doc_id": "D"}]
    tracer = stub_tracer({"lookup": _lookup("people", rows)})
    assert [row["name"] for row in _resolve_name(tracer, "Doug Wilder", "Person")] == [
        "Douglas Wilder"
    ]
    assert _resolve_name(tracer, "Do Wilder", "Person") == []


def test_film_facts_reads_the_credits_on_the_film_vertex() -> None:
    rows = [{"kind": "Film", "id": "gattaca", "name": "Gattaca", "doc_id": "gattaca"}]
    film = {
        "v_id": "gattaca",
        "attributes": {"title": "Gattaca", "year": 1997, "credits": "Music by: Michael Nyman."},
    }
    tracer = stub_tracer(
        {
            "lookup": _lookup("films", rows),
            "film_detail": lambda params: [{"films": [film]}, {"directed": []}],
        }
    )
    outcome = film_facts(tracer, Args(film="Gattaca", fields=("credits",)))
    assert outcome is not None
    assert (outcome.status, outcome.answer) == ("answered", "Music by: Michael Nyman.")
    assert outcome.citations == ("gattaca",)
