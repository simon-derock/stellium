# Olympic event parser: title facets, shared medals, team flags, result tables and sections.
from __future__ import annotations

import pytest

from src.round2.corpus import Doc
from src.round2.events import (
    Medal,
    ResultRow,
    canonical_label,
    gender_of,
    leading_int,
    numbers_of,
    parse_event,
    parse_results_table,
)

_TRIPLE_JUMP = (
    "[Infobox Olympic event]\n"
    "  event: Women's triple jump\n"
    "  games: 2028 Summer\n"
    "  venue: Los Angeles Memorial Coliseum\n"
    "  date: 29–30 July 2028\n"
    "  competitors: 27\n"
    "  nations: 24\n"
    "  gold: Elin Bergkvist\n"
    "  goldNOC: FIN\n"
    "  silver: Kateryna Hrytsenko\n"
    "  silverNOC: CRO\n"
    "  bronze: Capucine Fournel\n"
    "  bronzeNOC: SUI\n"
    "\n"
    "The women's triple jump took place on 29–30 July.\n\n"
    "Medal reallocation\n"
    "Kateryna Novaković of CZE originally finished first, but was disqualified.\n\n"
    "Results table\n"
    "Rank | Athlete | Nation | Mark\n"
    "1 | Elin Bergkvist | FIN | 14.92 m\n"
    "DSQ | Kateryna Novaković | CZE | 15.19 m"
)


def _doc(title: str, text: str, synthetic: bool = False) -> Doc:
    return Doc("D1", title, text, None, None, synthetic, 100)


def test_parse_event_reads_facets_counts_medals_and_sections() -> None:
    title = "Athletics at the 2028 Summer Olympics – Women's triple jump"
    event = parse_event(_doc(title, _TRIPLE_JUMP, synthetic=True))
    assert event is not None
    assert (event.sport, event.year, event.season, event.name) == (
        "Athletics",
        2028,
        "Summer",
        "Women's triple jump",
    )
    assert event.gender == "women" and event.numbers == ()
    assert event.series_key == "athletics|summer|women's triple jump"
    assert (event.competitors, event.nations, event.is_team) == (27, 24, False)
    assert event.medals[0] == Medal("gold", "Elin Bergkvist", "FIN", False)
    assert (
        event.section(
            "Medal reallocation",
        )
        is not None
    )
    assert event.results[-1] == ResultRow(None, "DSQ", "Kateryna Novaković", "CZE", "15.19 m")


def test_shared_medals_read_both_noc_spellings() -> None:
    text = (
        "[Infobox Olympic event]\n  games: 2028 Summer\n"
        "  gold: A One\n  goldNOC: CHN\n"
        "  bronze: B Two\n  bronzeNOC: FRA\n"
        "  bronze2: C Three\n  bronzeNOC2: CRO\n"
        "  silver: D Four\n  silverNOC: IND\n"
        "  silver2: E Five\n  silver2NOC: USA\n\nBody."
    )
    event = parse_event(_doc("Fencing at the 2028 Summer Olympics – Men's sabre", text))
    assert event is not None
    assert [(medal.colour, medal.noc) for medal in event.medals] == [
        ("gold", "CHN"),
        ("silver", "IND"),
        ("silver", "USA"),
        ("bronze", "FRA"),
        ("bronze", "CRO"),
    ]


def test_team_events_are_flagged_from_any_medal_field() -> None:
    text = (
        "[Infobox Olympic event]\n  games: 2016 Summer\n"
        "  gold: Simone BilesGabby Douglas\n  goldNOC: USA\n  silver: Solo Name\n\nBody."
    )
    event = parse_event(_doc("Gymnastics at the 2016 Summer Olympics – Women's team", text))
    assert event is not None and event.is_team
    assert event.medals[0].team and not event.medals[1].team


def test_non_event_documents_are_skipped() -> None:
    assert parse_event(_doc("Cocoon (film)", "[Infobox film]\n  director: Ron Howard\n\nx")) is None
    assert parse_event(_doc("Some list", "[Infobox Olympic event]\n  games: 2016\n\nx")) is None


def test_nation_only_fields_are_team_medals_and_unawarded_medals_are_facts() -> None:
    text = (
        "[Infobox Olympic event]\n"
        "  gold: FRA (2nd title)\n"
        "  silver: Petr Novak\n  silverNOC: CZE\n"
        "  bronze: not awarded\n"
        "\nBody."
    )
    event = parse_event(_doc("Volleyball at the 2024 Summer Olympics – Men's tournament", text))
    assert event is not None
    assert [(medal.colour, medal.noc, medal.team) for medal in event.medals] == [
        ("gold", "FRA", True),
        ("silver", "CZE", False),
    ]
    assert event.unawarded == ("bronze: not awarded",)


def test_team_tournaments_read_placings_as_medals() -> None:
    text = (
        "[Infobox international football competition]\n"
        "  num_teams: 16\n"
        "  champion_other: 23 CMR\n"
        "  second_other: ESP\n"
        "  third_other: CHI\n"
        "  fourth_other: USA\n"
        "\nThe men's tournament."
    )
    event = parse_event(_doc("Football at the 2000 Summer Olympics – Men's tournament", text))
    assert event is not None
    assert [(medal.colour, medal.noc, medal.team) for medal in event.medals] == [
        ("gold", "CMR", True),
        ("silver", "ESP", True),
        ("bronze", "CHI", True),
    ]
    assert event.nations == 16 and event.is_team


def test_placing_without_a_code_keeps_the_name_and_no_noc() -> None:
    text = "[Infobox rugby tournament]\n  champion: Fiji\n  third: South Africa\n\nx"
    event = parse_event(_doc("Rugby sevens at the 2016 Summer Olympics – Men's tournament", text))
    assert event is not None
    assert [(medal.colour, medal.athlete, medal.noc) for medal in event.medals] == [
        ("gold", "Fiji", None),
        ("bronze", "South Africa", None),
    ]


def test_titled_article_without_an_infobox_is_still_an_event() -> None:
    text = "These are the official results.\n\nQualifying round\nThirty riders raced."
    event = parse_event(
        _doc("Cycling at the 1992 Summer Olympics – Men's individual pursuit", text)
    )
    assert event is not None
    assert (event.sport, event.year, event.gender, event.medals) == ("Cycling", 1992, "men", ())
    assert event.section("Qualifying round") == "Thirty riders raced."


@pytest.mark.parametrize(
    ("name", "gender"),
    [
        ("Women's 63 kg", "women"),
        ("Men's +100 kg", "men"),
        ("Mixed 10 metre air pistol team", "mixed"),
        ("Two-woman", "women"),
        ("Two-man", "men"),
        ("Star", None),
    ],
)
def test_gender_of(name: str, gender: str | None) -> None:
    assert gender_of(name) == gender


def test_numbers_keep_signs_and_thousands_so_matching_is_strict() -> None:
    assert numbers_of("Men's +100 kg") == ("+100",)
    assert numbers_of("Women's 4 × 100 metres relay") == ("4", "100")
    assert numbers_of("Men's 10,000 metres") == ("10000",)


def test_canonical_label_absorbs_spelling_drift() -> None:
    assert canonical_label("Women's 50-metre freestyle") == canonical_label(
        "Women's 50 metres freestyle"
    )
    assert canonical_label("Women's Omnium") == canonical_label("Women's omnium")


def test_leading_int_and_tables_without_athlete_column() -> None:
    assert leading_int("40 (10 teams)") == 40 and leading_int("1,234") == 1234
    assert leading_int("teams") is None and leading_int(None) is None
    assert parse_results_table("Heat | Lane\n1 | 4") == ()
