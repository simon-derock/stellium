# Officeholder parser: numbered term groups, ordinals, inherited offices and seat names.
from __future__ import annotations

from src.round2.corpus import Doc
from src.round2.offices import parse_offices, split_office

_HUNT = (
    "[Infobox officeholder]\n"
    "  name: Jim Hunt\n"
    "  order: 69th and 71st Governor of North Carolina\n"
    "  term_start: January 9, 1993\n"
    "  term_end: January 6, 2001\n"
    "  predecessor: James G. Martin\n"
    "  successor: Mike Easley\n"
    "  term_start1: January 8, 1977\n"
    "  term_end1: January 5, 1985\n"
    "  predecessor1: James Holshouser\n"
    "  successor1: James G. Martin\n"
    "  office2: 27th Lieutenant Governor of North Carolina\n"
    "  term_start2: January 5, 1973\n"
    "  term_end2: January 8, 1977\n"
    "  predecessor2: Hoyt Patrick Taylor Jr.\n"
    "  successor2: Position abolished\n"
    "\nBody."
)


def _doc(text: str, title: str = "Jim Hunt") -> Doc:
    return Doc("Q880570", title, text, None, None, False, 10)


def test_split_office_strips_every_ordinal() -> None:
    assert split_office("69th and 71st Governor of North Carolina") == (
        "Governor of North Carolina",
        ("69th", "71st"),
    )
    assert split_office("72nd Governor of Maine") == ("Governor of Maine", ("72nd",))
    assert split_office("President of Nauru") == ("President of Nauru", ())


def test_groups_inherit_the_previous_office_and_say_so() -> None:
    terms = parse_offices(_doc(_HUNT))
    assert [(term.group, term.office, term.office_explicit) for term in terms] == [
        ("", "Governor of North Carolina", True),
        ("1", "Governor of North Carolina", False),
        ("2", "Lieutenant Governor of North Carolina", True),
    ]
    assert (terms[1].start_year, terms[1].end_year) == (1977, 1985)
    assert terms[1].predecessor == "James Holshouser" and terms[0].ordinals == ("69th", "71st")


def test_placeholder_successors_are_not_people() -> None:
    terms = parse_offices(_doc(_HUNT))
    assert terms[2].successor is None and terms[2].predecessor == "Hoyt Patrick Taylor Jr."


def test_senate_seat_is_named_from_seat_and_state() -> None:
    text = (
        "[Infobox officeholder]\n  name: Angus King\n  jr/sr: United States Senator\n"
        "  state: Maine\n  term_start: January 3, 2013\n  predecessor: Olympia Snowe\n"
        "  order1: 72nd Governor of Maine\n  term_start1: January 5, 1995\n"
        "  predecessor1: John R. McKernan Jr.\n  successor1: John Baldacci\n\nBody."
    )
    terms = parse_offices(_doc(text, "Angus King"))
    assert [term.office for term in terms] == [
        "United States Senator from Maine",
        "Governor of Maine",
    ]
    assert terms[1].successor == "John Baldacci"


def test_other_boxes_have_no_terms() -> None:
    assert parse_offices(_doc("[Infobox person]\n  name: X\n\nBody")) == []
