# Film parser: titles, directors, release year and money ranges with currencies.
from __future__ import annotations

import pytest

from src.round2.corpus import Doc
from src.round2.films import (
    Money,
    film_credits,
    film_title,
    parse_film,
    parse_money,
    split_directors,
)


@pytest.mark.parametrize(
    ("raw", "low", "high", "currency"),
    [
        ("$39 million", 39e6, 39e6, "USD"),
        ("$56–63 million", 56e6, 63e6, "USD"),
        ("$1.058 billion", 1.058e9, 1.058e9, "USD"),
        ("$65–70million", 65e6, 70e6, "USD"),
        ("$7,266,383", 7266383.0, 7266383.0, "USD"),
        ("US$6.5 million", 6.5e6, 6.5e6, "USD"),
        ("£2 million", 2e6, 2e6, "GBP"),
        ("₹24.48 crore", 24.48e7, 24.48e7, "INR"),
        ("93 million", 93e6, 93e6, None),
        ("13–19 crore", 13e7, 19e7, "INR"),
        ("30 lakh", 30e5, 30e5, "INR"),
    ],
)
def test_parse_money(raw: str, low: float, high: float, currency: str | None) -> None:
    money = parse_money(raw)
    assert money is not None
    assert money.low == pytest.approx(low) and money.high == pytest.approx(high)
    assert money.currency == currency


def test_parse_money_ignores_trailing_notes_and_empty_fields() -> None:
    money = parse_money("$482.3millionThis is the cumulative box office gross.")
    assert money == Money(482.3e6, 482.3e6, "USD", money.raw if money else "")
    assert parse_money(None) is None and parse_money("unknown") is None


def test_film_title_strips_disambiguation() -> None:
    assert film_title("Splash (film)") == "Splash"
    assert film_title("How the Grinch Stole Christmas (2000 film)") == (
        "How the Grinch Stole Christmas"
    )
    assert film_title("Jurassic Park") == "Jurassic Park"


def test_split_directors_handles_lists_and_bullets() -> None:
    assert split_directors("* Joel Coen, Ethan Coen") == ("Joel Coen", "Ethan Coen")
    assert split_directors("Steven E. de Souza") == ("Steven E. de Souza",)
    assert split_directors(None) == ()


def test_parse_film_reads_the_box() -> None:
    text = (
        "[Infobox film]\n  name: Amistad\n  director: Steven Spielberg\n"
        "  released: 1997-12-10\n  budget: $39 million\n  gross: $58.3 million\n\nBody."
    )
    film = parse_film(Doc("Q472361", "Amistad (film)", text, None, None, False, 10))
    assert film is not None
    assert (film.title, film.directors, film.year) == ("Amistad", ("Steven Spielberg",), 1997)
    assert film.budget is not None and film.gross is not None
    assert film.gross.low / film.budget.high < 2
    assert (
        parse_film(Doc("Q1", "X", "[Infobox person]\n  name: X\n\nB", None, None, False, 1)) is None
    )


def test_film_credits_keep_the_people_fields_in_order() -> None:
    fields = {"music": "George Fenton", "starring": "* Bill Murray, Andie MacDowell"}
    fields |= {"director": "Harold Ramis", "budget": "$14.6 million"}
    assert film_credits(fields) == (
        "Directed by: Harold Ramis. Starring: Bill Murray, Andie MacDowell. Music by: George Fenton."
    )
