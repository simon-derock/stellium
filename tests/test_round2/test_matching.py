from __future__ import annotations

import pytest

from src.round2.matching import best_matches, match_score, numbers_in, words_in


@pytest.mark.parametrize(
    ("query", "candidate"),
    [
        ("women's 10 m air rifle", "Women's 10 metre air rifle"),
        ("women's 50m freestyle", "Women's 50-metre freestyle"),
        ("women's cross-country mountain bike race", "Women's cross-country"),
        ("men's +100 kg", "Men's +100 kg"),
        ("Men's 4x100 metres relay", "Men's 4 × 100 metres relay"),
        ("men's 63.5 kg boxing", "Men's 63.5 kg"),
    ],
)
def test_same_event_in_other_words(query: str, candidate: str) -> None:
    assert match_score(query, candidate) is not None


@pytest.mark.parametrize(
    ("query", "candidate"),
    [
        ("men's +100 kg", "Men's 100 kg"),
        ("women's 4 × 100 metres relay", "Women's 4 × 400 metres relay"),
        ("women's 4 × 100 metres relay", "Men's 4 × 100 metres relay"),
        ("women's road race", "Women's cross-country"),
        ("men's sabre", "Men's foil"),
    ],
)
def test_different_events_never_match(query: str, candidate: str) -> None:
    assert match_score(query, candidate) is None


def test_gender_given_separately_overrides_the_name() -> None:
    assert match_score("10 metre air rifle", "Women's 10 metre air rifle", "women") is not None
    assert match_score("10 metre air rifle", "Men's 10 metre air rifle", "women") is None


def test_exact_words_outrank_containment_and_overlap() -> None:
    candidates = [
        ("a", "Men's individual road race"),
        ("b", "Men's road time trial"),
        ("c", "Men's road race"),
    ]
    assert [item[0] for item in best_matches("men's road race", candidates)] == ["c"]


def test_ties_are_kept_for_grouping_across_years() -> None:
    candidates = [("2016", "Women's 800 metres"), ("2020", "Women's 800 metres")]
    assert [item[0] for item in best_matches("women's 800 m", candidates)] == ["2016", "2020"]
    assert best_matches("women's 1500 m", candidates) == []


def test_normalisers() -> None:
    assert numbers_in("Men's 4 × 1,500 metres") == ("1500", "4")
    assert words_in("Women's 10m air pistol team") == frozenset({"metre", "air", "pistol", "team"})
