# Name folding and flattened team-field detection.
from __future__ import annotations

import pytest

from src.round2.text import fold, index_terms, is_team_field, split_team_names


def test_fold_ignores_accents_case_dashes_and_curly_apostrophes() -> None:
    assert fold("Áron  Szilágyi") == "aron szilagyi"
    assert fold("Women’s 50-metre freestyle") == "women's 50 metre freestyle"
    assert fold("Ondřej Bondarchuk") == fold("ondrej bondarchuk")


@pytest.mark.parametrize(
    ("raw", "names"),
    [
        ("Simone Biles", ["Simone Biles"]),
        ("Romario McKenley", ["Romario McKenley"]),
        ("Simone BilesGabby DouglasAly Raisman", ["Simone Biles", "Gabby Douglas", "Aly Raisman"]),
        ("Kyle McKenleyJohn Smith", ["Kyle McKenley", "John Smith"]),
        ("Ban Hyo-jin", ["Ban Hyo-jin"]),
        ("Martin SinkovićValent Sinković", ["Martin Sinković", "Valent Sinković"]),
    ],
)
def test_split_team_names_keeps_internal_capitals(raw: str, names: list[str]) -> None:
    assert split_team_names(raw) == names
    assert is_team_field(raw) is (len(names) > 1)


@pytest.mark.parametrize(
    "raw",
    [
        "Viktor Ahn Semion Elistratov Vladimir Grigorev Ruslan Zakharov",
        "Philippe Rozier, Kevin Staut, Roger-Yves Bost",
        "Kirsten van der Kolk and Marit van Eupen",
        "CANPatrick Chan, Kaetlyn Osmond",
        "GBREd Clancy",
        "Sui Wenjingand Han Cong",
        "Tatiana Navka / Roman Kostomarov",
    ],
)
def test_team_fields_in_every_flattened_form(raw: str) -> None:
    assert is_team_field(raw)


@pytest.mark.parametrize(
    "raw", ["Kirsten van der Kolk", "Usain Bolt", "Ha Tae-kwon", "Ferdinand Smith"]
)
def test_single_athletes_are_not_teams(raw: str) -> None:
    assert not is_team_field(raw)


def test_index_terms_fold_and_drop_common_words() -> None:
    assert index_terms("The Men's 4 × 400 m relay of Áron Szilágyi") == [
        "men",
        "400",
        "relay",
        "aron",
        "szilagyi",
    ]
