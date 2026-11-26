# Planner output contract: schema coverage and normalisation of whatever the model sends.
from __future__ import annotations

import pytest

from src.round2.plan import ARG_SCHEMA, PLAN_SCHEMA, TOOLS, FilmFilter, PlanError, parse_plan


def test_schema_offers_every_tool_and_requires_every_argument() -> None:
    assert PLAN_SCHEMA["properties"]["tool"]["enum"] == list(TOOLS)
    assert PLAN_SCHEMA["properties"]["args"]["required"] == list(ARG_SCHEMA)


def test_values_are_normalised() -> None:
    plan = parse_plan(
        {
            "tool": "nation_medal_leader",
            "args": {
                "sport": " Rowing ",
                "season": "summer",
                "year": 2024.0,
                "noc": "ned",
                "colour": "golden",
                "gender": "female",
                "years": [2020, "x", 2024],
                "individual_only": None,
            },
        }
    )
    args = plan.args
    assert (args.sport, args.season, args.year, args.noc) == ("Rowing", "Summer", 2024, "NED")
    assert (args.colour, args.gender, args.years) == ("gold", None, (2020, 2024))
    assert args.individual_only is True


def test_film_filter_and_paths() -> None:
    plan = parse_plan(
        {
            "tool": "films_by_director",
            "args": {
                "film_filter": {"field": "gross_to_budget", "op": "<", "value": 2},
                "paths": [["predecessor", "sideways"], [], "x"],
            },
        }
    )
    assert plan.args.film_filter == FilmFilter("gross_to_budget", "<", 2.0)
    assert plan.args.paths == (("predecessor",),)
    bad = parse_plan({"tool": "films_by_director", "args": {"film_filter": {"field": "rating"}}})
    assert bad.args.film_filter is None


def test_unknown_tool_or_bad_args_are_rejected() -> None:
    with pytest.raises(PlanError, match="unknown tool"):
        parse_plan({"tool": "answer_directly", "args": {}})
    with pytest.raises(PlanError, match="object"):
        parse_plan({"tool": "succession", "args": ["Matt Blunt"]})
    assert parse_plan({"tool": "succession"}).args.colour == "gold"
