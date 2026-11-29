# The planner's output contract: which tool to run and with which arguments. One flat argument
# set serves every tool, so the JSON schema the model is held to stays small and each tool reads
# only the fields it needs. Values are normalised here, once, before any tool sees them.
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

TOOLS: Mapping[str, str] = {
    "events_won_by_nation": "events in a sport at one Games where a nation won a medal "
    "(sport, year, season, noc, colour, gender?)",
    "nation_medal_leader": "the nation with the most (or fewest) medals of a colour in a sport "
    "at one Games, with the count (sport, year, season, colour, extreme, gender?)",
    "distinct_medal_nations": "how many and which nations won a medal colour in a sport at one "
    "Games (sport, year, season, colour)",
    "repeat_winners": "athletes who won the same event at more than one Games "
    "(sport, season, gender?, colour, individual_only)",
    "event_winners": "who won one event at given Games; years, a single year, or the Games "
    "after/before a year (sport, season, event, gender, years|year|games_after|games_before, "
    "colour)",
    "participation_trend": "a number per edition of one event across Games, with the highest "
    "and lowest (sport, season, event, gender, attribute)",
    "extreme_event": "the event of a sport at one Games with the most or fewest nations or "
    "competitors (sport, year, season, attribute, extreme, gender?)",
    "event_fact": "one stated fact of one event: competitors, nations, venue, dates "
    "(sport, year, season, event, gender, attribute)",
    "athlete_medals": "the medals the corpus records for one athlete "
    "(athlete, year?, colour?, sport?)",
    "films_by_director": "films a director made, optionally filtered by year or by gross versus "
    "budget (director, film_filter?, answer_shape)",
    "film_facts": (
        "director, year, budget, gross or credits (writers, cast, music, cinematography,"
        " editing, producers, studio) of a named film (film, fields)"
    ),
    "succession": "predecessors and successors of an officeholder in an office (person, office, "
    "paths)",
    "office_holders": "who held an office in a given year, or every holder of it (office, year?, "
    "answer_shape)",
    "explain_event": "why or how something happened in an event, from the article text "
    "(sport, year, season, event, gender, focus, mention?)",
    "source_records": "what the LA 2028 source records (scoreboards, decisions, schedules, "
    "news, blogs) say about an event or athlete, which is authoritative and what was true when "
    "(sport, year, season, event, gender, athlete?, as_of?, focus)",
    "search_text": "anything else: find passages that mention a name or term anywhere in the "
    "corpus (mention, focus)",
}

_COLOURS = ("gold", "silver", "bronze", "any")
_ATTRIBUTES = ("nations", "competitors", "venue", "dates")
_FILM_FIELDS = ("director", "year", "budget", "gross", "credits")
_FILTER_FIELDS = ("year", "budget", "gross", "gross_to_budget")
_OPS = ("<", "<=", ">", ">=", "==")


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


def _enum(values: tuple[str, ...]) -> dict[str, Any]:
    return {"type": "string", "enum": list(values)}


ARG_SCHEMA: dict[str, Any] = {
    "sport": _nullable({"type": "string"}),
    "season": _nullable(_enum(("Summer", "Winter"))),
    "year": _nullable({"type": "integer"}),
    "years": _nullable({"type": "array", "items": {"type": "integer"}}),
    "games_after": _nullable({"type": "integer"}),
    "games_before": _nullable({"type": "integer"}),
    "gender": _nullable(_enum(("men", "women", "mixed"))),
    "event": _nullable({"type": "string"}),
    "athlete": _nullable({"type": "string"}),
    "noc": _nullable({"type": "string"}),
    "colour": _nullable(_enum(_COLOURS)),
    "attribute": _nullable(_enum(_ATTRIBUTES)),
    "extreme": _nullable(_enum(("most", "fewest"))),
    "individual_only": _nullable({"type": "boolean"}),
    "director": _nullable({"type": "string"}),
    "film": _nullable({"type": "string"}),
    "fields": _nullable({"type": "array", "items": _enum(_FILM_FIELDS)}),
    "film_filter": _nullable(
        {
            "type": "object",
            "properties": {
                "field": _enum(_FILTER_FIELDS),
                "op": _enum(_OPS),
                "value": {"type": "number"},
            },
            "required": ["field", "op", "value"],
        }
    ),
    "answer_shape": _nullable(_enum(("single", "list"))),
    "person": _nullable({"type": "string"}),
    "office": _nullable({"type": "string"}),
    "paths": _nullable(
        {
            "type": "array",
            "items": {"type": "array", "items": _enum(("predecessor", "successor"))},
        }
    ),
    "focus": _nullable({"type": "string"}),
    "mention": _nullable({"type": "string"}),
    "as_of": _nullable({"type": "string"}),
}

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": _enum(tuple(TOOLS)),
        "args": {"type": "object", "properties": ARG_SCHEMA, "required": list(ARG_SCHEMA)},
    },
    "required": ["tool", "args"],
}


@dataclass(frozen=True, slots=True)
class FilmFilter:
    field: str
    op: str
    value: float


@dataclass(frozen=True, slots=True)
class Args:
    sport: str | None = None
    season: str | None = None
    year: int | None = None
    years: tuple[int, ...] = ()
    games_after: int | None = None
    games_before: int | None = None
    gender: str | None = None
    event: str | None = None
    athlete: str | None = None
    noc: str | None = None
    colour: str = "gold"
    attribute: str | None = None
    extreme: str = "most"
    individual_only: bool = True
    director: str | None = None
    film: str | None = None
    fields: tuple[str, ...] = ()
    film_filter: FilmFilter | None = None
    answer_shape: str = "list"
    person: str | None = None
    office: str | None = None
    paths: tuple[tuple[str, ...], ...] = ()
    focus: str | None = None
    mention: str | None = None
    as_of: str | None = None


@dataclass(frozen=True, slots=True)
class Plan:
    tool: str
    args: Args = field(default_factory=Args)


class PlanError(ValueError):
    pass


def _text(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _choice(value: object, allowed: tuple[str, ...], default: str) -> str:
    text = _text(value)
    return text if text in allowed else default


def parse_plan(raw: Mapping[str, Any]) -> Plan:
    tool = raw.get("tool")
    if tool not in TOOLS:
        raise PlanError(f"unknown tool {tool!r}")
    args = raw.get("args") or {}
    if not isinstance(args, Mapping):
        raise PlanError("args must be an object")
    film_filter = None
    raw_filter = args.get("film_filter")
    if isinstance(raw_filter, Mapping):
        value = raw_filter.get("value")
        if (
            raw_filter.get("field") in _FILTER_FIELDS
            and raw_filter.get("op") in _OPS
            and isinstance(value, int | float)
            and not isinstance(value, bool)
        ):
            film_filter = FilmFilter(str(raw_filter["field"]), str(raw_filter["op"]), float(value))
    noc = _text(args.get("noc"))
    season = _text(args.get("season"))
    paths = tuple(
        tuple(step for step in path if step in ("predecessor", "successor"))
        for path in (args.get("paths") or [])
        if isinstance(path, list)
    )
    return Plan(
        tool=str(tool),
        args=Args(
            sport=_text(args.get("sport")),
            season=season.capitalize() if season else None,
            year=_int(args.get("year")),
            years=tuple(y for y in (_int(v) for v in args.get("years") or []) if y is not None),
            games_after=_int(args.get("games_after")),
            games_before=_int(args.get("games_before")),
            gender=_choice(args.get("gender"), ("men", "women", "mixed"), "") or None,
            event=_text(args.get("event")),
            athlete=_text(args.get("athlete")),
            noc=noc.upper() if noc else None,
            colour=_choice(args.get("colour"), _COLOURS, "gold"),
            attribute=_choice(args.get("attribute"), _ATTRIBUTES, "") or None,
            extreme=_choice(args.get("extreme"), ("most", "fewest"), "most"),
            individual_only=args.get("individual_only") is not False,
            director=_text(args.get("director")),
            film=_text(args.get("film")),
            fields=tuple(f for f in args.get("fields") or [] if f in _FILM_FIELDS),
            film_filter=film_filter,
            answer_shape=_choice(args.get("answer_shape"), ("single", "list"), "list"),
            person=_text(args.get("person")),
            office=_text(args.get("office")),
            paths=tuple(path for path in paths if path),
            focus=_text(args.get("focus")),
            mention=_text(args.get("mention")),
            as_of=_text(args.get("as_of")),
        ),
    )
