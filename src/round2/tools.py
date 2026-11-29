# Structured tools: installed TigerGraph queries plus deterministic post-processing (filter,
# group, argmax with ties, distinct, absence checks). No model writes these answers; every value
# comes from a graph row, and every citation is the document of a row that survives into the
# answer. A tool that finds the corpus silent says so with not_in_corpus, never a guess.
from __future__ import annotations

import operator
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.round2.matching import best_matches, match_score
from src.round2.plan import Args
from src.round2.schema import UNKNOWN_NUMBER
from src.round2.text import fold
from src.round2.trace import Tracer

ANSWERED = "answered"
PARTIAL = "partial"
NOT_IN_CORPUS = "not_in_corpus"


@dataclass(frozen=True, slots=True)
class Outcome:
    status: str
    answer: Any
    citations: tuple[str, ...]
    explanation: str


def nothing(explanation: str) -> Outcome:
    return Outcome(NOT_IN_CORPUS, None, (), explanation)


def _cite(doc_ids: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(doc_ids)))


@dataclass(frozen=True, slots=True)
class EventRow:
    event_id: str
    name: str
    sport: str
    year: int
    season: str
    gender: str
    series_id: str
    competitors: int
    nations: int
    venue: str
    dates: str
    unawarded: tuple[str, ...]
    synthetic: bool = False

    def number(self, attribute: str) -> int | None:
        value = self.competitors if attribute == "competitors" else self.nations
        return None if value == UNKNOWN_NUMBER else value


@dataclass(frozen=True, slots=True)
class MedalRow:
    event_id: str
    colour: str
    slot: int
    noc: str
    holder: str
    team: bool


def event_rows(printed: Iterable[Mapping[str, Any]]) -> list[EventRow]:
    rows = []
    for vertex in printed:
        attrs = vertex["attributes"]
        rows.append(
            EventRow(
                event_id=str(vertex["v_id"]),
                name=attrs["name"],
                sport=attrs["sport"],
                year=int(attrs["year"]),
                season=attrs["season"],
                gender=attrs["gender"],
                series_id=attrs.get("@series_id", ""),
                competitors=int(attrs["competitors"]),
                nations=int(attrs["nations"]),
                venue=attrs["venue"],
                dates=attrs["dates"],
                unawarded=tuple(attrs.get("unawarded") or ()),
                synthetic=bool(attrs.get("synthetic", False)),
            )
        )
    return sorted(rows, key=lambda row: (row.year, row.name, row.event_id))


def medal_rows(printed: Iterable[Mapping[str, Any]]) -> list[MedalRow]:
    rows = [
        MedalRow(
            str(row["event_id"]),
            str(row["colour"]),
            int(row["slot"]),
            str(row["noc"]),
            str(row["holder"]),
            bool(row["team"]),
        )
        for row in printed
    ]
    return sorted(rows, key=lambda row: (row.event_id, row.colour, row.slot))


def _filters(args: Args, *, year: bool = True) -> dict[str, Any]:
    return {
        "sport": args.sport or "",
        "yr": args.year if year and args.year is not None else -1,
        "season": args.season or "",
        "gender": args.gender or "",
    }


def _medals(
    tracer: Tracer, args: Args, *, year: bool = True
) -> tuple[list[EventRow], list[MedalRow]]:
    printed = tracer.graph("medals", "medals", _filters(args, year=year))
    return event_rows(printed[0]["events"]), medal_rows(printed[1]["medals"])


def _events(tracer: Tracer, args: Args, *, year: bool = True) -> list[EventRow]:
    printed = tracer.graph("events", "events", _filters(args, year=year))
    return event_rows(printed[0]["events"])


def _colour_ok(colour: str, wanted: str) -> bool:
    return wanted == "any" or colour == wanted


def _count_key(colour: str) -> str:
    return "medals" if colour == "any" else f"{colour}s"


def _scope(args: Args) -> str:
    parts = [args.sport or "all sports", str(args.year) if args.year else "", args.season or ""]
    return " ".join(part for part in parts if part)


def _matching_events(events: Sequence[EventRow], args: Args, tracer: Tracer) -> list[EventRow]:
    started = time.perf_counter()
    query = args.event or ""
    if not query:
        # No event named: usable only when the filters already pin down a single event.
        single = events if len({row.name for row in events}) == 1 else []
        names = sorted({row.name for row in single})
        tracer.local("match_event", started, f"no event named -> {names or 'not unique'}")
        return [row for row in single if row.year == max(r.year for r in single)][:1]
    hits = best_matches(
        query, [(row.event_id, row.name) for row in events], args.gender, args.sport
    )
    by_id = {row.event_id: row for row in events}
    # One edition per year: duplicates of a year keep the first document in id order.
    chosen: dict[int, EventRow] = {}
    for event_id, _, _ in hits:
        row = by_id[event_id]
        chosen.setdefault(row.year, row)
    names = sorted({row.name for row in chosen.values()})
    tracer.local("match_event", started, f"{query!r} -> {names or 'no match'}")
    return [chosen[year] for year in sorted(chosen)]


def events_won_by_nation(tracer: Tracer, args: Args) -> Outcome:
    if not args.noc:
        return nothing("No nation was named.")
    events, medals = _medals(tracer, args)
    if not events:
        return nothing(f"The corpus has no {_scope(args)} events.")
    names = {row.event_id: row.name for row in events}
    won = [row for row in medals if row.noc == args.noc and _colour_ok(row.colour, args.colour)]
    key = "medal" if args.colour == "any" else args.colour
    answer = [
        {"event": names[row.event_id], key: row.holder}
        | ({"medal": row.colour} if args.colour == "any" else {})
        for row in sorted(won, key=lambda row: (names[row.event_id], row.colour, row.slot))
    ]
    explanation = (
        f"Scanned the {len(events)} {_scope(args)} event articles in TigerGraph and kept the "
        f"{len(answer)} {args.colour if args.colour != 'any' else ''} medals credited to "
        f"{args.noc}."
    ).replace("  ", " ")
    return Outcome(ANSWERED, answer, _cite(row.event_id for row in won), explanation)


def nation_medal_leader(tracer: Tracer, args: Args) -> Outcome:
    events, medals = _medals(tracer, args)
    counted = [row for row in medals if _colour_ok(row.colour, args.colour)]
    if not counted:
        return nothing(f"The corpus records no {args.colour} medals for {_scope(args)}.")
    tally = Counter(row.noc for row in counted)
    pick = max if args.extreme == "most" else min
    best = pick(tally.values())
    leaders = sorted(noc for noc, count in tally.items() if count == best)
    key = _count_key(args.colour)
    answer: Any = (
        {"noc": leaders[0], key: best}
        if len(leaders) == 1
        else [{"noc": noc, key: best} for noc in leaders]
    )
    table = ", ".join(f"{noc} {count}" for noc, count in tally.most_common(5))
    explanation = (
        f"Counted {len(counted)} {key} across {len(events)} {_scope(args)} event articles by "
        f"nation (top: {table})."
    )
    cited = [row.event_id for row in counted if row.noc in leaders]
    return Outcome(ANSWERED, answer, _cite(cited), explanation)


def distinct_medal_nations(tracer: Tracer, args: Args) -> Outcome:
    events, medals = _medals(tracer, args)
    counted = [row for row in medals if _colour_ok(row.colour, args.colour)]
    if not counted:
        return nothing(f"The corpus records no {args.colour} medals for {_scope(args)}.")
    nations = sorted({row.noc for row in counted})
    explanation = (
        f"Collected the {len(counted)} {_count_key(args.colour)} of the {len(events)} "
        f"{_scope(args)} events and kept each nation once."
    )
    return Outcome(
        ANSWERED,
        {"count": len(nations), "nations": nations},
        _cite(row.event_id for row in counted),
        explanation,
    )


def repeat_winners(tracer: Tracer, args: Args) -> Outcome:
    events, medals = _medals(tracer, args, year=False)
    by_id = {row.event_id: row for row in events}
    groups: dict[tuple[str, str], list[tuple[EventRow, MedalRow]]] = defaultdict(list)
    for medal in medals:
        if not _colour_ok(medal.colour, args.colour) or (args.individual_only and medal.team):
            continue
        event = by_id[medal.event_id]
        groups[(fold(medal.holder), event.series_id)].append((event, medal))
    answer = []
    cited: list[str] = []
    for wins in groups.values():
        years = sorted({event.year for event, _ in wins})
        if len(years) < 2:
            continue
        latest = max(wins, key=lambda pair: pair[0].year)
        answer.append({"athlete": latest[1].holder, "event": latest[0].name, "years": years})
        cited += [event.event_id for event, _ in wins]
    answer.sort(key=lambda row: (row["athlete"], row["event"]))
    explanation = (
        f"Grouped the {_count_key(args.colour)} of {len(events)} {_scope(args)} event "
        f"articles by athlete and event series; kept athletes with wins in more than one "
        f"Games."
    )
    if not answer:
        return Outcome(ANSWERED, [], (), explanation + " None qualified.")
    return Outcome(ANSWERED, answer, _cite(cited), explanation)


def _games_years(tracer: Tracer, season: str | None) -> list[int]:
    printed = tracer.graph("games_list", "games_list", {})
    return sorted(
        int(vertex["attributes"]["year"])
        for vertex in printed[0]["games"]
        if not season or vertex["attributes"]["season"] == season
    )


def _requested_years(tracer: Tracer, args: Args) -> list[int] | None:
    if args.years:
        return sorted(set(args.years))
    if args.year is not None:
        return [args.year]
    if args.games_after is not None or args.games_before is not None:
        years = _games_years(tracer, args.season)
        if args.games_after is not None:
            later = [year for year in years if year > args.games_after]
            return later[:1]
        assert args.games_before is not None
        earlier = [year for year in years if year < args.games_before]
        return earlier[-1:]
    return None


def event_winners(tracer: Tracer, args: Args) -> Outcome:
    wanted = _requested_years(tracer, args)
    events, medals = _medals(tracer, args, year=False)
    editions = {row.year: row for row in _matching_events(events, args, tracer)}
    years = wanted if wanted is not None else sorted(editions)
    if wanted == []:
        return nothing("The corpus has no Games in the requested period.")
    found: list[dict[str, Any]] = []
    missing: list[int] = []
    cited: list[str] = []
    for year in years:
        edition = editions.get(year)
        if edition is None:
            missing.append(year)
            continue
        won = [
            row
            for row in medals
            if row.event_id == edition.event_id and _colour_ok(row.colour, args.colour)
        ]
        if args.colour == "any" and won:
            # Every medallist: one row per medal, in podium order.
            order = {"gold": 0, "silver": 1, "bronze": 2}
            for row in sorted(won, key=lambda row: (order.get(row.colour, 3), row.slot)):
                found.append(
                    {"year": year, "medal": row.colour, "athlete": row.holder, "noc": row.noc}
                )
            cited.append(edition.event_id)
            continue
        holders = [row.holder for row in won]
        if not holders:
            stated = [text for text in edition.unawarded if text.startswith(args.colour)]
            holders = [stated[0].split(": ", 1)[1]] if stated else []
        if not holders:
            missing.append(year)
            continue
        found.append({"year": year, args.colour: holders[0] if len(holders) == 1 else holders})
        cited.append(edition.event_id)
    label = args.event or "the event"
    if not found:
        return nothing(f"No edition of {label} for {years} is in the corpus.")
    explanation = (
        f"Matched {label} across {len(editions)} editions in TigerGraph and read the "
        f"{args.colour} medal for {len(found)} of the {len(years)} requested Games."
    )
    if missing:
        explanation += f" No corpus record for {', '.join(map(str, missing))}."
        return Outcome(
            PARTIAL, {"found": found, "not_in_corpus": missing}, _cite(cited), explanation
        )
    if args.colour == "any" and wanted is not None and len(wanted) == 1:
        rows = [{key: value for key, value in row.items() if key != "year"} for row in found]
        return Outcome(ANSWERED, rows, _cite(cited), explanation)
    if len(found) == 1 and wanted is not None and len(wanted) == 1:
        return Outcome(ANSWERED, found[0][args.colour], _cite(cited), explanation)
    return Outcome(ANSWERED, found, _cite(cited), explanation)


def participation_trend(tracer: Tracer, args: Args) -> Outcome:
    attribute = args.attribute if args.attribute in ("nations", "competitors") else "nations"
    events = _events(tracer, args, year=False)
    editions = _matching_events(events, args, tracer)
    rows = [
        (edition, value) for edition in editions if (value := edition.number(attribute)) is not None
    ]
    if not rows:
        return nothing(f"No edition of {args.event} states its {attribute}.")
    values = [value for _, value in rows]
    high = [edition.year for edition, value in rows if value == max(values)]
    low = [edition.year for edition, value in rows if value == min(values)]
    answer = {
        "rows": [{"year": edition.year, attribute: value} for edition, value in rows],
        "max_year": high[0] if len(high) == 1 else high,
        "min_year": low[0] if len(low) == 1 else low,
    }
    skipped = len(editions) - len(rows)
    explanation = (
        f"Matched {len(editions)} editions of {args.event} in TigerGraph and read the stated "
        f"{attribute} of each" + (f" ({skipped} edition(s) state none)." if skipped else ".")
    )
    return Outcome(ANSWERED, answer, _cite(edition.event_id for edition, _ in rows), explanation)


def extreme_event(tracer: Tracer, args: Args) -> Outcome:
    attribute = args.attribute if args.attribute in ("nations", "competitors") else "nations"
    events = _events(tracer, args)
    known = [(row, value) for row in events if (value := row.number(attribute)) is not None]
    if not known:
        return nothing(f"No {_scope(args)} event states its {attribute}.")
    pick = max if args.extreme == "most" else min
    best = pick(value for _, value in known)
    winners = [row for row, value in known if value == best]
    answer: Any = (
        {"event": winners[0].name, attribute: best}
        if len(winners) == 1
        else [{"event": row.name, attribute: best} for row in winners]
    )
    explanation = (
        f"Compared the stated {attribute} of {len(known)} of the {len(events)} {_scope(args)} "
        f"event articles ({len(events) - len(known)} state none) and took the "
        f"{'largest' if args.extreme == 'most' else 'smallest'}."
    )
    return Outcome(ANSWERED, answer, _cite(row.event_id for row in winners), explanation)


def event_fact(tracer: Tracer, args: Args) -> Outcome:
    attribute = args.attribute or "competitors"
    events = _events(tracer, args)
    editions = _matching_events(events, args, tracer)
    if not editions:
        return nothing(f"The corpus has no {args.event} at {_scope(args)}.")
    edition = editions[-1]
    value: Any
    if attribute in ("nations", "competitors"):
        value = edition.number(attribute)
    else:
        value = getattr(edition, attribute) or None
    if value is None:
        return nothing(f"The {edition.name} article does not state its {attribute}.")
    explanation = f"Read {attribute} from the {edition.year} {edition.name} event record."
    return Outcome(ANSWERED, value, (edition.event_id,), explanation)


def _lookup(tracer: Tracer, needle: str, kind: str) -> list[Mapping[str, Any]]:
    printed = tracer.graph(f"lookup_{kind.lower()}", "lookup", {"needle": fold(needle), "k": 25})
    key = {"Athlete": "athletes", "Person": "people", "Film": "films"}[kind]
    return list(printed[0][key])


def _words_in(words: Sequence[str], name: Sequence[str]) -> bool:
    # Every word of the asked name is a word of the candidate, or the start of one when it is a
    # short form of three letters or more ("Doug Wilder" finds "Douglas Wilder").
    return all(
        any(part == word or (len(word) >= 3 and part.startswith(word)) for part in name)
        for word in words
    )


def _resolve_name(tracer: Tracer, name: str, kind: str) -> list[Mapping[str, Any]]:
    # Exact folded name first; otherwise every word of the name must appear in the candidate
    # ("Gu Xinyi" finds "Xinyi Gu"). A lone surname resolves only when exactly one candidate
    # carries it, so "Tolliver" never picks one of two Tollivers.
    wanted = fold(name)
    candidates = _lookup(tracer, name, kind)
    exact = [row for row in candidates if fold(str(row["name"])) == wanted]
    if exact:
        return exact
    words = wanted.split()
    if not words:
        return []
    longest = max(words, key=len)
    pool = candidates or (_lookup(tracer, longest, kind) if len(words) > 1 else [])
    matches = [row for row in pool if _words_in(words, fold(str(row["name"])).split())]
    if len(words) == 1 and len(matches) != 1:
        return []
    return matches


def athlete_medals(tracer: Tracer, args: Args) -> Outcome:
    if not args.athlete:
        return nothing("No athlete was named.")
    names = [name.strip() for name in args.athlete.split(";") if name.strip()]
    people = [row for name in names for row in _resolve_name(tracer, name, "Athlete")]
    if not people:
        return nothing(f"The corpus records no medal for an athlete named {args.athlete}.")
    printed = tracer.graph(
        "athlete_record", "athlete_record", {"athlete_ids": [str(row["id"]) for row in people]}
    )
    events = {row.event_id: row for row in event_rows(printed[0]["events"])}
    medals = []
    for row in printed[1]["medals"]:
        event = events[str(row["event_id"])]
        if args.year is not None and event.year != args.year:
            continue
        if args.sport and fold(event.sport) != fold(args.sport):
            continue
        if not _colour_ok(str(row["colour"]), args.colour if args.colour else "any"):
            continue
        medals.append((str(row["athlete"]), event, str(row["colour"])))
    medals.sort(key=lambda item: (item[1].year, item[1].name, item[2], item[0]))
    if not medals:
        return nothing(f"No matching medal is recorded for {args.athlete}.")
    several = len({athlete for athlete, _, _ in medals}) > 1
    answer = [
        ({"athlete": athlete} if several else {})
        | {"year": event.year, "event": event.name, "medal": colour}
        for athlete, event, colour in medals
    ]
    who = ", ".join(str(row["name"]) for row in people)
    explanation = (
        f"Followed the individual medal edges of {who} in TigerGraph to {len(medals)} event "
        f"articles."
    )
    return Outcome(ANSWERED, answer, _cite(event.event_id for _, event, _ in medals), explanation)


_COMPARE: Mapping[str, Callable[[float, float], bool]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
}


def _film_value(attrs: Mapping[str, Any], name: str) -> float | None:
    def known(key: str) -> float | None:
        value = float(attrs[key])
        return None if value == UNKNOWN_NUMBER else value

    if name == "year":
        return known("year")
    if name == "budget":
        return known("budget_high")
    if name == "gross":
        return known("gross_low")
    budget, gross = known("budget_high"), known("gross_low")
    if budget is None or gross is None or budget == 0:
        return None
    if attrs["budget_currency"] != attrs["gross_currency"]:
        return None
    return gross / budget


def films_by_director(tracer: Tracer, args: Args) -> Outcome:
    if not args.director:
        return nothing("No director was named.")
    people = _resolve_name(tracer, args.director, "Person")
    if not people:
        return nothing(f"The corpus has no film by a director named {args.director}.")
    printed = tracer.graph(
        "films_of", "films_of", {"person_ids": [str(row["id"]) for row in people]}
    )
    films = sorted(
        (vertex["attributes"] for vertex in printed[0]["films"]),
        key=lambda attrs: (int(attrs["year"]), attrs["title"]),
    )
    if not films:
        return nothing(f"The corpus has no film directed by {args.director}.")
    chosen = films
    cited = [attrs["film_id"] for attrs in films]
    rule = ""
    flt = args.film_filter
    if flt is not None:
        values = [(attrs, _film_value(attrs, flt.field)) for attrs in films]
        comparable = [(attrs, value) for attrs, value in values if value is not None]
        chosen = [attrs for attrs, value in comparable if _COMPARE[flt.op](value, flt.value)]
        # A computed comparison is evidenced by every film it was computed for; a plain
        # attribute filter only by the films that pass it.
        evaluated = comparable if flt.field == "gross_to_budget" else [(a, 0) for a in chosen]
        cited = [attrs["film_id"] for attrs, _ in evaluated]
        rule = f" filtered on {flt.field} {flt.op} {flt.value:g} ({len(comparable)} comparable)"
    if not chosen:
        return Outcome(ANSWERED, [], _cite(cited), f"No {args.director} film passes the filter.")
    if args.answer_shape == "single":
        titles = [attrs["title"] for attrs in chosen]
        answer: Any = titles[0] if len(titles) == 1 else titles
    else:
        answer = [{"film": attrs["title"], "year": int(attrs["year"])} for attrs in chosen]
    explanation = (
        f"Followed DIRECTED edges from {people[0]['name']} to {len(films)} film articles{rule}."
    )
    return Outcome(ANSWERED, answer, _cite(cited), explanation)


def film_facts(tracer: Tracer, args: Args) -> Outcome | None:
    # None when the film has no article of its own: the caller then searches other articles.
    if not args.film:
        return nothing("No film was named.")
    candidates = _lookup(tracer, args.film, "Film")
    wanted = fold(args.film)
    exact = [row for row in candidates if fold(str(row["name"])) == wanted]
    if not exact:
        return None
    film_id = str(exact[0]["id"])
    detail = tracer.graph("film_detail", "film_detail", {"film_ids": [film_id]})
    attrs = detail[0]["films"][0]["attributes"]
    directors = sorted(str(row["director"]) for row in detail[1]["directed"])
    fields = args.fields or ("director",)
    values: dict[str, Any] = {}
    for name in fields:
        if name == "director":
            values[name] = directors[0] if len(directors) == 1 else directors or None
        elif name == "year":
            values[name] = None if int(attrs["year"]) == UNKNOWN_NUMBER else int(attrs["year"])
        elif name == "credits":
            # The infobox credits kept on the Film vertex: who wrote, scored, shot or starred.
            values[name] = attrs.get("credits") or None
        else:
            values[name] = attrs[f"{name}_raw"] or None
    known = {name: value for name, value in values.items() if value is not None}
    explanation = f"Read {', '.join(fields)} from the {attrs['title']} film article."
    if not known:
        return nothing(f"The {attrs['title']} article does not state its {', '.join(fields)}.")
    status = ANSWERED if len(known) == len(values) else PARTIAL
    answer = next(iter(known.values())) if len(fields) == 1 else values
    return Outcome(status, answer, (film_id,), explanation)


def _office_ok(wanted: str | None, office: str) -> bool:
    if not wanted:
        return True
    return match_score(wanted, office) is not None or fold(wanted) in fold(office)


def succession(tracer: Tracer, args: Args) -> Outcome:
    if not args.person:
        return nothing("No officeholder was named.")
    people = _resolve_name(tracer, args.person, "Person")
    if not people:
        return nothing(f"The corpus has no officeholder named {args.person}.")
    paths = args.paths or (("predecessor",), ("successor",))
    hops = max(len(path) for path in paths)
    start = str(people[0]["id"])
    printed = tracer.graph(
        "succession", "succession", {"person": {"id": start, "type": "Person"}, "hops": hops}
    )
    handovers = [
        row for row in printed[0]["handovers"] if _office_ok(args.office, str(row["office"]))
    ]
    names = {str(row["successor_id"]): str(row["successor"]) for row in handovers}
    names |= {str(row["predecessor_id"]): str(row["predecessor"]) for row in handovers}
    own_pages = {str(row["successor_id"]): str(row["successor_doc"]) for row in handovers}
    own_pages |= {str(row["predecessor_id"]): str(row["predecessor_doc"]) for row in handovers}

    def step(person: str, relation: str) -> tuple[str, str] | None:
        # The other side of a handover: prefer an office stated on the term, then the record
        # on the person's own page, then the most often stated.
        side, other = (
            ("successor_id", "predecessor_id")
            if relation == "predecessor"
            else ("predecessor_id", "successor_id")
        )
        options = [row for row in handovers if row[side] == person]
        if not options:
            return None
        votes = Counter(str(row[other]) for row in options)

        def rank(row: Mapping[str, Any]) -> tuple[bool, bool, int, str]:
            page = str(row["term_id"]).split("#")[0]
            return (
                bool(row["office_explicit"]),
                page == own_pages.get(person, ""),
                votes[str(row[other])],
                str(row[other]),
            )

        best = max(options, key=rank)
        return str(best[other]), str(best["term_id"]).split("#")[0]

    answer: list[str | None] = []
    cited: list[str] = []
    for path in paths:
        current: str | None = start
        for relation in path:
            hop = step(current, relation) if current else None
            if hop is None:
                current = None
                break
            current, doc_id = hop
            cited.append(doc_id)
        answer.append(names.get(current, current) if current else None)
    found = [name for name in answer if name]
    office = args.office or "office"
    if not found:
        return nothing(f"The corpus records no {office} handover for {args.person}.")
    status = ANSWERED if len(found) == len(answer) else PARTIAL
    explanation = (
        f"Walked SUCCEEDED edges in TigerGraph from {people[0]['name']} ({office}), "
        f"{len(handovers)} handovers within {hops} hop(s)."
    )
    return Outcome(status, answer if len(answer) > 1 else answer[0], _cite(cited), explanation)


def office_holders(tracer: Tracer, args: Args) -> Outcome:
    # Who held an office in a given year (or every holder when no year is given), read from the
    # term dates on officeholder pages. A term covers a year when it started by then and had not
    # ended before it.
    if not args.office:
        return nothing("No office was named.")
    needle = fold(args.office)
    printed = tracer.graph("office_terms", "office_terms", {"needle": needle, "k": 200})
    terms = [row for row in printed[0]["terms"] if _office_ok(args.office, str(row["office"]))]
    if args.year is not None:
        terms = [
            row
            for row in terms
            if int(row["start_year"]) != UNKNOWN_NUMBER
            and int(row["start_year"]) <= args.year
            and (int(row["end_year"]) == UNKNOWN_NUMBER or int(row["end_year"]) >= args.year)
        ]
    if not terms:
        when = f" in {args.year}" if args.year is not None else ""
        return nothing(f"The corpus records no holder of {args.office}{when}.")
    holders: dict[str, Mapping[str, Any]] = {}
    for row in sorted(terms, key=lambda row: (int(row["start_year"]), str(row["term_id"]))):
        holders.setdefault(str(row["person_id"]), row)
    answer: Any = [
        {
            "person": str(row["person"]),
            "office": str(row["office"]),
            "start": str(row["start_text"]),
            "end": str(row["end_text"]),
        }
        for row in holders.values()
    ]
    if args.answer_shape == "single" and len(answer) == 1:
        answer = answer[0]["person"]
    cited = [str(row["term_id"]).split("#")[0] for row in holders.values()]
    explanation = (
        f"Read {len(terms)} {args.office} term(s) from officeholder pages in TigerGraph"
        + (f" and kept those covering {args.year}." if args.year is not None else ".")
    )
    return Outcome(ANSWERED, answer, _cite(cited), explanation)


STRUCTURED: Mapping[str, Callable[[Tracer, Args], Outcome | None]] = {
    "events_won_by_nation": events_won_by_nation,
    "nation_medal_leader": nation_medal_leader,
    "distinct_medal_nations": distinct_medal_nations,
    "repeat_winners": repeat_winners,
    "event_winners": event_winners,
    "participation_trend": participation_trend,
    "extreme_event": extreme_event,
    "event_fact": event_fact,
    "athlete_medals": athlete_medals,
    "films_by_director": films_by_director,
    "film_facts": film_facts,
    "succession": succession,
    "office_holders": office_holders,
}
