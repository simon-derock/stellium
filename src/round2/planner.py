# The planner: one LLM call that turns a question into a tool and its arguments (plan.py). It
# never answers; it only decides what to look up. The sports it may name come from the graph,
# and its examples use sports, people and films that no public question asks about.
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from src.round2.plan import PLAN_SCHEMA, TOOLS, Plan, PlanError, parse_plan
from src.round2.trace import Tracer


@dataclass(frozen=True, slots=True)
class Catalog:
    sports: tuple[str, ...]
    games: tuple[str, ...]


def load_catalog(tracer: Tracer) -> Catalog:
    printed = tracer.graph("catalog", "catalog", {})
    sports = sorted(str(row["attributes"]["name"]) for row in printed[0]["sports"])
    games = sorted(
        f"{row['attributes']['year']} {row['attributes']['season']}" for row in printed[1]["games"]
    )
    return Catalog(tuple(sports), tuple(games))


_GUIDE = (
    "You plan how to answer a question about an Olympic, film and politics corpus stored in a graph. Pick the one tool that answers it and fill its arguments; never answer yourself. Set every argument the tool does not use to null.\n"
    "Arguments:\n"
    "- sport: exactly one of the sports listed below (Olympic events are filed under these names: a mountain bike race is Cycling, a figure-skating pair event is Figure skating).\n"
    "- season: Summer or Winter. year: a single Games year; years: several Games years asked about. Host cities name Games: Paris 2024, Tokyo 2020, LA 2028 (Summer), Milano Cortina 2026 (Winter).\n"
    "- games_after / games_before: for the Games held immediately after/before a year (or a host city's Games). Never work out that edition's year yourself: the graph knows which Games exist, so set games_after/games_before and leave year and years null.\n"
    "- gender: men, women or mixed, only when the question itself says so (men's, women's, mixed, boys, girls). Never infer it from the sport or the event: the graph knows each event's gender.\n"
    '- event: the event as the question names it, with its gender and every number ("women\'s 10 metre air pistol", "men\'s +100 kg", "men\'s 4 x 400 metres relay"). Keep the question\'s words and add none, except to give a common name its programme name (a marathon swim is the 10 kilometre): the graph\'s event names are matched against it.\n'
    "- noc: three-letter Olympic nation code (Japan JPN, Netherlands NED, Germany GER).\n"
    '- colour: gold, silver, bronze, or any (all medals). "won", "titles", "champions" mean gold.\n'
    "- attribute: nations or competitors (for counts), venue or dates (for event_fact).\n"
    "- extreme: most or fewest. individual_only: true unless team results are asked for.\n"
    '- film_filter: {field: year|budget|gross|gross_to_budget, op, value}; "grossed less than twice its budget" is gross_to_budget < 2. answer_shape: single when one item is asked for.\n'
    '- paths: for succession, one list per person asked for, each step predecessor or successor, walked from the named person ("whom had that predecessor succeeded" is [predecessor, predecessor]).\n'
    "- focus: a few words saying what is asked (cause, venue change, confirmed result).\n"
    "- mention: a name or term to search for in article text (a person, a film).\n"
    '- as_of: YYYY-MM-DD (and HH:MM if given) only when the question asks what was true at or by a point in time ("as of July 2", "at that time"). A date that only identifies a record ("a blog published on July 24", "the July 27 entry") is not as_of: put it in focus. Dates about LA 2028 without a year are in 2028.\n'
    "Tools:\n"
    "{tools}\n"
    'Use athlete_medals for "which events did ATHLETE win" (colour gold, year if given); for several athletes put all names in athlete separated by ";". Use event_winners with colour bronze (or silver) for who took that medal in one event, and also to count the medals of one event ("how many bronzes were awarded"): event_fact never counts medals. For search_text set mention to a literal name or word likely to appear in the text ("newsletter", "operations log"), not a paraphrase. Use source_records for LA 2028 questions about scoreboards, juries, schedules, registrations, bulletins, news posts, blogs or what is confirmed, provisional or claimed. Use explain_event for "why" or "how" questions answered by an event article\'s text, with mention set to a person the question names. Use search_text when the answer must be found in other articles (a film with no article of its own, a fact mentioned only in passing).\n'
    "Sports: {sports}\n"
    "Games in the corpus: {games}"
)

_EXAMPLES: Sequence[tuple[str, str, dict[str, object]]] = (
    (
        "Which nation won the most weightlifting golds at the 2016 Summer Olympics, and how many?",
        "nation_medal_leader",
        {
            "sport": "Weightlifting",
            "year": 2016,
            "season": "Summer",
            "colour": "gold",
            "extreme": "most",
        },
    ),
    (
        "Name every sailing event at Tokyo 2020 that Australia won.",
        "events_won_by_nation",
        {"sport": "Sailing", "year": 2020, "season": "Summer", "noc": "AUS", "colour": "gold"},
    ),
    (
        "How many nations entered the women's marathon at each Summer Games in the corpus, and "
        "which editions had the most and fewest?",
        "participation_trend",
        {
            "sport": "Athletics",
            "season": "Summer",
            "event": "women's marathon",
            "gender": "women",
            "attribute": "nations",
        },
    ),
    (
        "Who won the men's 1500 metres at the 2008 and 2012 Olympics?",
        "event_winners",
        {
            "sport": "Athletics",
            "season": "Summer",
            "event": "men's 1500 metres",
            "gender": "men",
            "years": [2008, 2012],
            "colour": "gold",
        },
    ),
    (
        "Who took gold in the women's 500 metres speed skating at the Winter Games after 2014?",
        "event_winners",
        {
            "sport": "Speed skating",
            "season": "Winter",
            "event": "women's 500 metres",
            "gender": "women",
            "games_after": 2014,
            "colour": "gold",
        },
    ),
    (
        "Which Olympic medals does the corpus list for Michael Phelps?",
        "athlete_medals",
        {"athlete": "Michael Phelps", "colour": "any"},
    ),
    (
        "Which James Cameron films in the corpus earned more than ten times their budget?",
        "films_by_director",
        {
            "director": "James Cameron",
            "film_filter": {"field": "gross_to_budget", "op": ">", "value": 10},
            "answer_shape": "list",
        },
    ),
    (
        "Who was governor of Ohio before John Kasich, and who had come before that person?",
        "succession",
        {
            "person": "John Kasich",
            "office": "Governor of Ohio",
            "paths": [["predecessor"], ["predecessor", "predecessor"]],
        },
    ),
    (
        "Which badminton players won the same Olympic event at more than one Games?",
        "repeat_winners",
        {"sport": "Badminton", "season": "Summer", "colour": "gold", "individual_only": True},
    ),
    (
        "Which diving event at the 2012 Summer Olympics had the fewest competitors?",
        "extreme_event",
        {
            "sport": "Diving",
            "year": 2012,
            "season": "Summer",
            "attribute": "competitors",
            "extreme": "fewest",
        },
    ),
    (
        "Who was the governor of Ohio in 1995?",
        "office_holders",
        {"office": "Governor of Ohio", "year": 1995, "answer_shape": "single"},
    ),
    (
        "Why was the men's marathon swim at LA 2028 started late?",
        "explain_event",
        {
            "sport": "Marathon swimming",
            "year": 2028,
            "season": "Summer",
            "event": "men's 10 kilometre",
            "gender": "men",
            "focus": "late start cause",
        },
    ),
    (
        "Who composed the music for the film Titanic, according to the corpus?",
        "search_text",
        {"mention": "Titanic", "focus": "music composer"},
    ),
    (
        "As of 20 July 2028, which session was the LA 2028 women's 200 metres final scheduled "
        "for, and is that the time it was finally held?",
        "source_records",
        {
            "sport": "Athletics",
            "year": 2028,
            "season": "Summer",
            "event": "women's 200 metres",
            "gender": "women",
            "as_of": "2028-07-20",
            "focus": "scheduled versus actual session",
        },
    ),
)


def system_prompt(catalog: Catalog) -> str:
    tools = "\n".join(f"- {name}: {description}" for name, description in TOOLS.items())
    return (
        _GUIDE.replace("{tools}", tools)
        .replace("{sports}", ", ".join(catalog.sports))
        .replace("{games}", ", ".join(catalog.games))
    )


def example_messages() -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for question, tool, args in _EXAMPLES:
        messages.append({"role": "user", "content": question})
        plan = json.dumps({"tool": tool, "args": args}, separators=(",", ":"))
        messages.append({"role": "assistant", "content": plan})
    return messages


def plan_question(tracer: Tracer, question: str, catalog: Catalog, *, model: str) -> Plan:
    messages = [{"role": "system", "content": system_prompt(catalog)}]
    messages += example_messages()
    messages.append({"role": "user", "content": question})
    result = tracer.llm("plan", messages, model=model, schema=PLAN_SCHEMA, max_tokens=300)
    if not isinstance(result.data, dict):
        raise PlanError("the planner returned no JSON object")
    return parse_plan(result.data)
