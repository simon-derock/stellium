# A fresh evaluation set: the published question styles pointed at events no public or dev
# question touches, with every gold answer computed in code from the parsed corpus (never from
# the graph, the planner or the composer). Deterministic for a seed. Never read by the agent.
#   python -m scripts.build_fresh_set CORPUS.jsonl OUT.jsonl EXCLUDE.jsonl... [--per 30]
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from src.round2.corpus import iter_corpus
from src.round2.events import EventDoc, parse_event
from src.round2.matching import match_score

Row = dict[str, Any]


def _games(event: EventDoc) -> str:
    return f"{event.year} {event.season} Olympics"


def _golds(event: EventDoc) -> list[str]:
    return [m.noc for m in event.medals if m.colour == "gold" and m.noc]


def winner(events: Sequence[EventDoc], rng: random.Random) -> Iterator[Row]:
    for e in rng.sample(list(events), len(events)):
        golds = [m for m in e.medals if m.colour == "gold"]
        if len(golds) == 1 and not e.unawarded and not e.is_team:
            yield {
                "question": f"Who won the {e.sport.lower()} {e.name[0].lower() + e.name[1:]} at "
                f"the {_games(e)}?",
                "answer": golds[0].athlete,
                "gold_doc_ids": [e.doc_id],
                "note": "winner",
            }


def _by_games(events: Sequence[EventDoc]) -> dict[tuple[str, int, str], list[EventDoc]]:
    games: dict[tuple[str, int, str], list[EventDoc]] = defaultdict(list)
    for e in events:
        games[(e.sport, e.year, e.season)].append(e)
    return games


def leader(
    events: Sequence[EventDoc], rng: random.Random, all_events: Sequence[EventDoc]
) -> Iterator[Row]:
    games = _by_games(all_events)
    keys = sorted({(e.sport, e.year, e.season) for e in events})
    for key in rng.sample(keys, len(keys)):
        tally = Counter(noc for e in games[key] for noc in _golds(e))
        if sum(tally.values()) < 4:
            continue
        best = max(tally.values())
        top = [noc for noc, n in tally.items() if n == best]
        if len(top) == 1 and best >= 2:
            sport, year, season = key
            yield {
                "question": f"Which nation won the most {sport.lower()} gold medals at the {year} "
                f"{season} Olympics according to the corpus, and how many?",
                "answer": {"noc": top[0], "golds": best},
                "gold_doc_ids": sorted(e.doc_id for e in games[key] if top[0] in _golds(e)),
                "note": "argmax by nation",
            }


def distinct(
    events: Sequence[EventDoc], rng: random.Random, all_events: Sequence[EventDoc]
) -> Iterator[Row]:
    games = _by_games(all_events)
    keys = sorted({(e.sport, e.year, e.season) for e in events})
    for key in rng.sample(keys, len(keys)):
        nocs = sorted({noc for e in games[key] for noc in _golds(e)})
        if 3 <= len(nocs) <= 15:
            sport, year, season = key
            yield {
                "question": f"How many different nations won {sport.lower()} gold at the {year} "
                f"{season} Olympics according to the corpus? Name them.",
                "answer": {"count": len(nocs), "nations": nocs},
                "gold_doc_ids": sorted(e.doc_id for e in games[key] if _golds(e)),
                "note": "distinct nations",
            }


def extreme(
    events: Sequence[EventDoc], rng: random.Random, all_events: Sequence[EventDoc]
) -> Iterator[Row]:
    games = _by_games(all_events)
    keys = sorted({(e.sport, e.year, e.season) for e in events})
    for key in rng.sample(keys, len(keys)):
        rows = [e for e in games[key] if e.nations]
        if len(rows) < 3:
            continue
        pick = rng.choice(("most", "fewest"))
        fn = max if pick == "most" else min
        best = fn(e.nations or 0 for e in rows)
        top = [e for e in rows if e.nations == best]
        if len(top) == 1:
            sport, year, season = key
            yield {
                "question": f"Which {sport.lower()} event at the {year} {season} Olympics had the "
                f"{pick} participating nations, and how many?",
                "answer": {"event": top[0].name, "nations": best},
                "gold_doc_ids": [top[0].doc_id],
                "note": f"{pick} nations",
            }


def competitors(events: Sequence[EventDoc], rng: random.Random) -> Iterator[Row]:
    for e in rng.sample(list(events), len(events)):
        if e.competitors and e.competitors > 1:
            yield {
                "question": f"How many athletes competed in the {e.sport.lower()} "
                f"{e.name[0].lower() + e.name[1:]} at the {_games(e)}?",
                "answer": e.competitors,
                "gold_doc_ids": [e.doc_id],
                "note": "competitors",
            }


def missing(
    events: Sequence[EventDoc], rng: random.Random, all_events: Sequence[EventDoc]
) -> Iterator[Row]:
    # A real event series asked about at Games the corpus holds, in a year it holds no edition of
    # that event: the right reply is not_in_corpus.
    years = defaultdict(set)
    for e in all_events:
        years[(e.sport, e.season)].add(e.year)
    held = defaultdict(set)
    names = defaultdict(list)
    for e in all_events:
        held[(e.sport, e.season, e.name)].add(e.year)
        names[(e.sport, e.season, e.year)].append(e.name)
    for e in rng.sample(list(events), len(events)):
        absent = sorted(years[(e.sport, e.season)] - held[(e.sport, e.season, e.name)])
        if absent:
            year = rng.choice(absent)
            # Skip a year holding any event the name could loosely match ("200 metre butterfly"
            # is "200-metre butterfly"): the gold must be unarguably not_in_corpus.
            if any(
                match_score(e.name, other, None, e.sport) is not None
                for other in names[(e.sport, e.season, year)]
            ):
                continue
            yield {
                "question": f"Who won the {e.sport.lower()} {e.name[0].lower() + e.name[1:]} at "
                f"the {year} {e.season} Olympics?",
                "status": "not_in_corpus",
                "answer": None,
                "gold_doc_ids": [],
                "note": "edition not in corpus",
            }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("exclude", type=Path, nargs="+")
    parser.add_argument("--per", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args(argv)
    used = {
        doc
        for path in args.exclude
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
        for doc in json.loads(line).get("gold_doc_ids") or []
    }
    all_events = [e for doc in iter_corpus(args.corpus) if (e := parse_event(doc))]
    fresh = [e for e in all_events if e.doc_id not in used]
    fresh_games = {(e.sport, e.year, e.season) for e in fresh}
    used_games = {(e.sport, e.year, e.season) for e in all_events if e.doc_id in used}
    # Sport-level questions only for Games no public or dev question already covers.
    game_pool = [e for e in fresh if (e.sport, e.year, e.season) in fresh_games - used_games]
    rng = random.Random(args.seed)
    templates: list[tuple[str, Callable[[], Iterator[Row]]]] = [
        ("winner", lambda: winner(fresh, rng)),
        ("leader", lambda: leader(game_pool, rng, all_events)),
        ("distinct", lambda: distinct(game_pool, rng, all_events)),
        ("extreme", lambda: extreme(game_pool, rng, all_events)),
        ("competitors", lambda: competitors(fresh, rng)),
        ("missing", lambda: missing(fresh, rng, all_events)),
    ]
    rows: list[Row] = []
    seen: set[str] = set()
    for name, make in templates:
        count = 0
        for row in make():
            if row["question"] in seen:
                continue
            seen.add(row["question"])
            count += 1
            rows.append({"qid": f"fresh-{name}-{count:02d}", "status": "answered", **row})
            if count == args.per:
                break
        print(f"{name}: {count}")
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    print(f"{len(rows)} questions from {len(fresh)} unused event articles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
