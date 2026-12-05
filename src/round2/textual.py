# Text tools: questions whose answer is in article prose or in the LA 2028 source records. The
# graph gathers the evidence (an event's own sections, sections anywhere that BM25 or the vector
# index finds, the records linked to an event); one LLM call writes the answer from that evidence
# alone, and may first ask once to read the section before or after a passage; a validator then
# keeps only citations that were in the evidence and rejects answers whose numbers appear nowhere
# in it.
from __future__ import annotations

import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from rank_bm25 import BM25Plus

from src.round2.plan import Args
from src.round2.text import NOTICE, fold, index_terms
from src.round2.tools import (
    ANSWERED,
    NOT_IN_CORPUS,
    PARTIAL,
    EventRow,
    Outcome,
    _events,
    _matching_events,
    _resolve_name,
    event_rows,
    medal_rows,
    nothing,
)
from src.round2.trace import Tracer

# About four characters per token; the composer's evidence stays inside this budget.
_EVIDENCE_CHARS = 7_000
_SEMANTIC_K = 8
# Cosine distance (1 - cosine similarity) beyond which a section is not about the question, by
# embedding model. Query-to-section distances from embed-v4.0 sit near 0.55-0.65 for relevant
# and unrelated text alike, so 0.7 only drops clear misses; whether the evidence answers is the
# composer's call. gemini-embedding-2 (1,536-d whole sections, task-prefixed queries) puts the
# eight nearest sections of every public question at 0.13-0.39, so 0.4 likewise drops only clear
# misses.
_MAX_SEMANTIC_DISTANCE = {"embed-v4.0": 0.7, "gemini-embedding-2": 0.4}
_DEFAULT_SEMANTIC_DISTANCE = 0.7
_MAX_PASSAGES = 8
_MAX_CREDITS = 4
_MIN_EXCERPT = 300
# Sections BM25 returns per search, best first.
_BM25_K = 40
# A source record among the best few text hits sends the question to the source weighing.
_RECORD_HITS = 3
# Neighbouring sections the composer may ask to read, and the room each one gets.
_MAX_READS = 2
_READ_CHARS = 1_500
_WORD = re.compile(r"[a-z0-9]+")
_RESULTS_HEADING = "Results table"
_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
_STOP = frozenset(
    "a an the of in on at to for and or was were is are did does do why how what who which "
    "when where with by from that this it its as be been his her their according corpus".split()
)


@dataclass(frozen=True, slots=True)
class Evidence:
    doc_id: str
    label: str
    text: str
    # The document kind (event, film, record, ...) when the evidence came from a text search.
    kind: str = ""
    # The graph section it came from ("doc#s3"); the composer may ask for its neighbours.
    section: str = ""

    def render(self, number: int | None = None) -> str:
        head = f"[{self.doc_id}]" if number is None else f"({number}) [{self.doc_id}]"
        return f"{head} {self.label}\n{self.text}"


def terms_of(*texts: str | None) -> list[str]:
    words: list[str] = []
    for text in texts:
        words += [word for word in _WORD.findall(fold(text or "")) if word not in _STOP]
    return words


def rank(evidence: Sequence[Evidence], terms: Sequence[str], keep: int) -> list[Evidence]:
    # BM25 over the gathered passages only; the corpus-wide narrowing was done by the graph.
    if len(evidence) <= 1 or not terms:
        return list(evidence)[:keep]
    corpus = [_WORD.findall(fold(f"{item.label} {item.text}")) or ["_"] for item in evidence]
    # BM25Plus keeps IDF positive on small sets, where BM25Okapi scores a term found in half
    # the passages as zero.
    scores = BM25Plus(corpus).get_scores(list(terms))
    order = sorted(range(len(evidence)), key=lambda index: (-scores[index], index))
    return [evidence[index] for index in order[:keep]]


def within_budget(evidence: Iterable[Evidence], limit: int = _EVIDENCE_CHARS) -> list[Evidence]:
    kept: list[Evidence] = []
    used = 0
    for item in evidence:
        size = len(item.render())
        if kept and used + size > limit:
            break
        kept.append(item)
        used += size
    return kept


_COMPOSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "asked": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item": {"type": "string"},
                    "established": {"type": "boolean"},
                },
                "required": ["item", "established"],
            },
        },
        "status": {"type": "string", "enum": [ANSWERED, PARTIAL, NOT_IN_CORPUS]},
        "answer": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "citations": {"type": "array", "items": {"type": "string"}},
        "explanation": {"type": "string"},
    },
    "required": ["asked", "status", "answer", "citations", "explanation"],
}
# The same contract with the one-time request to read neighbouring sections, asked for first.
_READ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "read": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "passage": {"type": "integer"},
                    "side": {"type": "string", "enum": ["next", "prev"]},
                },
                "required": ["passage", "side"],
            },
        },
        **_COMPOSE_SCHEMA["properties"],
    },
    "required": ["read", *_COMPOSE_SCHEMA["required"]],
}

_RULES = (
    "Answer the question from the evidence only. Your own knowledge does not count: what the evidence does not state is not known.\n"
    "Return JSON:\n"
    "- asked: each separate thing the question asks for, and whether the evidence settles it. A value (a time, number, name, what happened, what is confirmed) is established only when the evidence states it; unknown, unverified, unrecorded or only claimed is not established. A verdict (yes or no, whether a source is right, whether one record supersedes another, why two sources differ) is established when the evidence lets you decide it, including when the answer is no.\n"
    "- status: answered when the evidence answers everything asked; partial when it answers part and the rest is not established; not_in_corpus when it establishes nothing asked. A specific value asked for (a number, duration, name or time) that the evidence does not establish makes it not_in_corpus even if you can say why it is unknown: give that reason in explanation. A yes/no or why question the evidence lets you reason about is answered.\n"
    "- answer: the facts asked for in at most three sentences, with names, numbers and times exactly as the evidence gives them. For a yes/no or which-source-is-right question: the verdict first, then what the deciding evidence says (which source, what time), then why the others differ. Say what is missing when partial. null when not_in_corpus.\n"
    "- citations: the [ids] of every evidence item the answer relies on or discusses (each record compared or dismissed included), and no others.\n"
    "- explanation: one sentence on which evidence decided it.\n"
)

# Offered when the evidence comes from graph sections: one bounded request, then a final answer.
_READ_RULE = "- read: when a numbered passage stops before what is asked and the section right after (next) or before (prev) it in its article likely holds it, ask for that section as {passage, side}, at most two; otherwise []. The sections asked for are added and you answer again.\n"

_SOURCE_RULES = (
    "The evidence includes LA 2028 source records, each with its issuer, how final it says it is, an authority score, when it was published and, when known, the time its data describes and when a decision took effect (local time and UTC).\n"
    "- Trust the most authoritative record: a signed, certified or binding decision outranks a provisional display, a draft, a projection, an unverified personal account or a copy.\n"
    "- A later publication does not supersede an earlier official decision when it repeats older or provisional data; say what it repeats.\n"
    "- When the question asks what was true at a time, use only what was issued by then.\n"
    "- An unverified claim stays a claim: report it as claimed, by whom, never as fact.\n"
    "- The absence of a record is not evidence that something did not happen.\n"
    "- The event article states the final outcome; records explain how it came about. When the event article and the most authoritative record agree, that is the answer, and a lower-authority record contradicting them is wrong or out of date: say what it misread or repeats.\n"
    "- When the question asks what is confirmed, verified or official and no record confirms it, that part is not established: the status is partial when other parts are answered.\n"
    "- Name each claim or record you weigh and who issued it, and give the figures the authoritative records state alongside the ones asked for (for example nations with competitors).\n"
    "- Give times as the records state them, with their zone, and say which kind of time it is (effective, published, scheduled, as displayed). Compare times in UTC: two records giving the same UTC moment in different zones agree, even when their local dates differ.\n"
)


def status_from_slots(data: Mapping[str, Any]) -> str:
    # Status follows from what is established, not from the label the model chose: every asked
    # item established is answered, some is partial, none is not_in_corpus.
    asked = [
        item for item in data.get("asked") or [] if isinstance(item, Mapping) and item.get("item")
    ]
    if asked:
        established = sum(item.get("established") is True for item in asked)
        if established == len(asked):
            return ANSWERED
        return PARTIAL if established else NOT_IN_CORPUS
    label = data.get("status")
    return str(label) if label in (ANSWERED, PARTIAL, NOT_IN_CORPUS) else NOT_IN_CORPUS


def _numbers(text: str) -> set[str]:
    return {match.replace(",", "") for match in _NUMBER.findall(text)}


def planned_text(args: Args) -> str:
    # What the planner extracted from the question. Code never reads the question itself: the
    # values here rank passages and count as grounded (a year the question asks about).
    parts: list[object] = [
        args.event,
        args.focus,
        args.mention,
        args.athlete,
        args.film,
        args.person,
        args.as_of,
        args.year,
        args.games_after,
        args.games_before,
        *args.years,
    ]
    return " ".join(str(part) for part in parts if part is not None)


def ground(
    answer: str | None, evidence: Sequence[Evidence], planned: str = ""
) -> tuple[bool, list[str]]:
    # (any number grounded or none stated, numbers that appear in neither evidence nor plan)
    if not answer:
        return True, []
    stated = _numbers(answer)
    if not stated:
        return True, []
    haystack = " ".join(item.text + " " + item.label for item in evidence) + " " + planned
    present = _numbers(haystack) | {
        part for number in _numbers(haystack) for part in re.split(r"[.:]", number)
    }
    missing = sorted(number for number in stated if number not in present)
    return len(missing) < len(stated), missing


def _supporting(answer: str, evidence: Sequence[Evidence]) -> list[str]:
    # When the model cites nothing valid, cite the items sharing the answer's names and numbers.
    words = {word for word in _WORD.findall(fold(answer)) if len(word) > 3 and word not in _STOP}
    scored = [(len(words & set(_WORD.findall(fold(item.text)))), item.doc_id) for item in evidence]
    best = max((score for score, _ in scored), default=0)
    return sorted({doc_id for score, doc_id in scored if score == best and best > 0})


def compose(
    tracer: Tracer,
    question: str,
    evidence: Sequence[Evidence],
    *,
    model: str,
    sources: bool,
    gathered: str,
    notes: str = "",
    planned: str = "",
    reads: bool = True,
) -> Outcome:
    if not evidence:
        return nothing(f"{gathered} The graph returned no evidence for this question.")
    readable = reads and any(item.section for item in evidence)
    data = _ask(tracer, question, evidence, model, sources, notes, readable)
    if readable:
        widened = _read_neighbours(tracer, data, evidence, planned)
        if widened:
            evidence = widened
            data = _ask(tracer, question, evidence, model, sources, notes, False)
    started = time.perf_counter()
    status = status_from_slots(data)
    answer = data.get("answer") if isinstance(data.get("answer"), str) else None
    known = {item.doc_id for item in evidence}
    cited = [doc for doc in data.get("citations") or [] if isinstance(doc, str) and doc in known]
    note = str(data.get("explanation") or "").strip()
    grounded, missing = ground(answer, evidence, planned)
    checks = "validated"
    if status != NOT_IN_CORPUS and (answer is None or not grounded):
        # A value the evidence never states is treated as invented, whatever the model says.
        checks = f"rejected: {', '.join(missing) or 'empty answer'} not in evidence"
        status, answer = NOT_IN_CORPUS, None
    if status == NOT_IN_CORPUS:
        answer = None
    elif not cited and answer:
        cited = _supporting(answer, evidence)
    asked = "; ".join(
        f"{item.get('item')}: {'established' if item.get('established') else 'not established'}"
        for item in data.get("asked") or []
        if isinstance(item, Mapping)
    )
    tracer.local("validate", started, f"{checks}; asked: {asked or 'none listed'}")
    explanation = f"{gathered} {note}".strip()
    if checks != "validated":
        explanation += f" The draft answer was {checks}."
    # A not_in_corpus answer keeps the documents that show the gap (they are its evidence).
    return Outcome(str(status), answer, tuple(sorted(set(cited))), explanation)


def _ask(
    tracer: Tracer,
    question: str,
    evidence: Sequence[Evidence],
    model: str,
    sources: bool,
    notes: str,
    readable: bool,
) -> Mapping[str, Any]:
    rules = _RULES + (_READ_RULE if readable else "") + (_SOURCE_RULES if sources else "")
    body = "\n\n".join(item.render(number) for number, item in enumerate(evidence, 1))
    if notes:
        body = f"Court notes (computed in code from the records):\n{notes}\n\n{body}"
    result = tracer.llm(
        "llm_answer",
        [
            {"role": "system", "content": rules},
            {"role": "user", "content": f"Evidence:\n{body}\n\nQuestion: {question}"},
        ],
        model=model,
        schema=_READ_SCHEMA if readable else _COMPOSE_SCHEMA,
        max_tokens=400,
    )
    return result.data if isinstance(result.data, Mapping) else {}


def _read_requests(data: Mapping[str, Any], evidence: Sequence[Evidence]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for request in data.get("read") or []:
        if not isinstance(request, Mapping):
            continue
        number, side = request.get("passage"), request.get("side")
        if not isinstance(number, int) or not 1 <= number <= len(evidence):
            continue
        if side in ("next", "prev") and evidence[number - 1].section:
            out.append((number - 1, str(side)))
    return list(dict.fromkeys(out))[:_MAX_READS]


def _read_neighbours(
    tracer: Tracer, data: Mapping[str, Any], evidence: Sequence[Evidence], planned: str
) -> list[Evidence]:
    # The composer's one tool call: the section after or before a passage in its article, one
    # NEXT_SECTION hop in the graph, placed beside that passage. Empty when nothing new is read.
    requests = _read_requests(data, evidence)
    seen = {item.section for item in evidence if item.section}
    terms = terms_of(planned)
    before: dict[int, list[Evidence]] = {}
    after: dict[int, list[Evidence]] = {}
    for side in ("prev", "next"):
        wanted = [index for index, asked in requests if asked == side]
        if not wanted:
            continue
        sections = sorted({evidence[index].section for index in wanted})
        printed = tracer.graph(
            f"read_{side}", "neighbor_sections", {"section_ids": sections, "side": side}
        )
        found = {str(row["from_id"]): row for row in printed[0]["neighbors"]}
        for index in wanted:
            row = found.get(evidence[index].section)
            if row is None:
                continue
            item = _row_evidence(row)
            if item.section in seen or not item.text:
                continue
            seen.add(item.section)
            text = excerpt(item.text, terms, _READ_CHARS)
            target = before if side == "prev" else after
            target.setdefault(index, []).append(
                Evidence(item.doc_id, item.label, text, item.kind, item.section)
            )
    if not before and not after:
        return []
    out: list[Evidence] = []
    for index, item in enumerate(evidence):
        out += before.get(index, []) + [item] + after.get(index, [])
    return out


def _section_evidence(
    events: Mapping[str, EventRow], sections: Iterable[Mapping[str, Any]]
) -> list[Evidence]:
    out = []
    for row in sorted(sections, key=lambda row: (str(row["doc_id"]), int(row["position"]))):
        event = events.get(str(row["doc_id"]))
        doc_id = str(row["doc_id"])
        title = f"{event.sport} {event.year} {event.season} - {event.name}" if event else doc_id
        heading = str(row["heading"]) or "Introduction"
        # The results table is already given row by row in the event's facts.
        if heading == _RESULTS_HEADING:
            continue
        text = NOTICE.sub("", str(row["body"])).strip()
        if text:
            section = f"{doc_id}#s{int(row['position'])}"
            out.append(Evidence(doc_id, f"{title} | {heading}", text, section=section))
    return out


def _facts_evidence(
    events: Mapping[str, EventRow],
    medals: Iterable[Mapping[str, Any]],
    results: Iterable[Mapping[str, Any]],
) -> list[Evidence]:
    rows = medal_rows(medals)
    out = []
    for event_id, event in sorted(events.items()):
        podium = "; ".join(
            f"{row.colour} {row.holder} ({row.noc})" for row in rows if row.event_id == event_id
        )
        table = "; ".join(
            f"{row['place'] if int(row['place']) > 0 else row['status']} {row['athlete']} "
            f"({row['noc']}) {row['mark']}".strip()
            for row in sorted(results, key=lambda row: (int(row["place"]) < 0, int(row["place"])))
            if str(row["event_id"]) == event_id
        )
        facts = [
            f"medals: {podium}" if podium else "",
            f"competitors {event.competitors}" if event.competitors >= 0 else "",
            f"nations {event.nations}" if event.nations >= 0 else "",
            f"venue {event.venue}" if event.venue else "",
            f"dates {event.dates}" if event.dates else "",
            "; ".join(event.unawarded),
            f"results: {table}" if table else "",
        ]
        text = ". ".join(fact for fact in facts if fact)
        if text:
            label = f"{event.sport} {event.year} {event.season} - {event.name} | infobox"
            out.append(Evidence(event_id, label, text))
    return out


def _row_evidence(row: Mapping[str, Any]) -> Evidence:
    # A section row of bm25_sections, similar_sections or neighbor_sections.
    doc_id = str(row["doc_id"])
    label = f"{row['title']} | {row['heading'] or 'Introduction'}"
    section = f"{doc_id}#s{int(row['position'])}"
    return Evidence(doc_id, label, str(row["body"]).strip(), str(row["kind"]), section)


def _bm25(tracer: Tracer, *texts: str | None) -> list[Evidence]:
    # Corpus-wide BM25 through the graph's word index, best first. The words are indexed the
    # way the sections were (folded, common words left out), so accents and dashes never block
    # a match, and a rare name outweighs a common word.
    words = sorted(set(index_terms(" ".join(text for text in texts if text))))
    if not words:
        return []
    printed = tracer.graph("bm25_sections", "bm25_sections", {"words": words, "k": _BM25_K})
    return [_row_evidence(row) for row in printed[1]["passages"] if str(row["body"]).strip()]


def distinct(evidence: Iterable[Evidence]) -> list[Evidence]:
    # One copy of each section and of each text: many event articles repeat a paragraph word
    # for word, and the same section can arrive by BM25, by vector and from its article.
    seen: set[str] = set()
    out: list[Evidence] = []
    for item in evidence:
        keys = {item.text, item.section} - {""}
        if keys & seen:
            continue
        seen |= keys
        out.append(item)
    return out


def _similar(tracer: Tracer, text: str) -> list[Evidence]:
    # The semantic side of text search: the sections nearest the question by embedding, from
    # TigerGraph's HNSW index. Far matches are dropped, so an unrelated question finds nothing.
    vector = tracer.embed("embed_query", text)
    limit = _MAX_SEMANTIC_DISTANCE.get(tracer.embed_model, _DEFAULT_SEMANTIC_DISTANCE)
    printed = tracer.graph(
        "similar_sections", "similar_sections", {"query_vector": vector, "k": _SEMANTIC_K}
    )
    return [
        _row_evidence(row)
        for row in printed[0]["passages"]
        if float(row["distance"]) <= limit and str(row["body"]).strip()
    ]


def explain_event(tracer: Tracer, args: Args, question: str, model: str) -> Outcome:
    evidence: list[Evidence] = []
    gathered = []
    pinned = args.event or (args.sport and args.year is not None)
    editions = _matching_events(_events(tracer, args), args, tracer) if pinned else []
    if args.year is not None:
        editions = [row for row in editions if row.year == args.year]
    if editions and all(row.synthetic for row in editions):
        # LA 2028 events also have source records, which often hold the reason (a jury notice,
        # a bulletin): answer from the whole evidence pack.
        params = {
            "event_ids": [row.event_id for row in editions],
            "athlete_ids": [],
            "record_ids": [],
        }
        subject = f"{editions[0].sport} {editions[0].name}"
        return _weigh_sources(tracer, question, model, params, subject=subject, args=args)
    if editions:
        printed = tracer.graph(
            "event_detail", "event_detail", {"event_ids": [row.event_id for row in editions]}
        )
        events = {row.event_id: row for row in event_rows(printed[0]["events"])}
        evidence += _facts_evidence(events, printed[1]["medals"], printed[2]["results"])
        evidence += _section_evidence(events, printed[3]["sections"])
        gathered.append(f"read the {editions[0].name} article from TigerGraph")
    if args.mention:
        found = _bm25(tracer, args.mention)
        evidence += found
        gathered.append(f"BM25 ranked {len(found)} sections for {args.mention}")
    terms = terms_of(args.focus, args.mention, args.event)
    chosen = within_budget(rank(distinct(evidence), terms, _MAX_PASSAGES))
    summary = ("Graph search: " + "; ".join(gathered) + ".") if gathered else ""
    return compose(
        tracer,
        question,
        chosen,
        model=model,
        sources=False,
        gathered=summary,
        planned=planned_text(args),
    )


def search_text(tracer: Tracer, args: Args, question: str, model: str) -> Outcome:
    # Hybrid retrieval: corpus-wide BM25 over the graph's word index for what the planner named,
    # and the sections nearest the question by embedding (TigerGraph HNSW), fused with
    # reciprocal rank fusion. Words find names; vectors find paraphrases.
    mention = args.mention or args.film or args.athlete or args.person or args.event
    found = _bm25(tracer, mention, args.focus)
    mention = mention or args.focus or "the question"
    records = sorted({item.doc_id for item in found[:_RECORD_HITS] if item.kind == "record"})
    if records:
        # Text hits on LA 2028 source records: follow their ABOUT edges to the whole evidence
        # pack of the events they concern, so the answer can weigh every source.
        return _weigh_sources(
            tracer,
            question,
            model,
            {"event_ids": [], "athlete_ids": [], "record_ids": records},
            subject=f"{len(records)} records mentioning {mention}",
            args=args,
        )
    literal = found[:_MAX_PASSAGES]
    similar = [item for item in _similar(tracer, question) if item.kind != "record"]
    fused = distinct(fuse(literal, similar))[:_MAX_PASSAGES]
    if not fused:
        return nothing(f"No passage in the corpus mentions {mention} or is close to the question.")
    credits = _film_credits(tracer, fused)
    summary = (
        f"Graph search: BM25 over the word index ranked {len(found)} sections for {mention}; "
        f"{len(similar)} sections are nearest the question by embedding (TigerGraph HNSW); "
        "fused by reciprocal rank"
        + (f"; credits of {len(credits)} films read from their Film vertices." if credits else ".")
    )
    terms = terms_of(args.focus, mention)
    return compose(
        tracer,
        question,
        credits
        + share_budget(fused, terms, _EVIDENCE_CHARS - sum(len(c.render()) for c in credits)),
        model=model,
        sources=False,
        gathered=summary,
        planned=planned_text(args),
    )


def _film_credits(tracer: Tracer, evidence: Sequence[Evidence]) -> list[Evidence]:
    # Section text has no infobox, so who directed, wrote, scored or starred in a film is read
    # from its Film vertex: one hop from the sections found to the films they belong to.
    film_ids = list(dict.fromkeys(item.doc_id for item in evidence if item.kind == "film"))
    if not film_ids:
        return []
    detail = tracer.graph("film_detail", "film_detail", {"film_ids": film_ids[:_MAX_CREDITS]})
    found = {str(row["v_id"]): row["attributes"] for row in detail[0]["films"]}
    return [
        Evidence(film_id, f"{found[film_id]['title']} | infobox credits", found[film_id]["credits"])
        for film_id in film_ids
        if film_id in found and found[film_id].get("credits")
    ]


def excerpt(text: str, terms: Sequence[str], limit: int) -> str:
    # The part of a long passage around the first question term it contains, else its start.
    if len(text) <= limit:
        return text
    lowered = text.casefold()
    hits = [lowered.find(term) for term in terms if len(term) > 3]
    first = min((hit for hit in hits if hit >= 0), default=0)
    start = max(0, min(first - limit // 4, len(text) - limit))
    return ("..." if start else "") + text[start : start + limit].strip() + "..."


def share_budget(evidence: Sequence[Evidence], terms: Sequence[str], limit: int) -> list[Evidence]:
    # Every passage gets an equal share of the budget, so one long passage cannot push the
    # others out; short passages hand their unused share to the rest.
    kept = list(evidence)
    remaining = max(limit, 0)
    shared: list[Evidence] = []
    for index, item in enumerate(sorted(kept, key=lambda e: len(e.text))):
        share = remaining // (len(kept) - index)
        overhead = len(item.render()) - len(item.text)
        text = excerpt(item.text, terms, max(share - overhead, _MIN_EXCERPT))
        shared.append(Evidence(item.doc_id, item.label, text, item.kind, item.section))
        remaining -= len(text) + overhead
    order = {(item.doc_id, item.label): index for index, item in enumerate(kept)}
    return sorted(shared, key=lambda item: order[(item.doc_id, item.label)])


def fuse(*rankings: Sequence[Evidence], k: int = 60) -> list[Evidence]:
    # Reciprocal rank fusion: an item scores 1 / (k + rank) in every ranking it appears in.
    scores: dict[Evidence, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position + 1)
    first = {item: index for index, item in enumerate(i for r in rankings for i in r)}
    return sorted(scores, key=lambda item: (-scores[item], first[item]))


def as_of_limit(as_of: str | None) -> str | None:
    # A cut-off in the records' own local time: "2028-07-02" means the end of that day.
    if not as_of:
        return None
    text = as_of.strip().replace("T", " ")
    try:
        return datetime.strptime(text[:16], "%Y-%m-%d %H:%M").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        pass
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d").strftime("%Y-%m-%d") + " 23:59"
    except ValueError:
        return None


_AUTHORITY = re.compile(r"authority (-?\d+)")


def _authority(item: Evidence) -> int:
    found = _AUTHORITY.search(item.label)
    return int(found.group(1)) if found else -1


_STATED_UTC = re.compile(r"= (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) UTC$")


def court_notes(records: Sequence[Mapping[str, Any]]) -> str:
    # Deterministic reasoning aids the composer would otherwise do in its head: the authority
    # order, records that state one moment in different zones, and records whose data is a
    # copy of another record's data (a republication, whatever its own publication date).
    rows = [(str(vertex["v_id"]), vertex["attributes"]) for vertex in records]
    if not rows:
        return ""
    ranked = sorted(rows, key=lambda row: (-int(row[1]["authority"]), row[0]))
    lines = [
        "Authority order: "
        + " > ".join(f"{doc} ({attrs['finality']}, {attrs['authority']})" for doc, attrs in ranked)
    ]
    moments: dict[str, set[str]] = {}
    for doc, attrs in rows:
        for stated in attrs.get("times") or []:
            found = _STATED_UTC.search(str(stated))
            if found and not found.group(1).endswith("00:00"):
                moments.setdefault(found.group(1), set()).add(doc)
    for moment, docs in sorted(moments.items()):
        if len(docs) > 1:
            lines.append(f"Same moment {moment} UTC is stated by {', '.join(sorted(docs))}.")
    for doc, attrs in rows:
        as_of = str(attrs.get("data_as_of_utc") or "")
        if not as_of:
            continue
        for other, theirs in rows:
            same = as_of in (
                str(theirs.get("data_as_of_utc") or ""),
                str(theirs["published_utc"])[:16],
            )
            if other != doc and same and str(attrs["published_utc"]) > str(theirs["published_utc"]):
                lines.append(
                    f"{doc} carries data as of {as_of} UTC, the data {other} published first."
                )
    return "\n".join(lines)


def _record_evidence(records: Iterable[Mapping[str, Any]]) -> list[tuple[str, Evidence]]:
    out = []
    for vertex in records:
        attrs = vertex["attributes"]
        published_utc = str(attrs["published_utc"])[:16]
        reading = (
            f"issuer {attrs['issuer_kind']}, {attrs['finality']}, authority {attrs['authority']}"
        )
        times = [f"published {attrs['published_local']} {attrs['zone']} = {published_utc} UTC"]
        if attrs["data_as_of_utc"]:
            times.append(f"data as of {attrs['data_as_of_utc']} UTC")
        if attrs["effective_utc"]:
            times.append(f"effective {attrs['effective_utc']} UTC")
        stated = [str(time) for time in attrs.get("times") or []]
        if stated:
            times.append("times stated: " + "; ".join(stated))
        via = sorted(attrs.get("@via") or [])
        linked = f"linked via {', '.join(via)}" if via else ""
        label = " | ".join(
            part
            for part in (
                f"SOURCE RECORD: {attrs['title']}",
                f"source: {attrs.get('@source', '')}",
                reading,
                "; ".join(times),
                linked,
            )
            if part
        )
        local = str(attrs["published_local"])
        out.append((local, Evidence(str(vertex["v_id"]), label, str(attrs["body"]))))
    return out


def source_records(tracer: Tracer, args: Args, question: str, model: str) -> Outcome:
    pinned = args.event or (args.sport and args.year is not None)
    editions = _matching_events(_events(tracer, args), args, tracer) if pinned else []
    if args.year is None:
        # Source records exist for the synthetic (LA 2028) editions; prefer those.
        editions = [row for row in editions if row.synthetic] or editions[-1:]
    athletes = _resolve_name(tracer, args.athlete, "Athlete") if args.athlete else []
    if not editions and not athletes:
        return search_text(tracer, args, question, model)
    subject = f"{editions[0].sport} {editions[0].name}" if editions else str(athletes[0]["name"])
    params = {
        "event_ids": [row.event_id for row in editions],
        "athlete_ids": [str(row["id"]) for row in athletes],
        "record_ids": [],
    }
    return _weigh_sources(tracer, question, model, params, subject=subject, args=args)


def _weigh_sources(
    tracer: Tracer,
    question: str,
    model: str,
    params: Mapping[str, Any],
    *,
    subject: str,
    args: Args,
) -> Outcome:
    as_of = args.as_of
    printed = tracer.graph("evidence_pack", "evidence_pack", params)
    events = {row.event_id: row for row in event_rows(printed[0]["events"])}
    primary = set(params.get("event_ids") or []) or set(events)
    main = {key: row for key, row in events.items() if key in primary}
    other = {key: row for key, row in events.items() if key not in primary}
    medals, results, sections = printed[1]["medals"], printed[2]["results"], printed[3]["sections"]
    evidence = _facts_evidence(main, medals, results) + _section_evidence(main, sections)
    records = _record_evidence(printed[4]["records"])
    limit = as_of_limit(as_of)
    dropped = 0
    ignored = ""
    if limit:
        kept = [(published, item) for published, item in records if published <= limit]
        if kept or not records:
            dropped = len(records) - len(kept)
            records = kept
        else:
            # A cut-off before every record is a misread date, not a question about the past.
            ignored = f" (cut-off {as_of} precedes every record, so it was not applied)"
    # Most authoritative first, then in publication order; other events' articles come last.
    records.sort(key=lambda pair: (-_authority(pair[1]), pair[0]))
    evidence += [item for _, item in records]
    evidence += _facts_evidence(other, medals, results) + _section_evidence(other, sections)
    summary = (
        f"Graph evidence pack for {subject}: {len(events)} event article(s) and {len(records)} "
        f"linked source records"
        + (f" ({dropped} published after {as_of} left out)" if dropped else "")
        + ignored
        + "."
    )
    chosen = within_budget(evidence, _EVIDENCE_CHARS + 3_000)
    chosen_ids = {item.doc_id for item in chosen}
    notes = court_notes(
        [vertex for vertex in printed[4]["records"] if str(vertex["v_id"]) in chosen_ids]
    )
    return compose(
        tracer,
        question,
        chosen,
        model=model,
        sources=True,
        gathered=summary,
        notes=notes,
        planned=planned_text(args),
    )
