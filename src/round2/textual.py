# Text tools: questions whose answer is in article prose or in the LA 2028 source records. The
# graph gathers the evidence (an event's own sections, passages elsewhere that mention a name,
# the records linked to an event); one LLM call writes the answer from that evidence alone; a
# validator then keeps only citations that were in the evidence and rejects answers whose
# numbers appear nowhere in it.
from __future__ import annotations

import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from rank_bm25 import BM25Plus

from src.round2.plan import Args
from src.round2.text import fold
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
# Cosine distance (1 - cosine similarity) beyond which a section is not about the question.
# Query-to-section distances from embed-v4.0 sit near 0.55-0.65 for relevant and unrelated text
# alike, so this only drops clear misses; whether the evidence answers is the composer's call.
_MAX_SEMANTIC_DISTANCE = 0.7
_MAX_PASSAGES = 8
_MAX_CREDITS = 4
_MIN_EXCERPT = 300
_WORD = re.compile(r"[a-z0-9]+")
# Every LA 2028 article opens with the same synthetic-document notice; it carries no facts.
_NOTICE = re.compile(r"\[Synthetic document:[^\]]*\]\s*")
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

    def render(self) -> str:
        return f"[{self.doc_id}] {self.label}\n{self.text}"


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
                    "settled_by": {"type": "string", "enum": ["stated", "verdict", "absence"]},
                },
                "required": ["item", "established", "settled_by"],
            },
        },
        "status": {"type": "string", "enum": [ANSWERED, PARTIAL, NOT_IN_CORPUS]},
        "answer": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "citations": {"type": "array", "items": {"type": "string"}},
        "explanation": {"type": "string"},
    },
    "required": ["asked", "status", "answer", "citations", "explanation"],
}

_RULES = """Answer the question from the evidence below and nothing else. Your own knowledge of
the real world does not count: if the evidence does not state it, it is not known.

Return JSON:
- asked: each separate thing the question asks for, and whether the evidence settles it.
  A fact or value (a time, a number, a name, what happened, what is confirmed) is established
  only when the evidence states it; when the evidence shows it is unknown, unverified, not
  recorded or only claimed, it is not established. A verdict (yes or no, whether a source is
  right, whether one record supersedes another, why two sources differ) is established when
  the evidence lets you decide it, including when the answer is no. "What is confirmed",
  "the official figure" or "the verified value" is a fact, not a verdict: when the evidence
  shows nothing confirms it, that item is not established.
  settled_by says how: "stated" when the evidence states the fact or value, "verdict" when you
  decided a yes/no, which-source or why question from it, "absence" when the evidence only shows
  the fact is unknown, unconfirmed, unrecorded or merely claimed. If your answer to an item is
  that nothing confirms, records or verifies it, that item is settled_by "absence".
- status: "answered" when the evidence answers everything asked; "partial" when it answers part
  of what is asked and the rest is not established; "not_in_corpus" when the evidence does not
  establish what is asked. When the question asks for a specific value (a number, a duration, a
  name, a time) that the evidence does not establish, the status is not_in_corpus even if you
  can say why it is unknown; put that reason in explanation. A yes/no or why question that the
  evidence lets you reason about is answered.
- answer: the facts asked for in at most three sentences, names, numbers and times exactly as
  the evidence gives them. For a yes/no or which-source-is-right question: the verdict first,
  then what the deciding evidence says (which source, what time), then why the others differ.
  Say clearly what is missing when partial. null when not_in_corpus.
- citations: the [ids] of every evidence item your answer relies on or discusses (including
  each record you compare or dismiss), and no others.
- explanation: one sentence on which evidence decided it.
"""

_SOURCE_RULES = """The evidence includes LA 2028 source records: each shows its issuer, how final
it says it is, an authority score, when it was published and, when known, the time its data
describes and when a decision took effect (local time and UTC).
- Trust the most authoritative record: a signed, certified or binding decision outranks a
  provisional display, a draft, a projection, an unverified personal account or a copy.
- A later publication does not supersede an earlier official decision when it repeats older or
  provisional data; say what it repeats.
- When the question asks what was true at a time, use only what was issued by then.
- An unverified claim stays a claim: report it as claimed, by whom, never as fact.
- The absence of a record is not evidence that something did not happen.
- The event article states the final outcome; records explain how it came about. When the
  event article and the most authoritative record agree, that is the answer, and a
  lower-authority record that contradicts them is wrong or out of date: say what it misread
  or repeats.
- When the question asks what is confirmed, verified or official and no record confirms it,
  list that as its own asked item and mark it not established (finding that nothing is
  confirmed does not establish it): the status is partial when other parts are answered.
- Name each claim or record you weigh and who issued it, and give the figures the authoritative
  records state alongside the ones asked for (for example nations with competitors).
- Give times as the records state them, with their zone, and say which kind of time it is
  (effective, published, scheduled, as displayed). Compare times in UTC: two records giving
  the same UTC moment in different zones agree, even when their local dates differ.
"""


def status_from_slots(data: Mapping[str, Any]) -> str:
    # Status follows from what is established, not from the label the model chose: every asked
    # item established is answered, some is partial, none is not_in_corpus.
    asked = [
        item for item in data.get("asked") or [] if isinstance(item, Mapping) and item.get("item")
    ]
    if asked:
        # An item the evidence settles only by showing it is unknown or unconfirmed is not
        # established, whatever the model's flag says.
        established = sum(
            item.get("established") is True and item.get("settled_by") != "absence"
            for item in asked
        )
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
) -> Outcome:
    if not evidence:
        return nothing(f"{gathered} The graph returned no evidence for this question.")
    rules = _RULES + (_SOURCE_RULES if sources else "")
    body = "\n\n".join(item.render() for item in evidence)
    if notes:
        body = f"Court notes (computed in code from the records):\n{notes}\n\n{body}"
    result = tracer.llm(
        "llm_answer",
        [
            {"role": "system", "content": rules},
            {"role": "user", "content": f"Evidence:\n{body}\n\nQuestion: {question}"},
        ],
        model=model,
        schema=_COMPOSE_SCHEMA,
        max_tokens=400,
    )
    started = time.perf_counter()
    data = result.data if isinstance(result.data, Mapping) else {}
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
        f" ({item.get('settled_by', '?')})"
        for item in data.get("asked") or []
        if isinstance(item, Mapping)
    )
    tracer.local("validate", started, f"{checks}; asked: {asked or 'none listed'}")
    explanation = f"{gathered} {note}".strip()
    if checks != "validated":
        explanation += f" The draft answer was {checks}."
    # A not_in_corpus answer keeps the documents that show the gap (they are its evidence).
    return Outcome(str(status), answer, tuple(sorted(set(cited))), explanation)


def _section_evidence(
    events: Mapping[str, EventRow], sections: Iterable[Mapping[str, Any]]
) -> list[Evidence]:
    out = []
    for row in sorted(sections, key=lambda row: (str(row["doc_id"]), int(row["position"]))):
        event = events.get(str(row["doc_id"]))
        title = (
            f"{event.sport} {event.year} {event.season} – {event.name}" if event else row["doc_id"]
        )
        heading = str(row["heading"]) or "Introduction"
        # The results table is already given row by row in the event's facts.
        if heading == _RESULTS_HEADING:
            continue
        text = _NOTICE.sub("", str(row["body"])).strip()
        if text:
            out.append(Evidence(str(row["doc_id"]), f"{title} – {heading}", text))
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
            label = f"{event.sport} {event.year} {event.season} – {event.name} – infobox"
            out.append(Evidence(event_id, label, text))
    return out


def _passages(tracer: Tracer, needle: str) -> list[Evidence]:
    printed = tracer.graph("passages", "passages", {"needle": needle, "k": 40})
    return [
        Evidence(
            str(row["doc_id"]),
            f"{row['title']} – {row['heading'] or 'Introduction'}",
            str(row["body"]).strip(),
            str(row["kind"]),
        )
        for row in printed[1]["passages"]
        if str(row["body"]).strip()
    ]


def _needles(mention: str) -> list[str]:
    # The full phrase first, then its most distinctive word ("Aleksandr Romankov" may be written
    # "Alexander Romankov" elsewhere).
    folded = fold(mention)
    words = sorted((word for word in folded.split() if len(word) > 3), key=len, reverse=True)
    return [folded] + ([words[0]] if words and words[0] != folded else [])


def _mentions(tracer: Tracer, *mentions: str | None) -> list[Evidence]:
    # Each mention is tried as a phrase, then by its most distinctive word; the first needle
    # that finds passages wins for that mention, and the mentions' passages are merged.
    found: list[Evidence] = []
    for mention in dict.fromkeys(m for m in mentions if m):
        for needle in _needles(mention):
            hits = _passages(tracer, needle)
            if hits:
                found += [item for item in hits if item not in found]
                break
    return found


def _similar(tracer: Tracer, text: str) -> list[Evidence]:
    # Semantic fallback when no section contains the words searched for: the sections nearest
    # the question by embedding, from TigerGraph's HNSW index. Far matches are dropped, so an
    # unrelated question still finds nothing.
    vector = tracer.embed("embed_query", text)
    printed = tracer.graph(
        "similar_sections", "similar_sections", {"query_vector": vector, "k": _SEMANTIC_K}
    )
    return [
        Evidence(
            str(row["doc_id"]),
            f"{row['title']} – {row['heading'] or 'Introduction'}",
            str(row["body"]).strip(),
            str(row["kind"]),
        )
        for row in printed[0]["passages"]
        if float(row["distance"]) <= _MAX_SEMANTIC_DISTANCE and str(row["body"]).strip()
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
        found = [item for item in _mentions(tracer, args.mention) if item not in evidence]
        evidence += found
        gathered.append(f"found {len(found)} passages mentioning {args.mention}")
    terms = terms_of(args.focus, args.mention, args.event)
    chosen = within_budget(rank(evidence, terms, _MAX_PASSAGES))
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
    # Hybrid retrieval: sections that literally mention what the planner named (ranked with
    # BM25) and the sections nearest the question by embedding (TigerGraph HNSW), fused with
    # reciprocal rank fusion. Literal hits find names; vectors find paraphrases.
    mention = args.mention or args.film or args.athlete or args.person or args.event
    found = _mentions(tracer, mention, args.focus) if mention or args.focus else []
    mention = mention or args.focus or "the question"
    records = sorted({item.doc_id for item in found if item.kind == "record"})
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
    literal = rank(found, terms_of(args.focus, mention), _MAX_PASSAGES)
    similar = [item for item in _similar(tracer, question) if item.kind != "record"]
    fused = fuse(literal, similar)[:_MAX_PASSAGES]
    if not fused:
        return nothing(f"No passage in the corpus mentions {mention} or is close to the question.")
    credits = _film_credits(tracer, fused)
    summary = (
        f"Graph search: {len(found)} passages mention {mention}; {len(similar)} sections are "
        "nearest the question by embedding (TigerGraph HNSW); fused by reciprocal rank"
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
        Evidence(film_id, f"{found[film_id]['title']} – Infobox credits", found[film_id]["credits"])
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
    return ("…" if start else "") + text[start : start + limit].strip() + "…"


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
        shared.append(Evidence(item.doc_id, item.label, text, item.kind))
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
