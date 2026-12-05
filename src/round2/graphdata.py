# Corpus documents to graph rows: every vertex and edge the loader upserts, built in memory with
# no database so the mapping is testable and the counts are known before anything is sent.
# Vertex ids for named things are folded names, so one athlete across many articles is one
# vertex; ids for document-derived things are the doc_id (plus a suffix), so every row can be
# traced back to the document a citation will name.
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from src.round2.corpus import Doc
from src.round2.events import EventDoc, parse_event
from src.round2.extract import RecordFacts
from src.round2.films import Film, Money, parse_film
from src.round2.infobox import split_box
from src.round2.offices import OfficeTerm, parse_offices
from src.round2.records import SourceRecord, parse_record
from src.round2.schema import UNKNOWN_NUMBER, edge_type, vertex_type
from src.round2.sections import merge_small, split_sections
from src.round2.text import NOTICE, fold, index_terms

Value = str | int | float | bool | list[str]
_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
# A record whose named athletes point elsewhere is re-linked only to a handful of events.
_MAX_INFERRED_EVENTS = 2
# "James Martin (politician)" -> "James Martin"
_DISAMBIGUATION = re.compile(r"\s*\([^)]*\)$")


@dataclass(frozen=True, slots=True)
class EdgeRow:
    kind: str
    source_type: str
    source_id: str
    target_type: str
    target_id: str
    attrs: Mapping[str, Value]

    def key(self) -> tuple[str, ...]:
        # Parallel edges are told apart by the discriminator values, as TigerGraph does.
        discriminator = tuple(str(self.attrs[name]) for name in edge_type(self.kind).discriminator)
        return (self.kind, self.source_type, self.source_id, self.target_id, *discriminator)


def _is_unset(value: Value) -> bool:
    return value in ("", UNKNOWN_NUMBER, False) or value == []


@dataclass(slots=True)
class GraphData:
    vertices: dict[str, dict[str, dict[str, Value]]] = field(default_factory=dict)
    edges: dict[tuple[str, ...], EdgeRow] = field(default_factory=dict)

    def vertex(self, kind: str, vertex_id: str, /, **attrs: Value) -> str:
        # A vertex seen again keeps what it has and only fills attributes still unset, so the
        # order articles are read in never decides a value.
        rows = self.vertices.setdefault(kind, {})
        existing = rows.get(vertex_id)
        if existing is None:
            rows[vertex_id] = dict(attrs)
        else:
            for name, value in attrs.items():
                if _is_unset(existing.get(name, "")) and not _is_unset(value):
                    existing[name] = value
        return vertex_id

    def edge(
        self,
        kind: str,
        source: tuple[str, str],
        target: tuple[str, str],
        /,
        **attrs: Value,
    ) -> None:
        row = EdgeRow(kind, source[0], source[1], target[0], target[1], attrs)
        self.edges.setdefault(row.key(), row)

    def counts(self) -> dict[str, int]:
        out = {kind: len(rows) for kind, rows in sorted(self.vertices.items())}
        for row in self.edges.values():
            out[row.kind] = out.get(row.kind, 0) + 1
        return out


def _number(value: int | float | None) -> int | float:
    return UNKNOWN_NUMBER if value is None else value


def doc_kind(doc: Doc) -> tuple[str, object]:
    # The parser that accepts a document decides its kind; order matters only for documents
    # two parsers could read, and none do in this corpus.
    if (record := parse_record(doc)) is not None:
        return "record", record
    if (event := parse_event(doc)) is not None:
        return "event", event
    if (film := parse_film(doc)) is not None:
        return "film", film
    if terms := parse_offices(doc):
        return "officeholder", terms
    return "other", None


def _add_document(graph: GraphData, doc: Doc, kind: str) -> None:
    graph.vertex(
        "Document",
        doc.doc_id,
        title=doc.title,
        kind=kind,
        synthetic=doc.synthetic,
        url=doc.url or "",
        approx_tokens=doc.approx_tokens,
    )
    body = NOTICE.sub("", split_box(doc.text)[1])
    previous: str | None = None
    for position, section in enumerate(merge_small(split_sections(body))):
        # BM25 sees the title and heading too, so a film's own article ranks for its title.
        words = Counter(index_terms(f"{doc.title}\n{section.heading}\n{section.text}"))
        section_id = graph.vertex(
            "Section",
            f"{doc.doc_id}#s{position}",
            heading=section.heading,
            body=section.text,
            position=position,
            length=sum(words.values()),
        )
        graph.edge("HAS_SECTION", ("Document", doc.doc_id), ("Section", section_id))
        if previous is not None:
            graph.edge("NEXT_SECTION", ("Section", previous), ("Section", section_id))
        previous = section_id
        for word, count in sorted(words.items()):
            graph.vertex("Word", word)
            graph.edge("HAS_WORD", ("Section", section_id), ("Word", word), tf=count)


def _add_event(graph: GraphData, event: EventDoc) -> None:
    node = ("Event", event.doc_id)
    graph.vertex(
        "Event",
        event.doc_id,
        name=event.name,
        sport=event.sport,
        year=event.year,
        season=event.season,
        gender=event.gender or "",
        numbers=list(event.numbers),
        competitors=_number(event.competitors),
        nations=_number(event.nations),
        venue=event.venue or "",
        dates=event.dates or "",
        win_value=event.win_value or "",
        is_team=event.is_team,
        synthetic=event.synthetic,
        unawarded=list(event.unawarded),
    )
    graph.edge("DESCRIBED_IN", node, ("Document", event.doc_id))
    games = graph.vertex(
        "Games", f"{event.year} {event.season}", year=event.year, season=event.season
    )
    graph.edge("AT_GAMES", node, ("Games", games))
    sport = graph.vertex("Sport", fold(event.sport), name=event.sport)
    graph.edge("IN_SPORT", node, ("Sport", sport))
    series = graph.vertex(
        "EventSeries", event.series_key, label=event.name, sport=event.sport, season=event.season
    )
    graph.edge("IN_SERIES", node, ("EventSeries", series))
    graph.edge("IN_SPORT", ("EventSeries", series), ("Sport", sport))
    if event.venue:
        venue = graph.vertex("Venue", fold(event.venue), name=event.venue)
        graph.edge("HELD_AT", node, ("Venue", venue))
    slots: dict[str, int] = {}
    for medal in event.medals:
        slot = slots[medal.colour] = slots.get(medal.colour, 0) + 1
        if medal.noc:
            noc = graph.vertex("Noc", medal.noc, code=medal.noc)
            graph.edge(
                "MEDAL_FOR",
                ("Noc", noc),
                node,
                colour=medal.colour,
                slot=slot,
                team=medal.team,
                holder=medal.athlete,
            )
        if not medal.team:
            athlete = graph.vertex("Athlete", fold(medal.athlete), name=medal.athlete)
            graph.edge(
                "WON",
                ("Athlete", athlete),
                node,
                colour=medal.colour,
                noc=medal.noc or "",
                slot=slot,
            )
    for index, row in enumerate(event.results):
        result_id = graph.vertex(
            "ResultRow",
            f"{event.doc_id}#r{index}",
            place=_number(row.rank),
            status=row.status or "",
            athlete=row.athlete,
            noc=row.noc or "",
            mark=row.mark or "",
        )
        graph.edge("HAS_RESULT", node, ("ResultRow", result_id))
        if row.athlete:
            athlete = graph.vertex("Athlete", fold(row.athlete), name=row.athlete)
            graph.edge("ACHIEVED", ("Athlete", athlete), ("ResultRow", result_id))


def _money(prefix: str, money: Money | None) -> dict[str, Value]:
    return {
        f"{prefix}_low": _number(money.low if money else None),
        f"{prefix}_high": _number(money.high if money else None),
        f"{prefix}_currency": (money.currency or "") if money else "",
        f"{prefix}_raw": money.raw if money else "",
    }


@dataclass(frozen=True, slots=True)
class People:
    # A person with an article is one vertex under the article's title, whichever form of the
    # name ("Dick Riley", "Richard Riley") another document uses for them.
    canonical: Mapping[str, str]
    display: Mapping[str, str]
    articles: Mapping[str, str]

    def resolve(self, name: str) -> str:
        folded = fold(name)
        return self.canonical.get(folded, folded)


def index_people(parsed: Iterable[tuple[Doc, str, object]]) -> People:
    canonical: dict[str, str] = {}
    display: dict[str, str] = {}
    articles: dict[str, str] = {}
    for doc, kind, value in parsed:
        if kind not in ("officeholder", "other"):
            continue
        title = _DISAMBIGUATION.sub("", doc.title).strip()
        person_id = fold(title)
        articles.setdefault(person_id, doc.doc_id)
        display.setdefault(person_id, title)
        canonical.setdefault(person_id, person_id)
        if isinstance(value, list):
            for term in value:
                if isinstance(term, OfficeTerm):
                    canonical.setdefault(fold(term.person), person_id)
    return People(canonical, display, articles)


def _person(graph: GraphData, name: str, people: People) -> str:
    person_id = people.resolve(name)
    return graph.vertex(
        "Person",
        person_id,
        name=people.display.get(person_id, name),
        doc_id=people.articles.get(person_id, ""),
    )


def _add_film(graph: GraphData, film: Film, people: People) -> None:
    node = ("Film", film.doc_id)
    graph.vertex(
        "Film",
        film.doc_id,
        title=film.title,
        title_key=fold(film.title),
        year=_number(film.year),
        **_money("budget", film.budget),
        **_money("gross", film.gross),
        credits=film.credits,
    )
    graph.edge("DESCRIBED_IN", node, ("Document", film.doc_id))
    for director in film.directors:
        graph.edge("DIRECTED", ("Person", _person(graph, director, people)), node)


def _add_term(graph: GraphData, term: OfficeTerm, people: People) -> None:
    term_id = f"{term.doc_id}#{term.group or 'main'}"
    node = ("OfficeTerm", term_id)
    graph.vertex(
        "OfficeTerm",
        term_id,
        office=term.office or "",
        office_key=fold(term.office or ""),
        office_explicit=term.office_explicit,
        ordinals=list(term.ordinals),
        start_text=term.start or "",
        end_text=term.end or "",
        start_year=_number(term.start_year),
        end_year=_number(term.end_year),
        predecessor=term.predecessor or "",
        successor=term.successor or "",
    )
    graph.edge("DESCRIBED_IN", node, ("Document", term.doc_id))
    holder = _person(graph, term.person, people)
    graph.edge("HELD", ("Person", holder), node)
    office = term.office or ""
    if term.predecessor:
        previous = _person(graph, term.predecessor, people)
        graph.edge(
            "SUCCEEDED",
            ("Person", holder),
            ("Person", previous),
            term_id=term_id,
            office=office,
            office_explicit=term.office_explicit,
        )
    if term.successor:
        following = _person(graph, term.successor, people)
        graph.edge(
            "SUCCEEDED",
            ("Person", following),
            ("Person", holder),
            term_id=term_id,
            office=office,
            office_explicit=term.office_explicit,
        )


def _add_record(graph: GraphData, record: SourceRecord, facts: RecordFacts | None) -> None:
    node = ("SourceRecord", record.doc_id)
    graph.vertex(
        "SourceRecord",
        record.doc_id,
        title=record.title,
        published_local=record.published_local,
        zone=record.zone or "",
        utc_offset_minutes=record.utc_offset_minutes,
        published_utc=record.published_utc.strftime(_DATETIME_FORMAT),
        body=record.body,
        issuer_kind=facts.issuer_kind if facts else "",
        finality=facts.finality if facts else "",
        authority=facts.authority if facts else UNKNOWN_NUMBER,
        data_as_of_utc=facts.data_as_of_utc if facts else "",
        effective_utc=facts.effective_utc if facts else "",
        times=[f"{time.text} = {time.utc} UTC" for time in facts.times] if facts else [],
        named=list(facts.athletes) if facts else [],
    )
    graph.edge("DESCRIBED_IN", node, ("Document", record.doc_id))
    source = graph.vertex("Source", fold(record.source), name=record.source)
    graph.edge("PUBLISHED_BY", node, ("Source", source))


def _synthetic_events_by_athlete(graph: GraphData) -> dict[str, set[str]]:
    # LA 2028 events each athlete won a medal in or has a result row for.
    synthetic = {
        event_id
        for event_id, attrs in graph.vertices.get("Event", {}).items()
        if attrs["synthetic"]
    }
    owner = {
        row.target_id: row.source_id for row in graph.edges.values() if row.kind == "HAS_RESULT"
    }
    events: dict[str, set[str]] = {}
    for row in graph.edges.values():
        if row.kind == "WON" and row.target_id in synthetic:
            events.setdefault(row.source_id, set()).add(row.target_id)
        elif row.kind == "ACHIEVED" and owner.get(row.target_id) in synthetic:
            events.setdefault(row.source_id, set()).add(owner[row.target_id])
    return events


def link_records(graph: GraphData, facts: Mapping[str, RecordFacts]) -> None:
    # The model's event choice must agree with the athletes the record names: when the named
    # athletes all compete elsewhere, the record is about their event. Mentions link only to
    # athletes the event articles already know; other names stay text on the record.
    by_athlete = _synthetic_events_by_athlete(graph)
    athletes = graph.vertices.get("Athlete", {})
    for doc_id, record in sorted(facts.items()):
        if doc_id not in graph.vertices.get("SourceRecord", {}):
            continue
        known = sorted({fold(name) for name in record.athletes} & set(athletes))
        votes = Counter(event for athlete in known for event in by_athlete.get(athlete, set()))
        # The events most of the named athletes compete in; one shared name is not enough.
        theirs = {event for event, count in votes.items() if count == max(votes.values())}
        about = set(record.event_ids)
        if theirs and not about & set(votes) and len(theirs) <= _MAX_INFERRED_EVENTS:
            about = theirs
        for event_id in sorted(about):
            graph.edge("ABOUT", ("SourceRecord", doc_id), ("Event", event_id))
        for athlete in known:
            graph.edge("MENTIONS", ("SourceRecord", doc_id), ("Athlete", athlete))


def build_graph(
    docs: Iterable[Doc], record_facts: Mapping[str, RecordFacts] | None = None
) -> GraphData:
    graph = GraphData()
    parsed = [(doc, *doc_kind(doc)) for doc in docs]
    people = index_people(parsed)
    for doc, kind, value in parsed:
        _add_document(graph, doc, kind)
        if isinstance(value, SourceRecord):
            _add_record(graph, value, (record_facts or {}).get(doc.doc_id))
        elif isinstance(value, EventDoc):
            _add_event(graph, value)
        elif isinstance(value, Film):
            _add_film(graph, value, people)
        elif isinstance(value, list):
            for term in value:
                _add_term(graph, term, people)
    if record_facts:
        link_records(graph, record_facts)
    return graph


def check_against_schema(graph: GraphData) -> None:
    # Every row must carry exactly the declared attributes, so a parser change that adds or
    # drops a field fails here instead of as a half-loaded graph.
    for kind, rows in graph.vertices.items():
        declared = {attr.name for attr in vertex_type(kind).attrs}
        for vertex_id, attrs in rows.items():
            if set(attrs) != declared:
                raise ValueError(f"{kind} {vertex_id}: attributes {sorted(attrs)} != schema")
    for row in graph.edges.values():
        spec = edge_type(row.kind)
        if (row.source_type, row.target_type) not in spec.pairs:
            raise ValueError(f"{row.kind}: {row.source_type} -> {row.target_type} not declared")
        if set(row.attrs) != {attr.name for attr in spec.attrs}:
            raise ValueError(f"{row.kind} {row.source_id}: attributes {sorted(row.attrs)}")
        if row.target_id not in graph.vertices.get(row.target_type, {}):
            raise ValueError(f"{row.kind}: missing target {row.target_type} {row.target_id}")
        if row.source_id not in graph.vertices.get(row.source_type, {}):
            raise ValueError(f"{row.kind}: missing source {row.source_type} {row.source_id}")
