# The StelliumR2 graph schema, declared once as data. The same declaration renders the GSQL
# schema-change job, checks every payload the loader upserts, and lists the types whose counts
# go into graph_counts.json, so the three can never drift apart.
from __future__ import annotations

from dataclasses import dataclass

GRAPH_NAME = "StelliumR2"

# Attribute types the loader knows how to serialise for a REST upsert.
ATTRIBUTE_TYPES = frozenset({"STRING", "INT", "DOUBLE", "BOOL", "DATETIME", "LIST<STRING>"})

# Numeric attributes use this value when the corpus does not state the number, so a stated zero
# and an absent value stay distinguishable in every query (no count or amount is negative).
UNKNOWN_NUMBER = -1


@dataclass(frozen=True, slots=True)
class Attr:
    name: str
    type: str


@dataclass(frozen=True, slots=True)
class VertexType:
    name: str
    key: str
    attrs: tuple[Attr, ...]


@dataclass(frozen=True, slots=True)
class EdgeType:
    name: str
    pairs: tuple[tuple[str, str], ...]
    attrs: tuple[Attr, ...] = ()
    # Attributes that tell parallel edges between the same two vertices apart.
    discriminator: tuple[str, ...] = ()

    @property
    def reverse(self) -> str:
        return f"reverse_{self.name}"


@dataclass(frozen=True, slots=True)
class VectorAttr:
    # An embedding stored on a vertex with TigerGraph's HNSW index (TigerGraph 4.2+).
    vertex: str
    name: str
    dimension: int
    metric: str = "COSINE"


def _attrs(spec: str) -> tuple[Attr, ...]:
    # "title STRING, year INT" -> (Attr("title", "STRING"), Attr("year", "INT"))
    out: list[Attr] = []
    for part in spec.split(","):
        name, _, kind = part.strip().partition(" ")
        out.append(Attr(name, kind.strip()))
    return tuple(out)


VERTICES: tuple[VertexType, ...] = (
    # Every corpus line, whatever it describes; doc_id is what citations name.
    VertexType(
        "Document",
        "doc_id",
        _attrs("title STRING, kind STRING, synthetic BOOL, url STRING, approx_tokens INT"),
    ),
    # length: the section's BM25 word count (title and heading included).
    VertexType(
        "Section", "section_id", _attrs("heading STRING, body STRING, position INT, length INT")
    ),
    # One vertex per indexed word; its HAS_WORD in-degree is the word's document frequency.
    VertexType("Word", "word_id", ()),
    VertexType("Games", "games_id", _attrs("year INT, season STRING")),
    VertexType("Sport", "sport_id", _attrs("name STRING")),
    VertexType("EventSeries", "series_id", _attrs("label STRING, sport STRING, season STRING")),
    VertexType(
        "Event",
        "event_id",
        _attrs(
            "name STRING, sport STRING, year INT, season STRING, gender STRING,"
            " numbers LIST<STRING>, competitors INT, nations INT, venue STRING,"
            " dates STRING, win_value STRING, is_team BOOL, synthetic BOOL,"
            " unawarded LIST<STRING>"
        ),
    ),
    VertexType("Athlete", "athlete_id", _attrs("name STRING")),
    VertexType("Noc", "noc_id", _attrs("code STRING")),
    VertexType("Venue", "venue_id", _attrs("name STRING")),
    VertexType(
        "ResultRow",
        "result_id",
        _attrs("place INT, status STRING, athlete STRING, noc STRING, mark STRING"),
    ),
    VertexType(
        "Film",
        "film_id",
        _attrs(
            "title STRING, title_key STRING, year INT, budget_low DOUBLE, budget_high DOUBLE,"
            " budget_currency STRING, budget_raw STRING, gross_low DOUBLE,"
            " gross_high DOUBLE, gross_currency STRING, gross_raw STRING, credits STRING"
        ),
    ),
    # Directors and officeholders, plus predecessors and successors that only appear by name;
    # doc_id is the person's own article when the corpus has one, otherwise empty.
    VertexType("Person", "person_id", _attrs("name STRING, doc_id STRING")),
    VertexType(
        "OfficeTerm",
        "term_id",
        _attrs(
            "office STRING, office_key STRING, office_explicit BOOL, ordinals LIST<STRING>,"
            " start_text STRING,"
            " end_text STRING, start_year INT, end_year INT, predecessor STRING,"
            " successor STRING"
        ),
    ),
    VertexType("Source", "source_id", _attrs("name STRING")),
    VertexType(
        "SourceRecord",
        "record_id",
        _attrs(
            "title STRING, published_local STRING, zone STRING, utc_offset_minutes INT,"
            " published_utc DATETIME, body STRING, issuer_kind STRING, finality STRING,"
            " authority INT, data_as_of_utc STRING, effective_utc STRING, times LIST<STRING>,"
            " named LIST<STRING>"
        ),
    ),
)

_DOCUMENTED = ("Event", "Film", "OfficeTerm", "SourceRecord")

EDGES: tuple[EdgeType, ...] = (
    EdgeType("DESCRIBED_IN", tuple((kind, "Document") for kind in _DOCUMENTED)),
    EdgeType("HAS_SECTION", (("Document", "Section"),)),
    # Reading order inside a document: the next section; the reverse edge gives the previous.
    EdgeType("NEXT_SECTION", (("Section", "Section"),)),
    # tf: how often the word occurs in the section (the BM25 term frequency).
    EdgeType("HAS_WORD", (("Section", "Word"),), _attrs("tf INT")),
    EdgeType("AT_GAMES", (("Event", "Games"),)),
    EdgeType("IN_SPORT", (("Event", "Sport"), ("EventSeries", "Sport"))),
    EdgeType("IN_SERIES", (("Event", "EventSeries"),)),
    EdgeType("HELD_AT", (("Event", "Venue"),)),
    # Single-athlete medals only: careers never count flattened team fields.
    EdgeType(
        "WON",
        (("Athlete", "Event"),),
        _attrs("colour STRING, noc STRING, slot INT"),
        discriminator=("colour", "slot"),
    ),
    # Every medal, team or not, credited to the nation; this is what nation tallies count.
    EdgeType(
        "MEDAL_FOR",
        (("Noc", "Event"),),
        _attrs("colour STRING, slot INT, team BOOL, holder STRING"),
        discriminator=("colour", "slot"),
    ),
    EdgeType("HAS_RESULT", (("Event", "ResultRow"),)),
    EdgeType("ACHIEVED", (("Athlete", "ResultRow"),)),
    EdgeType("DIRECTED", (("Person", "Film"),)),
    EdgeType("HELD", (("Person", "OfficeTerm"),)),
    # FROM succeeded TO in the office named on the term the edge was read from; office_explicit
    # is false when that term named no office and inherited the one listed before it.
    EdgeType(
        "SUCCEEDED",
        (("Person", "Person"),),
        _attrs("term_id STRING, office STRING, office_explicit BOOL"),
        discriminator=("term_id",),
    ),
    EdgeType("PUBLISHED_BY", (("SourceRecord", "Source"),)),
    # What a record is about, read at build time and checked against the athletes it names.
    EdgeType("ABOUT", (("SourceRecord", "Event"),)),
    EdgeType("MENTIONS", (("SourceRecord", "Athlete"),)),
)

_VERTEX_BY_NAME = {vertex.name: vertex for vertex in VERTICES}
_EDGE_BY_NAME = {edge.name: edge for edge in EDGES}


def vertex_type(name: str) -> VertexType:
    return _VERTEX_BY_NAME[name]


def edge_type(name: str) -> EdgeType:
    return _EDGE_BY_NAME[name]


def _render_attrs(attrs: tuple[Attr, ...]) -> str:
    return ", ".join(f"{attr.name} {attr.type}" for attr in attrs)


def _render_vertex(vertex: VertexType) -> str:
    columns = f"PRIMARY_ID {vertex.key} STRING"
    if vertex.attrs:
        columns += ", " + _render_attrs(vertex.attrs)
    return f'ADD VERTEX {vertex.name} ({columns}) WITH PRIMARY_ID_AS_ATTRIBUTE="true";'


def _render_edge(edge: EdgeType) -> str:
    parts = [" | ".join(f"FROM {source}, TO {target}" for source, target in edge.pairs)]
    if edge.discriminator:
        keyed = tuple(attr for attr in edge.attrs if attr.name in edge.discriminator)
        parts.append(f"DISCRIMINATOR({_render_attrs(keyed)})")
        rest = tuple(attr for attr in edge.attrs if attr.name not in edge.discriminator)
    else:
        rest = edge.attrs
    if rest:
        parts.append(_render_attrs(rest))
    return f'ADD DIRECTED EDGE {edge.name} ({", ".join(parts)}) WITH REVERSE_EDGE="{edge.reverse}";'


def schema_change_gsql(graph: str = GRAPH_NAME, job: str = "stellium_r2_schema") -> str:
    # Local (graph-scoped) types, so dropping the graph removes them and a rebuild starts clean.
    # Vector attributes go in a second job: TigerGraph adds them only to a vertex type that
    # already exists.
    statements = [_render_vertex(vertex) for vertex in VERTICES]
    statements += [_render_edge(edge) for edge in EDGES]
    body = "\n".join(f"  {statement}" for statement in statements)
    out = (
        f"CREATE GRAPH {graph}()\n"
        f"USE GRAPH {graph}\n"
        f"CREATE SCHEMA_CHANGE JOB {job} FOR GRAPH {graph} {{\n{body}\n}}\n"
        f"RUN SCHEMA_CHANGE JOB {job}\n"
        f"DROP JOB {job}\n"
    )
    if VECTORS:
        vectors = "\n".join(
            f"  ALTER VERTEX {v.vertex} ADD VECTOR ATTRIBUTE {v.name} "
            f'(DIMENSION={v.dimension}, METRIC="{v.metric}");'
            for v in VECTORS
        )
        out += (
            f"CREATE SCHEMA_CHANGE JOB {job}_vectors FOR GRAPH {graph} {{\n{vectors}\n}}\n"
            f"RUN SCHEMA_CHANGE JOB {job}_vectors\n"
            f"DROP JOB {job}_vectors\n"
        )
    return out


# Section embeddings (gemini-embedding-2, 1,536-d) for the semantic side of text search.
VECTORS: tuple[VectorAttr, ...] = (VectorAttr("Section", "embedding", 1536),)


def drop_graph_gsql(graph: str = GRAPH_NAME) -> str:
    return f"DROP GRAPH {graph} CASCADE\n"
