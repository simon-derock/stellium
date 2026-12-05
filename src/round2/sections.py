# Splits an article body into titled sections. Corpus articles mark a heading as a short first
# line of a paragraph followed by its text ("Medal reallocation\nKateryna ... was disqualified").
# Paragraphs without a heading continue the section before them; the lead has heading "".
from __future__ import annotations

from dataclasses import dataclass

_MAX_HEADING_WORDS = 6
# A short table row ("Rank | Gymnast | Total", "Rank!!Lane!!Athlete") is not a heading: taking it
# for one would cut the table in two.
_TABLE_MARKS = ("|", "!!")
# Retrieval units shorter than this are mostly bare heading chains ("Heat 2" whose table the
# corpus dropped, followed by "Heat 3"): alone they would only repeat their article's title.
MIN_SECTION_CHARS = 200
RESULTS_HEADING = "Results table"


@dataclass(frozen=True, slots=True)
class Section:
    heading: str
    text: str


def _heading_of(paragraph: str) -> tuple[str, str] | None:
    first, newline, rest = paragraph.partition("\n")
    first = first.strip()
    if not newline or not rest.strip() or not first:
        return None
    if len(first.split()) > _MAX_HEADING_WORDS or first.endswith((".", ":", "!", "?")):
        return None
    if not first[0].isupper() or any(mark in first for mark in _TABLE_MARKS):
        return None
    return first, rest.strip()


def split_sections(body: str) -> list[Section]:
    sections: list[Section] = []
    heading, parts = "", []
    for paragraph in (chunk.strip() for chunk in body.split("\n\n")):
        if not paragraph:
            continue
        titled = _heading_of(paragraph)
        if titled is None:
            parts.append(paragraph)
            continue
        if parts or heading:
            sections.append(Section(heading, "\n\n".join(parts)))
        heading, parts = titled[0], [titled[1]]
    if parts or heading:
        sections.append(Section(heading, "\n\n".join(parts)))
    return sections


def _inline(section: Section) -> str:
    return f"{section.heading}\n{section.text}" if section.heading else section.text


def _joined(first: Section, then: Section) -> Section:
    return Section(first.heading, f"{first.text}\n\n{_inline(then)}")


def merge_small(sections: list[Section], min_chars: int = MIN_SECTION_CHARS) -> list[Section]:
    # The graph's sections: a short section joins the one before it, its heading kept as a line
    # of text, and short sections before the first long one join that one. A results table
    # stays whole and alone (tools read its rows from the graph and skip its text). Parsers
    # keep reading the unmerged split.
    out: list[Section] = []
    waiting: Section | None = None
    for section in sections:
        table = section.heading == RESULTS_HEADING
        if not table and len(section.text) < min_chars:
            if out and out[-1].heading != RESULTS_HEADING:
                out[-1] = _joined(out[-1], section)
            else:
                waiting = section if waiting is None else _joined(waiting, section)
            continue
        if waiting is not None:
            if table:
                out.append(waiting)
            else:
                section = _joined(waiting, section)
            waiting = None
        out.append(section)
    if waiting is not None:
        out.append(waiting)
    return out


def section_text(sections: list[Section], heading: str) -> str | None:
    # Case-insensitive lookup; several sections with one heading are joined in order.
    wanted = heading.casefold()
    found = [section.text for section in sections if section.heading.casefold() == wanted]
    return "\n\n".join(found) if found else None
