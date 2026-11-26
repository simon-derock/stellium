# Splits an article body into titled sections. Corpus articles mark a heading as a short first
# line of a paragraph followed by its text ("Medal reallocation\nKateryna ... was disqualified").
# Paragraphs without a heading continue the section before them; the lead has heading "".
from __future__ import annotations

from dataclasses import dataclass

_MAX_HEADING_WORDS = 6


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
    if not first[0].isupper():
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


def section_text(sections: list[Section], heading: str) -> str | None:
    # Case-insensitive lookup; several sections with one heading are joined in order.
    wanted = heading.casefold()
    found = [section.text for section in sections if section.heading.casefold() == wanted]
    return "\n\n".join(found) if found else None
