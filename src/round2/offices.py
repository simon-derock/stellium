# Officeholder infoboxes to typed terms. A box holds numbered groups (term_start, term_start1,
# office2, predecessor2 ...). A group may omit its office; it then inherits the previous
# group's office, flagged as inferred so tools can prefer explicitly named terms and the
# succession chain can be confirmed from the other person's article.
from __future__ import annotations

import re
from dataclasses import dataclass

from src.round2.corpus import Doc
from src.round2.infobox import Infobox, parse_infobox

_GROUP_KEY = re.compile(r"^(?:office|order|title|term_start|term_end|predecessor|successor)(\d*)$")
_ORDINAL = re.compile(r"\b\d+(?:st|nd|rd|th)\b")
_LEADING_ORDINALS = re.compile(r"^(?:\d+(?:st|nd|rd|th)(?:,\s*|\s+and\s+|\s*&\s*|\s+))+")
_YEAR = re.compile(r"\b(1[6-9]\d\d|20\d\d)\b")
_NO_PERSON = re.compile(
    r"^(?:position (?:established|abolished)|none|vacant|new (?:office|seat))", re.I
)


@dataclass(frozen=True, slots=True)
class OfficeTerm:
    person: str
    doc_id: str
    group: str
    office: str | None
    office_explicit: bool
    ordinals: tuple[str, ...]
    start: str | None
    end: str | None
    start_year: int | None
    end_year: int | None
    predecessor: str | None
    successor: str | None


def split_office(raw: str) -> tuple[str, tuple[str, ...]]:
    # "69th and 71st Governor of North Carolina" -> ("Governor of North Carolina", (69th, 71st))
    ordinals = tuple(_ORDINAL.findall(raw))
    return _LEADING_ORDINALS.sub("", raw).strip(), ordinals


def _year(raw: str | None) -> int | None:
    match = _YEAR.search(raw or "")
    return int(match.group(1)) if match else None


def _person(raw: str | None) -> str | None:
    value = (raw or "").strip()
    return None if not value or _NO_PERSON.match(value) else value


def _groups(box: Infobox) -> list[str]:
    # Group suffixes in order of first appearance: "" first, then 1, 2, ... as written.
    seen: list[str] = []
    for key in box.fields:
        match = _GROUP_KEY.match(key)
        if match and match.group(1) not in seen:
            seen.append(match.group(1))
    return sorted(seen, key=lambda suffix: int(suffix) if suffix else 0)


def _office_name(box: Infobox, suffix: str) -> str | None:
    for key in ("office", "order", "title"):
        value = box.get(f"{key}{suffix}")
        if value:
            return value
    seat = box.get(f"jr/sr{suffix}")
    state = box.get(f"state{suffix}")
    if seat and state:
        return f"{seat} from {state}"
    return seat


def parse_offices(doc: Doc) -> list[OfficeTerm]:
    box = parse_infobox(doc.text)
    if box is None or box.kind != "officeholder":
        return []
    person = box.get("name") or doc.title
    terms: list[OfficeTerm] = []
    inherited: tuple[str | None, tuple[str, ...]] = (None, ())
    for suffix in _groups(box):
        named = _office_name(box, suffix)
        if named:
            inherited = split_office(named)
        start, end = box.get(f"term_start{suffix}"), box.get(f"term_end{suffix}")
        predecessor = _person(box.get(f"predecessor{suffix}"))
        successor = _person(box.get(f"successor{suffix}"))
        if not (start or end or predecessor or successor or named):
            continue
        office, ordinals = inherited
        terms.append(
            OfficeTerm(
                person=person,
                doc_id=doc.doc_id,
                group=suffix,
                office=office,
                office_explicit=named is not None,
                ordinals=ordinals if named else (),
                start=start,
                end=end,
                start_year=_year(start),
                end_year=_year(end),
                predecessor=predecessor,
                successor=successor,
            )
        )
    return terms
