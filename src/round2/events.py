# Olympic event articles to typed records: title facets, medals (with shared medals, team flags
# and tournament placings), participation counts, LA 2028 result tables and titled sections (Conditions, Medal
# reallocation). Everything here reads corpus text only; nothing reads a question.
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from src.round2.corpus import Doc
from src.round2.infobox import Infobox, parse_infobox
from src.round2.sections import Section, section_text, split_sections
from src.round2.text import fold, is_team_field

_TITLE = re.compile(
    r"^(?P<sport>.+?) at the (?P<year>\d{4}) (?P<season>Summer|Winter) Olympics – (?P<event>.+)$"
)
_LEADING_INT = re.compile(r"^\s*(\d[\d,]*)")
_NUMBER = re.compile(r"\+?\d+(?:\.\d+)?")
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d{3})")
_COLOURS = ("gold", "silver", "bronze")
# Team tournaments (football, handball, hockey, water polo) name the podium by finishing place.
_PLACE_KEYS = (
    ("gold", ("champion", "champion_other", "winners")),
    ("silver", ("second", "second_other")),
    ("bronze", ("third", "third_other")),
)
# "CAN", "23 CMR" (an under-23 squad): the NOC code a tournament field credits.
_TEAM_CODE = re.compile(r"^(?:\d+ )?(?P<code>[A-Z]{3})$")
# A medal field holding only a nation: "CAN", "FRA (2nd title)".
_NATION_ONLY = re.compile(r"^(?P<code>[A-Z]{3})(?: \([^)]*\))?$")
# Medal fields that state no medal went to anyone ("vacant", "not awarded").
_UNAWARDED = ("vacant", "not awarded")
_MAX_SHARED = 3
_RESULTS_HEADING = "Results table"


@dataclass(frozen=True, slots=True)
class Medal:
    colour: str
    athlete: str
    noc: str | None
    team: bool


@dataclass(frozen=True, slots=True)
class ResultRow:
    rank: int | None
    status: str | None
    athlete: str
    noc: str | None
    mark: str | None


@dataclass(frozen=True, slots=True)
class EventDoc:
    doc_id: str
    sport: str
    year: int
    season: str
    name: str
    gender: str | None
    numbers: tuple[str, ...]
    series_key: str
    competitors: int | None
    nations: int | None
    venue: str | None
    dates: str | None
    win_value: str | None
    is_team: bool
    synthetic: bool
    medals: tuple[Medal, ...]
    # "bronze: not awarded", "gold: vacant": a stated fact, never an athlete.
    unawarded: tuple[str, ...]
    results: tuple[ResultRow, ...]
    sections: tuple[Section, ...]

    def section(self, heading: str) -> str | None:
        return section_text(list(self.sections), heading)


def leading_int(raw: str | None) -> int | None:
    # "40 (10 teams)" -> 40, "1,234" -> 1234; None when the field does not start with a number.
    match = _LEADING_INT.match(raw or "")
    return int(match.group(1).replace(",", "")) if match else None


def gender_of(event_name: str) -> str | None:
    folded = fold(event_name)
    if re.search(r"\bmixed\b", folded):
        return "mixed"
    if re.search(r"\b(?:women|woman|ladies)\b", folded):
        return "women"
    if re.search(r"\b(?:men|man)\b", folded):
        return "men"
    return None


def numbers_of(event_name: str) -> tuple[str, ...]:
    # Every number in an event name, so "+100 kg" never matches "100 kg" and "4 × 400" never
    # matches "4 × 100": strict event matching compares these exactly.
    return tuple(_NUMBER.findall(_DIGIT_COMMA.sub("", fold(event_name))))


def canonical_label(event_name: str) -> str:
    # Same event across Games despite spelling drift ("50-metre" / "50 metres", "Omnium").
    label = fold(event_name).replace("×", "x")
    label = re.sub(r"metres\b", "metre", label)
    return re.sub(r"\s+", " ", label).strip()


def _noc_for(box: Infobox, colour: str, index: int) -> str | None:
    # Shared medals spell the NOC key both ways: bronzeNOC2 and bronze2NOC.
    if index == 1:
        return box.get(f"{colour}NOC")
    return box.get(f"{colour}NOC{index}") or box.get(f"{colour}{index}NOC")


def _medal_fields(box: Infobox) -> Iterator[tuple[str, int, str]]:
    for colour in _COLOURS:
        for index in range(1, _MAX_SHARED + 1):
            holder = box.get(colour if index == 1 else f"{colour}{index}")
            if holder:
                yield colour, index, holder


def _unawarded(box: Infobox) -> tuple[str, ...]:
    return tuple(
        f"{colour}: {holder}"
        for colour, _, holder in _medal_fields(box)
        if holder.casefold().startswith(_UNAWARDED)
    )


def _medals(box: Infobox) -> tuple[Medal, ...]:
    medals: list[Medal] = []
    for colour, index, holder in _medal_fields(box):
        if holder.casefold().startswith(_UNAWARDED):
            continue
        nation = _NATION_ONLY.match(holder)
        if nation:
            medals.append(Medal(colour, holder, nation.group("code"), True))
        else:
            noc = _noc_for(box, colour, index)
            medals.append(Medal(colour, holder, noc, is_team_field(holder)))
    return tuple(medals) or _place_medals(box)


def _place_medals(box: Infobox) -> tuple[Medal, ...]:
    medals: list[Medal] = []
    for colour, keys in _PLACE_KEYS:
        holder = next((value for key in keys if (value := box.get(key))), None)
        if holder:
            code = _TEAM_CODE.match(holder)
            medals.append(Medal(colour, holder, code.group("code") if code else None, True))
    return tuple(medals)


def parse_results_table(table: str) -> tuple[ResultRow, ...]:
    # "Rank | Athlete | Nation | Mark" tables; a non-numeric rank (DSQ, DNF) becomes a status.
    lines = [line for line in table.splitlines() if " | " in line]
    if not lines:
        return ()
    header = [cell.strip().casefold() for cell in lines[0].split("|")]
    if "athlete" not in header:
        return ()
    rows: list[ResultRow] = []
    for line in lines[1:]:
        cells = dict(zip(header, (cell.strip() for cell in line.split("|")), strict=False))
        rank_cell = cells.get("rank", "")
        rank = int(rank_cell) if rank_cell.isdigit() else None
        marks = [value for key, value in cells.items() if key not in {"rank", "athlete", "nation"}]
        rows.append(
            ResultRow(
                rank=rank,
                status=None if rank is not None else rank_cell or None,
                athlete=cells.get("athlete", ""),
                noc=cells.get("nation") or None,
                mark=marks[0] if marks else None,
            )
        )
    return tuple(rows)


def parse_event(doc: Doc) -> EventDoc | None:
    # The title decides: tennis, team tournaments and a few box-less articles are events too.
    title = _TITLE.match(doc.title)
    if title is None:
        return None
    box = parse_infobox(doc.text) or Infobox(kind="", fields={}, body=doc.text)
    name = title.group("event").strip()
    sport = title.group("sport").strip()
    season = title.group("season")
    medals = _medals(box)
    sections = tuple(split_sections(box.body))
    table = section_text(list(sections), _RESULTS_HEADING) or ""
    return EventDoc(
        doc_id=doc.doc_id,
        sport=sport,
        year=int(title.group("year")),
        season=season,
        name=name,
        gender=gender_of(name),
        numbers=numbers_of(name),
        series_key=f"{fold(sport)}|{season.casefold()}|{canonical_label(name)}",
        competitors=leading_int(box.get("competitors")),
        nations=leading_int(box.get("nations") or box.get("num_teams")),
        venue=box.get("venue") or box.get("venues"),
        dates=box.get("date") or box.get("dates"),
        win_value=box.get("win_value"),
        is_team=box.get("teams") is not None or any(medal.team for medal in medals),
        synthetic=doc.synthetic,
        medals=medals,
        unawarded=_unawarded(box),
        results=parse_results_table(table) if doc.synthetic else (),
        sections=sections,
    )
