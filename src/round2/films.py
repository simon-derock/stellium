# Film articles to typed records: title, directors, release year and money fields kept as
# ranges with their currency ("$56–63 million" -> 56e6..63e6 USD), so comparisons between a
# budget and a gross are made only when both sides are in the same currency.
from __future__ import annotations

import re
from dataclasses import dataclass

from src.round2.corpus import Doc
from src.round2.infobox import parse_infobox
from src.round2.text import split_team_names

_TITLE_SUFFIX = re.compile(r"\s*\((?:\d{4} )?(?:[a-z ]+ )?film\)$")
_YEAR = re.compile(r"\b(18[89]\d|19\d\d|20\d\d)\b")
_CURRENCIES = (("US$", "USD"), ("$", "USD"), ("£", "GBP"), ("€", "EUR"), ("₹", "INR"))
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "lakh": 1e5, "crore": 1e7}
# Lakh and crore are Indian units, so an amount in them is in rupees even without the sign.
_RUPEE_SCALES = frozenset({"lakh", "crore"})
_AMOUNT = re.compile(
    r"(?P<cur>US\$|\$|£|€|₹)?\s*(?P<low>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*[–-]\s*(?P<high>\d[\d,]*(?:\.\d+)?))?"
    r"\s*(?P<scale>thousand|million|billion|lakh|crore)?",
    re.IGNORECASE,
)
_DIRECTOR_SEPARATORS = re.compile(r",|;| and |&")
# Infobox credits kept as text on the Film vertex, so a text search that lands on a film's
# article can read who wrote, scored, shot or starred in it (section text has no infobox).
_CREDITS = (
    ("director", "Directed by"),
    ("writer", "Written by"),
    ("screenplay", "Screenplay by"),
    ("story", "Story by"),
    ("based_on", "Based on"),
    ("producer", "Produced by"),
    ("starring", "Starring"),
    ("narrator", "Narrated by"),
    ("music", "Music by"),
    ("cinematography", "Cinematography"),
    ("editing", "Edited by"),
    ("studio", "Studio"),
    ("production_companies", "Production companies"),
    ("distributor", "Distributed by"),
    ("released", "Released"),
    ("runtime", "Running time"),
    ("country", "Country"),
    ("language", "Language"),
)


@dataclass(frozen=True, slots=True)
class Money:
    low: float
    high: float
    currency: str | None
    raw: str


@dataclass(frozen=True, slots=True)
class Film:
    doc_id: str
    title: str
    directors: tuple[str, ...]
    year: int | None
    budget: Money | None
    gross: Money | None
    credits: str = ""


def film_credits(fields: dict[str, str]) -> str:
    # "Directed by: Harold Ramis. Music by: George Fenton. ..." in the infobox's own wording.
    lines = []
    for key, label in _CREDITS:
        value = " ".join(fields.get(key, "").replace("*", " ").split())
        if value:
            lines.append(f"{label}: {value}.")
    return " ".join(lines)


def parse_money(raw: str | None) -> Money | None:
    # The first amount in the field wins; trailing notes ("This is the cumulative ...") and
    # missing spaces before the unit ("$482.3million") are tolerated.
    if not raw:
        return None
    match = _AMOUNT.search(raw)
    if match is None:
        return None
    unit = (match.group("scale") or "").casefold()
    scale = _SCALES.get(unit, 1.0)
    low = float(match.group("low").replace(",", "")) * scale
    high_raw = match.group("high")
    high = float(high_raw.replace(",", "")) * scale if high_raw else low
    symbol = match.group("cur")
    currency = next((code for sign, code in _CURRENCIES if symbol == sign), None)
    if currency is None and unit in _RUPEE_SCALES:
        currency = "INR"
    return Money(low=low, high=max(low, high), currency=currency, raw=raw.strip())


def film_title(doc_title: str) -> str:
    # "Splash (film)" / "How the Grinch Stole Christmas (2000 film)" -> the film's own name.
    return _TITLE_SUFFIX.sub("", doc_title).strip()


def split_directors(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    names: list[str] = []
    for part in _DIRECTOR_SEPARATORS.split(raw.lstrip("* ")):
        names.extend(split_team_names(part.strip(" *")))
    return tuple(name for name in names if name)


def parse_film(doc: Doc) -> Film | None:
    box = parse_infobox(doc.text)
    if box is None or box.kind != "film":
        return None
    released = _YEAR.search(box.get("released") or box.get("release_date") or "")
    return Film(
        doc_id=doc.doc_id,
        title=box.get("name") or film_title(doc.title),
        directors=split_directors(box.get("director")),
        year=int(released.group(1)) if released else None,
        budget=parse_money(box.get("budget")),
        gross=parse_money(box.get("gross")),
        credits=film_credits(box.fields),
    )
