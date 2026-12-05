# Name and label folding shared by the parsers and the graph linker. Folding is applied to
# corpus values and to entity names the planner extracts, never to the raw question text.
from __future__ import annotations

import re
import unicodedata

_DASHES = re.compile("[‐-―−-]")
_SPACES = re.compile(r"\s+")
_APOSTROPHES = re.compile("[‘’ʼ`]")
# Explicit separators between team members in flattened infobox fields.
_MEMBER_SEPARATORS = re.compile(r",|;|&|/| and ")
# "Sui Wenjingand Han Cong": the space before "and" was lost when the field was flattened.
_GLUED_AND = re.compile(r"(?<=[a-z])and (?=[A-Z])")
# A personal name rarely has more than four words ("Kirsten van der Kolk"); a crew joined by
# spaces alone ("Viktor Ahn Semion Elistratov Vladimir Grigorev") has more.
_MAX_NAME_WORDS = 4
_TERM = re.compile(r"[a-z0-9]+")
# Every LA 2028 article opens its body with the same synthetic-document notice; it carries no
# facts, so sections are stored without it.
NOTICE = re.compile(r"\[Synthetic document:[^\]]*\]\s*")
# Words too common to tell sections apart; every other word indexes a section for BM25.
_COMMON = frozenset(
    "a an the of in on at to for and or but not was were is are be been being by from with as "
    "that this these those it its he she they his her their had has have also after before into "
    "than then there which who whom what when where why how did does do".split()
)


def fold(text: str) -> str:
    # Accent-, case- and dash-insensitive form: "Áron Szilágyi" == "aron szilagyi".
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    plain = _APOSTROPHES.sub("'", plain)
    plain = _DASHES.sub(" ", plain).casefold()
    return _SPACES.sub(" ", plain).strip()


def index_terms(text: str) -> list[str]:
    # BM25 terms: folded words of two or more characters, common words left out. The graph's
    # term index and the text search both use this, so "Szilágyi" finds "szilagyi".
    return [word for word in _TERM.findall(fold(text)) if len(word) > 1 and word not in _COMMON]


def _boundaries(token: str) -> list[int]:
    # Positions where a lower-case letter is directly followed by an upper-case one: where two
    # names were run together when a team field was flattened ("BilesGabby", "SinkovićValent").
    return [
        index
        for index in range(1, len(token))
        if token[index - 1].islower() and token[index].isupper()
    ]


def split_team_names(raw: str) -> list[str]:
    # Split a flattened multi-athlete field. A run-together cut is kept only when both sides
    # read as a full name (contain a space), so "Romario McKenley" stays whole.
    pieces = [raw.strip()]
    while True:
        changed = False
        out: list[str] = []
        for piece in pieces:
            cut = _first_valid_cut(piece)
            if cut is None:
                out.append(piece)
            else:
                out.extend([piece[:cut].strip(), piece[cut:].strip()])
                changed = True
        pieces = out
        if not changed:
            return [piece for piece in pieces if piece]


def _first_valid_cut(name: str) -> int | None:
    # Within one space-separated token the junction is its last lower-to-upper boundary:
    # surname prefixes put capitals early ("McKenleyJohn" joins "McKenley" and "John").
    offset = 0
    for token in name.split(" "):
        boundaries = _boundaries(token)
        if boundaries:
            cut = offset + boundaries[-1]
            if " " in name[:cut].strip() and " " in name[cut:].strip():
                return cut
        offset += len(token) + 1
    return None


def is_team_field(raw: str) -> bool:
    # True when a medal field names several athletes (or a nation-prefixed squad). Athlete
    # careers count only single-athlete fields, the policy the public answer key follows.
    value = raw.strip()
    if not value:
        return False
    if _MEMBER_SEPARATORS.search(value) or len(split_team_names(value)) > 1:
        return True
    # A glued "and" counts only after a full name, so "Ferdinand Smith" is one person.
    if any(" " in value[: match.start()] for match in _GLUED_AND.finditer(value)):
        return True
    words = value.split()
    if len(words) > _MAX_NAME_WORDS:
        return True
    # "CANPatrick Chan": an upper-case NOC code glued to the first member's name.
    head = words[0]
    return len(head) > 4 and head[:3].isupper() and head[3].isupper() and head[4].islower()
