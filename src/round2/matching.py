# Matching an event name the planner extracted against event names in the graph. Gender and
# every number must agree exactly ("+100 kg" is not "100 kg", "4 × 100" is not "4 × 400"), so a
# near miss becomes "no such event" instead of a wrong answer. Wording is matched loosely:
# units are normalised and either name may carry extra words ("mountain bike").
from __future__ import annotations

import re
from collections.abc import Iterable

from src.round2.events import gender_of
from src.round2.text import fold

_UNITS = {
    "m": "metre",
    "metres": "metre",
    "meter": "metre",
    "meters": "metre",
    "metre": "metre",
    "km": "kilometre",
    "kilometres": "kilometre",
    "kilometers": "kilometre",
    "kilometer": "kilometre",
    "kilograms": "kg",
    "kilogram": "kg",
}
_GENDER_WORDS = frozenset(
    {"men", "man", "mens", "women", "woman", "womens", "ladies", "mixed", "boys", "girls"}
)
_STOPWORDS = frozenset({"the", "of", "at", "in", "event", "olympic", "olympics", "s", "a"})
_NUMBER = re.compile(r"[+]?\d+(?:\.\d+)?")
_GLUED = re.compile(r"(?<=\d)(?=[a-z])|(?<=[a-z])(?=\d)")
_WORD = re.compile(r"[a-z]+")
# A loose match must share at least this share of the union of words.
_MIN_JACCARD = 0.5


def numbers_in(name: str) -> tuple[str, ...]:
    folded = re.sub(r"(?<=\d),(?=\d{3})", "", fold(name))
    return tuple(sorted(_NUMBER.findall(folded)))


def words_in(name: str) -> frozenset[str]:
    folded = _GLUED.sub(" ", fold(name).replace("×", " x "))
    folded = _NUMBER.sub(" ", folded)
    words = set()
    for word in _WORD.findall(folded):
        word = _UNITS.get(word, word)
        if word in _GENDER_WORDS or word in _STOPWORDS or word == "x":
            continue
        words.add(word)
    return frozenset(words)


def match_score(
    query: str, candidate: str, gender: str | None = None, sport: str | None = None
) -> float | None:
    # None when the two cannot be the same event; otherwise word overlap in (0, 1]. The sport's
    # own words are ignored on both sides: "men's triathlon" is the triathlon event "Men's".
    wanted_gender = gender or gender_of(query)
    if wanted_gender and gender_of(candidate) != wanted_gender:
        return None
    if numbers_in(query) != numbers_in(candidate):
        return None
    ignored = words_in(sport) if sport else frozenset()
    wanted, offered = words_in(query) - ignored, words_in(candidate) - ignored
    if not wanted and not offered:
        return 1.0
    shared = len(wanted & offered)
    if not shared:
        return None
    jaccard = shared / len(wanted | offered)
    contained = wanted <= offered or offered <= wanted
    if not contained and jaccard < _MIN_JACCARD:
        return None
    # Containment ranks above partial overlap; exact word sets rank highest.
    return jaccard + (1.0 if contained else 0.0)


def best_matches(
    query: str,
    candidates: Iterable[tuple[str, str]],
    gender: str | None = None,
    sport: str | None = None,
) -> list[tuple[str, str, float]]:
    # (id, name) pairs scoring as well as the best one; ties are kept for the caller to group.
    scored = [
        (candidate_id, name, score)
        for candidate_id, name in candidates
        if (score := match_score(query, name, gender, sport)) is not None
    ]
    if not scored:
        return []
    top = max(score for _, _, score in scored)
    return sorted(item for item in scored if item[2] == top)
