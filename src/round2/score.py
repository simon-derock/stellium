# Public-set scorer: fact by fact with partial credit, in the spirit of the organisers' key.
# Structured answers are flattened into facts (a list row is one fact made of all its values; a
# scalar or an object's value is one fact); a question scores the F1 of matched facts, so missing
# items and wrong extra items both cost. not_in_corpus questions score on status alone.
# Free-text answers go to an LLM judge when one is given, otherwise to key-term recall.
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.round2.text import fold

_NUMBER = re.compile(r"\d+(?:[.:]\d+)?")
_NAME = re.compile(r"\b[A-ZÀ-Ý][\w'’-]+(?:\s+[A-ZÀ-Ý][\w'’-]+)*")
_STOP_NAMES = frozenset(
    {"no", "yes", "the", "it", "he", "she", "they", "both", "only", "pdt", "utc"}
)

Fact = frozenset[str]
Judge = Callable[[str, str, str], float]


def _atom(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).casefold()
    if isinstance(value, int | float):
        return f"{value:g}"
    return fold(str(value))


def facts_of(value: Any) -> list[Fact]:
    if value is None:
        return []
    if isinstance(value, list):
        out: list[Fact] = []
        for item in value:
            if isinstance(item, Mapping):
                leaves = frozenset(atom for leaf in item.values() for atom in _atoms(leaf))
                out.append(leaves)
            else:
                out += facts_of(item)
        return out
    if isinstance(value, Mapping):
        out = []
        for item in value.values():
            out += facts_of(item)
        return out
    return [frozenset({_atom(value)})]


def _atoms(value: Any) -> Iterable[str]:
    if isinstance(value, list):
        for item in value:
            yield from _atoms(item)
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _atoms(item)
    elif value is not None:
        yield _atom(value)


def fact_f1(gold: list[Fact], got: list[Fact]) -> float:
    if not gold:
        return 1.0 if not got else 0.0
    remaining = list(got)
    matched = 0
    for fact in gold:
        hit = next((item for item in remaining if fact <= item), None)
        if hit is not None:
            matched += 1
            remaining.remove(hit)
    if matched == 0:
        return 0.0
    precision = matched / len(got)
    recall = matched / len(gold)
    return 2 * precision * recall / (precision + recall)


def key_terms(text: str) -> set[str]:
    numbers = set(_NUMBER.findall(text))
    names = {fold(name) for name in _NAME.findall(text) if fold(name) not in _STOP_NAMES}
    return numbers | names


def term_recall(gold: str, got: str) -> float:
    wanted = key_terms(gold)
    if not wanted:
        return 1.0 if fold(gold) in fold(got) else 0.0
    folded = fold(got)
    return sum(term in folded for term in wanted) / len(wanted)


def _is_prose(expected: Any) -> bool:
    # A sentence anywhere in the expected answer means facts cannot be matched as atoms.
    if isinstance(expected, str):
        return not _NUMBER.fullmatch(expected.strip())
    return any(isinstance(atom, str) and len(atom.split()) > 4 for atom in _raw_atoms(expected))


def _raw_atoms(value: Any) -> Iterable[Any]:
    if isinstance(value, list):
        for item in value:
            yield from _raw_atoms(item)
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _raw_atoms(item)
    else:
        yield value


def _text_of(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class QuestionScore:
    qid: str
    score: float
    status_ok: bool
    method: str
    citation_precision: float
    citation_recall: float


def score_question(
    gold: Mapping[str, Any], line: Mapping[str, Any], judge: Judge | None = None
) -> QuestionScore:
    qid = str(gold["qid"])
    status_ok = line.get("status") == gold["status"]
    cited = set(line.get("citations") or [])
    wanted = set(gold.get("gold_doc_ids") or [])
    precision = len(cited & wanted) / len(cited) if cited else float(not wanted)
    recall = len(cited & wanted) / len(wanted) if wanted else 1.0
    expected, answer = gold.get("answer"), line.get("answer")
    if gold["status"] == "not_in_corpus":
        score, method = float(status_ok), "status"
    elif _is_prose(expected):
        got = _text_of(answer) if answer is not None else ""
        if judge is not None and got:
            score, method = judge(str(gold["question"]), _text_of(expected), got), "judge"
        else:
            reference = _text_of(expected)
            short = len(reference.split()) <= 4
            score = float(fold(reference) in fold(got)) if short else term_recall(reference, got)
            method = "contains" if short else "key_terms"
    elif isinstance(answer, str) and not isinstance(expected, str):
        # A prose answer to a structured key: each expected value must appear in the prose.
        atoms = [atom for atom in _atoms(expected)]
        folded = fold(answer)
        score = sum(atom in folded for atom in atoms) / len(atoms) if atoms else 0.0
        method = "contains"
    else:
        score, method = fact_f1(facts_of(expected), facts_of(answer)), "facts"
    if gold["status"] != "not_in_corpus" and line.get("status") == "not_in_corpus":
        score = 0.0
    return QuestionScore(qid, round(score, 4), status_ok, method, precision, recall)


def score_run(
    gold_rows: Iterable[Mapping[str, Any]],
    lines: Iterable[Mapping[str, Any]],
    judge: Judge | None = None,
) -> list[QuestionScore]:
    by_qid = {str(line["qid"]): line for line in lines}
    return [
        score_question(gold, by_qid.get(str(gold["qid"]), {"status": "missing"}), judge)
        for gold in gold_rows
    ]


def accuracy_method(judge_model: str | None) -> str:
    graded = (
        f"graded by an LLM judge ({judge_model}) against the published answer"
        if judge_model
        else "scored by recall of the published answer's key terms"
    )
    return (
        "Fact-level F1 against the published answers: structured answers are flattened into "
        "facts (each list row is one fact of all its values), so missing and extra items both "
        f"cost; not_in_corpus questions score on status; free-text answers are {graded}; a "
        "not_in_corpus reply to an answerable question scores 0. Mean over the 50 public questions."
    )


_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "facts_in_reference": {"type": "integer"},
        "facts_matched": {"type": "integer"},
        "wrong_facts": {"type": "integer"},
    },
    "required": ["facts_in_reference", "facts_matched", "wrong_facts"],
}
_JUDGE_RULES = """You grade a candidate answer against a reference answer for the same question.
Split the reference into its separate facts (names, numbers, dates, yes/no verdicts, reasons).
Count how many of those facts the candidate states correctly (same meaning; wording may differ),
and how many facts the candidate states that contradict the reference. Extra correct detail is
not wrong. Return JSON counts only."""


# Judge grades, cached by question, reference and answer text, so every report grades the same
# answer the same way (a judge call can vary between calls). One file per judge model.
JUDGE_CACHE = Path("scratch/judge_cache.json")  # grades by command-a-03-2025, the first judge


def cache_path_for(judge_model: str) -> Path:
    if judge_model == "command-a-03-2025":
        return JUDGE_CACHE
    return JUDGE_CACHE.with_name(f"judge_cache.{judge_model}.json")


def cached_judge(judge: Judge | None, cache: dict[str, float]) -> Judge | None:
    if judge is None:
        return None

    def grade(question: str, reference: str, candidate: str) -> float:
        text = "\x1f".join((question, reference, candidate)).encode()
        key = hashlib.sha1(text, usedforsecurity=False).hexdigest()
        if key not in cache:
            cache[key] = judge(question, reference, candidate)
        return cache[key]

    return grade


def llm_judge(chat: Any, model: str) -> Judge:
    def judge(question: str, reference: str, candidate: str) -> float:
        result = chat.chat(
            [
                {"role": "system", "content": _JUDGE_RULES},
                {
                    "role": "user",
                    "content": f"Question: {question}\nReference: {reference}\n"
                    f"Candidate: {candidate}",
                },
            ],
            model=model,
            schema=_JUDGE_SCHEMA,
            max_tokens=100,
        )
        data = result.data if isinstance(result.data, Mapping) else {}
        total = max(1, int(data.get("facts_in_reference") or 1))
        matched = min(total, max(0, int(data.get("facts_matched") or 0)))
        wrong = max(0, int(data.get("wrong_facts") or 0))
        recall = matched / total
        precision = matched / (matched + wrong) if matched + wrong else 0.0
        return 0.0 if not matched else 2 * precision * recall / (precision + recall)

    return judge
