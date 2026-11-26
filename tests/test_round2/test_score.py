# Public scorer: fact flattening, extras cost, status rules and prose handling.
from __future__ import annotations

import pytest

from src.round2.score import fact_f1, facts_of, score_question, term_recall


def _gold(
    answer: object, status: str = "answered", docs: tuple[str, ...] = ("D1",)
) -> dict[str, object]:
    return {
        "qid": "q",
        "question": "?",
        "status": status,
        "answer": answer,
        "gold_doc_ids": list(docs),
    }


def test_rows_are_single_facts_and_extras_cost() -> None:
    gold = [{"year": 2012, "gold": "Yi Siling"}, {"year": 2016, "gold": "Virginia Thrasher"}]
    assert fact_f1(facts_of(gold), facts_of(gold)) == 1.0
    half = [{"year": 2012, "gold": "Yi Siling"}, {"year": 2016, "gold": "Someone Else"}]
    assert fact_f1(facts_of(gold), facts_of(half)) == pytest.approx(0.5)
    extra = gold + [{"year": 2020, "gold": "Wrong"}]
    assert fact_f1(facts_of(gold), facts_of(extra)) == pytest.approx(0.8)


def test_object_values_ignore_key_names_and_fold_names() -> None:
    assert (
        fact_f1(facts_of({"noc": "JPN", "golds": 8}), facts_of({"noc": "JPN", "medals": 8})) == 1.0
    )
    assert facts_of("Áron Szilágyi") == [frozenset({"aron szilagyi"})]


def test_not_in_corpus_scores_on_status_and_refusals_score_zero() -> None:
    nic = _gold(None, "not_in_corpus", ())
    assert (
        score_question(nic, {"status": "not_in_corpus", "answer": None, "citations": []}).score == 1
    )
    assert score_question(nic, {"status": "answered", "answer": "x", "citations": []}).score == 0
    answerable = _gold("Ron Howard")
    refused = score_question(answerable, {"status": "not_in_corpus", "answer": "Ron Howard"})
    assert refused.score == 0


def test_short_and_prose_answers() -> None:
    assert (
        score_question(
            _gold("Ron Howard"), {"status": "answered", "answer": "It was Ron Howard."}
        ).score
        == 1
    )
    assert (
        term_recall("Sipho Asante-Mensah, effective 22:15 PDT", "Sipho Asante-Mensah at 22:15")
        == 1.0
    )
    structured = _gold({"planned": "Long Beach Arena", "actual": "Carson Velodrome"})
    line = {
        "status": "answered",
        "answer": "Planned at Long Beach Arena; held at Carson Velodrome.",
    }
    assert score_question(structured, line).score == 1.0


def test_judge_is_used_for_prose_and_citations_are_measured() -> None:
    gold = _gold("No. The signed decision superseded the provisional board.", docs=("A", "B"))
    line = {"status": "answered", "answer": "No.", "citations": ["A", "C"]}
    scored = score_question(gold, line, judge=lambda question, reference, candidate: 0.4)
    assert (scored.score, scored.method) == (0.4, "judge")
    assert (scored.citation_precision, scored.citation_recall) == (0.5, 0.5)
