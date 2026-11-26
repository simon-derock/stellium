# metrics.json from answer files only, and the README's per-line consistency rules.
from __future__ import annotations

from typing import Any

import pytest

from src.round2.metrics import check_line, summarise


def _line(latency: int, status: str = "answered", llm: int = 1, graph: int = 1) -> dict[str, Any]:
    trace: list[dict[str, Any]] = []
    for _ in range(llm):
        trace.append(
            {
                "tool": "plan",
                "tigergraph": False,
                "input_tokens": 1000,
                "output_tokens": 50,
                "model": "command-a-03-2025",
                "ms": 100,
            }
        )
    for _ in range(graph):
        trace.append(
            {
                "tool": "medals",
                "tigergraph": True,
                "query": "medals",
                "params": {},
                "rows": 3,
                "ms": 5,
            }
        )
    for number, step in enumerate(trace, start=1):
        step["step"] = number
    return {
        "qid": "q",
        "status": status,
        "answer": "x",
        "explanation": "e",
        "citations": [],
        "input_tokens": 1000 * llm,
        "output_tokens": 50 * llm,
        "latency_ms": latency,
        "trace": trace,
    }


def test_summary_numbers_come_from_the_lines() -> None:
    lines = [_line(1000), _line(2000, "not_in_corpus", llm=2, graph=0), _line(3000)]
    metrics = summarise(lines, accuracy_pct=None, accuracy_method=None)
    assert metrics["questions"] == 3 and metrics["accuracy_pct"] is None
    assert "accuracy_method" not in metrics
    assert metrics["not_in_corpus_answers"] == 1
    assert metrics["input_tokens_total"] == 4000 and metrics["output_tokens_total"] == 200
    assert metrics["tokens_per_question_avg"] == pytest.approx(1400.0)
    assert (metrics["latency_ms_p50"], metrics["latency_ms_p95"]) == (2000, 3000)
    assert metrics["llm_calls_per_question_avg"] == pytest.approx(1.33)
    assert metrics["tigergraph_queries_per_question_avg"] == pytest.approx(0.67)
    assert metrics["answers_with_tigergraph_step"] == 2
    assert metrics["total_run_time_s"] == 6.0
    assert metrics["cost_usd_total"] == pytest.approx(4 * (1000 * 2.5 + 50 * 10) / 1e6, abs=1e-4)
    with pytest.raises(ValueError):
        summarise([], accuracy_pct=None, accuracy_method=None)


def test_line_checks() -> None:
    assert check_line(_line(500)) == []
    broken = _line(50)
    broken["input_tokens"] = 1
    broken["trace"][1].pop("rows")
    problems = check_line(broken)
    assert "input tokens do not add up" in problems
    assert any("lacks query" in problem for problem in problems)
    assert "step times exceed latency" in problems
