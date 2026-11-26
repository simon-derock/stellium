# The trace mirrors what ran: graph steps copy the query log, LLM steps carry tokens.
from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from src.round2.llm import CohereChat, LlmResult
from src.round2.trace import Tracer
from tests.test_round2.graphstub import stub_tracer


class _FakeChat(CohereChat):
    def __init__(self) -> None:
        pass

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str = "command-a-03-2025",
        schema: Mapping[str, Any] | None = None,
        max_tokens: int = 800,
    ) -> LlmResult:
        return LlmResult("{}", {}, 1000, 50, 420, model, "CH_A")


def test_graph_step_matches_its_query_log_entry() -> None:
    tracer = stub_tracer({"games_list": lambda params: [{"games": [1, 2, 3]}]})
    assert tracer.graph("games_list", "games_list", {}) == [{"games": [1, 2, 3]}]
    entry = tracer.tg.log.entries[-1]
    step = tracer.steps[0].to_json()
    assert step["tigergraph"] is True and step["query"] == "games_list"
    assert (step["rows"], step["started_at"], step["ms"]) == (3, entry.started_at, entry.ms)
    assert "input_tokens" not in step


def test_failed_graph_step_is_still_traced() -> None:
    tracer = stub_tracer({})
    with pytest.raises(Exception, match="no query"):
        tracer.graph("events", "events", {"yr": 2024})
    assert tracer.steps[0].note and tracer.steps[0].params == {"yr": 2024}


def test_llm_and_local_steps_and_totals() -> None:
    base = stub_tracer({})
    tracer = Tracer(base.tg, _FakeChat())
    tracer.llm("plan", [{"role": "user", "content": "q"}], model="command-a-03-2025")
    tracer.local("compose", time.perf_counter(), "deterministic")
    steps = [step.to_json() for step in tracer.steps]
    assert steps[0] | {"started_at": ""} == {
        "step": 1,
        "tool": "plan",
        "tigergraph": False,
        "input_tokens": 1000,
        "output_tokens": 50,
        "model": "command-a-03-2025",
        "ms": 420,
        "started_at": "",
    }
    assert steps[1]["step"] == 2 and steps[1]["note"] == "deterministic"
    assert (tracer.input_tokens, tracer.output_tokens, tracer.llm_calls) == (1000, 50, 1)
    assert tracer.cost_usd == pytest.approx((1000 * 2.5 + 50 * 10) / 1e6)
    with pytest.raises(RuntimeError, match="no LLM"):
        base.llm("plan", [], model="m")
