# One question in, one answer line out: plan (LLM) -> tool (TigerGraph queries + code) ->
# optional composer (LLM, text answers only) -> validated answer with citations and a live trace.
# The same settings and code answer every question; nothing here looks at question ids.
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from src.round2.llm import ChatClient, LlmError, model_from_env
from src.round2.plan import Args, Plan, PlanError
from src.round2.planner import Catalog, load_catalog, plan_question
from src.round2.textual import explain_event, search_text, source_records
from src.round2.tigergraph import TigerGraph, TigerGraphError
from src.round2.tools import NOT_IN_CORPUS, STRUCTURED, Outcome
from src.round2.trace import Tracer

TextTool = Callable[[Tracer, Args, str, str], Outcome]
TEXT_TOOLS: Mapping[str, TextTool] = {
    "explain_event": explain_event,
    "search_text": search_text,
    "source_records": source_records,
}


@dataclass(frozen=True, slots=True)
class Settings:
    planner_model: str
    composer_model: str

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        return cls(model_from_env(env, "planner"), model_from_env(env, "composer"))


class Agent:
    def __init__(self, tg: TigerGraph, chat: ChatClient, settings: Settings) -> None:
        self.tg = tg
        self.chat = chat
        self.settings = settings
        self._catalog: Catalog | None = None

    def catalog(self) -> Catalog:
        # Read once per run (logged under the run's setup tag), not once per question.
        if self._catalog is None:
            self._catalog = load_catalog(Tracer(self.tg, None))
        return self._catalog

    def execute(self, tracer: Tracer, plan: Plan, question: str) -> Outcome:
        if plan.tool in TEXT_TOOLS:
            return TEXT_TOOLS[plan.tool](tracer, plan.args, question, self.settings.composer_model)
        queried = tracer.graph_queries
        outcome = STRUCTURED[plan.tool](tracer, plan.args)
        if outcome is None or tracer.graph_queries == queried:
            # A film without its own article, or a plan that left out the name the tool needs
            # (so the tool could not query the graph): search the article text instead.
            return search_text(tracer, plan.args, question, self.settings.composer_model)
        return outcome

    def answer(self, qid: str, question: str) -> dict[str, Any]:
        catalog = self.catalog()
        started = time.perf_counter()
        tracer = Tracer(self.tg, self.chat)
        with self.tg.tagged(qid):
            try:
                plan = plan_question(tracer, question, catalog, model=self.settings.planner_model)
                outcome = self.execute(tracer, plan, question)
                tool = plan.tool
            except (PlanError, LlmError, TigerGraphError, KeyError, IndexError) as exc:
                # A failed step is reported as an honest non-answer, never a guess.
                outcome = Outcome(
                    NOT_IN_CORPUS, None, (), f"Could not complete: {type(exc).__name__}: {exc}"
                )
                tool = "error"
        latency_ms = round((time.perf_counter() - started) * 1000)
        return {
            "qid": qid,
            "status": outcome.status,
            "answer": outcome.answer,
            "explanation": outcome.explanation,
            "citations": list(outcome.citations),
            "input_tokens": tracer.input_tokens,
            "output_tokens": tracer.output_tokens,
            "latency_ms": latency_ms,
            "trace": [step.to_json() for step in tracer.steps],
            "tool": tool,
            "llm_calls": tracer.llm_calls,
            "tigergraph_queries": tracer.graph_queries,
            "cost_usd": round(tracer.cost_usd, 6),
        }
