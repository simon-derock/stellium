# The per-question trace, written step by step while the answer is produced (never rebuilt
# afterwards). Graph steps copy the query name, parameters, row count and start time from the
# same query-log entry the client wrote, so every TigerGraph step can be found in the log.
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from src.round2.llm import ChatClient, LlmResult
from src.round2.querylog import utc_stamp
from src.round2.tigergraph import TigerGraph


@dataclass(slots=True)
class Step:
    step: int
    tool: str
    tigergraph: bool
    ms: int
    started_at: str
    query: str | None = None
    params: dict[str, Any] | None = None
    rows: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    model: str | None = None
    note: str | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "step": self.step,
            "tool": self.tool,
            "tigergraph": self.tigergraph,
        }
        if self.tigergraph:
            out |= {"query": self.query, "params": self.params, "rows": self.rows}
        if self.input_tokens is not None:
            out |= {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "model": self.model,
            }
        out["ms"] = self.ms
        out["started_at"] = self.started_at
        if self.note:
            out["note"] = self.note
        return out


@dataclass(slots=True)
class Tracer:
    tg: TigerGraph
    chat: ChatClient | None
    steps: list[Step] = field(default_factory=list)
    cost_usd: float = 0.0
    embed_model: str = ""  # the model that embedded the last query
    wall: Callable[[], datetime] = lambda: datetime.now(UTC)

    def _next(self) -> int:
        return len(self.steps) + 1

    def graph(self, tool: str, query: str, params: Mapping[str, Any]) -> list[Any]:
        before = len(self.tg.log.entries)
        try:
            return self.tg.run_query(query, params)
        finally:
            # The query is the last call logged; a token mint may have been logged before it.
            entry = self.tg.log.entries[-1] if len(self.tg.log.entries) > before else None
            self.steps.append(
                Step(
                    step=self._next(),
                    tool=tool,
                    tigergraph=True,
                    ms=entry.ms if entry else 0,
                    started_at=entry.started_at if entry else utc_stamp(self.wall()),
                    query=query,
                    params=dict(params),
                    rows=entry.rows if entry else None,
                    note=entry.error if entry and entry.error else None,
                )
            )

    def llm(
        self,
        tool: str,
        messages: list[dict[str, str]],
        *,
        model: str,
        schema: Mapping[str, Any] | None = None,
        max_tokens: int = 800,
    ) -> LlmResult:
        if self.chat is None:
            raise RuntimeError("this run has no LLM client")
        started = utc_stamp(self.wall())
        result = self.chat.chat(messages, model=model, schema=schema, max_tokens=max_tokens)
        self.cost_usd += result.cost_usd
        self.steps.append(
            Step(
                step=self._next(),
                tool=tool,
                tigergraph=False,
                ms=result.ms,
                started_at=started,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                model=result.model,
            )
        )
        return result

    def embed(self, tool: str, text: str) -> list[float]:
        # A query embedding for vector search: a model call, so it is counted with its tokens.
        if self.chat is None:
            raise RuntimeError("this run has no LLM client")
        started = utc_stamp(self.wall())
        result = self.chat.embed([text], input_type="search_query")
        self.cost_usd += result.cost_usd
        self.embed_model = result.model
        self.steps.append(
            Step(
                step=self._next(),
                tool=tool,
                tigergraph=False,
                ms=result.ms,
                started_at=started,
                input_tokens=result.input_tokens,
                output_tokens=0,
                model=result.model,
            )
        )
        return [round(x, 5) for x in result.vectors[0]]

    def local(self, tool: str, started: float, note: str | None = None) -> None:
        # In-process work (matching, aggregation, validation): timed, no tokens, no graph.
        self.steps.append(
            Step(
                step=self._next(),
                tool=tool,
                tigergraph=False,
                ms=round((time.perf_counter() - started) * 1000),
                started_at=utc_stamp(self.wall()),
                note=note,
            )
        )

    @property
    def input_tokens(self) -> int:
        return sum(step.input_tokens or 0 for step in self.steps)

    @property
    def output_tokens(self) -> int:
        return sum(step.output_tokens or 0 for step in self.steps)

    @property
    def llm_calls(self) -> int:
        return sum(step.input_tokens is not None for step in self.steps)

    @property
    def graph_queries(self) -> int:
        return sum(step.tigergraph for step in self.steps)
