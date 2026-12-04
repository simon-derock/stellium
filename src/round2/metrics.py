# metrics.json, computed from the answer files alone so the organisers' recomputation from the
# same files gives the same numbers: tokens and calls from trace steps, cost from each LLM
# step's model and tokens at list price, run time as the sum of per-question latency.
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.round2.llm import cost_usd


def read_answers(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _percentile(values: Sequence[int], share: float) -> int:
    # Nearest-rank percentile, the definition with no interpolation choices to disagree on.
    ordered = sorted(values)
    rank = max(1, math.ceil(share * len(ordered)))
    return ordered[rank - 1]


def models_used(lines: Sequence[Mapping[str, Any]]) -> tuple[set[str], set[str]]:
    # The chat and embedding models named in the trace steps, so reports state what actually ran
    # rather than what was configured.
    chat: set[str] = set()
    embed: set[str] = set()
    for line in lines:
        for step in line.get("trace", []):
            if step.get("model"):
                (embed if "embed" in str(step["model"]) else chat).add(str(step["model"]))
    return chat, embed


def summarise(
    lines: Sequence[Mapping[str, Any]],
    *,
    accuracy_pct: float | None,
    accuracy_method: str | None,
) -> dict[str, Any]:
    count = len(lines)
    if not count:
        raise ValueError("no answers to summarise")
    latencies = [int(line["latency_ms"]) for line in lines]
    steps = [line["trace"] for line in lines]
    llm_steps = [[s for s in trace if s.get("input_tokens") is not None] for trace in steps]
    graph_steps = [[s for s in trace if s.get("tigergraph")] for trace in steps]
    input_total = sum(int(line["input_tokens"]) for line in lines)
    output_total = sum(int(line["output_tokens"]) for line in lines)
    cost = sum(
        cost_usd(str(step.get("model")), int(step["input_tokens"]), int(step["output_tokens"]))
        for trace in llm_steps
        for step in trace
    )
    out: dict[str, Any] = {
        "questions": count,
        "accuracy_pct": accuracy_pct,
    }
    if accuracy_method is not None:
        out["accuracy_method"] = accuracy_method
    out |= {
        "not_in_corpus_answers": sum(line["status"] == "not_in_corpus" for line in lines),
        "partial_answers": sum(line["status"] == "partial" for line in lines),
        "input_tokens_total": input_total,
        "output_tokens_total": output_total,
        "tokens_per_question_avg": round((input_total + output_total) / count, 1),
        "latency_ms_avg": round(sum(latencies) / count, 1),
        "latency_ms_p50": _percentile(latencies, 0.5),
        "latency_ms_p95": _percentile(latencies, 0.95),
        "llm_calls_per_question_avg": round(sum(map(len, llm_steps)) / count, 2),
        "tigergraph_queries_per_question_avg": round(sum(map(len, graph_steps)) / count, 2),
        "trace_steps_per_question_avg": round(sum(map(len, steps)) / count, 2),
        "answers_with_tigergraph_step": sum(bool(trace) for trace in graph_steps),
        "total_run_time_s": round(sum(latencies) / 1000, 1),
        "cost_usd_total": round(cost, 4),
    }
    return out


def check_line(line: Mapping[str, Any]) -> list[str]:
    # The README's consistency rules for one answer line.
    problems = []
    trace = line.get("trace") or []
    llm = [step for step in trace if step.get("input_tokens") is not None]
    if sum(int(step["input_tokens"]) for step in llm) != line.get("input_tokens"):
        problems.append("input tokens do not add up")
    if sum(int(step["output_tokens"]) for step in llm) != line.get("output_tokens"):
        problems.append("output tokens do not add up")
    if [step.get("step") for step in trace] != list(range(1, len(trace) + 1)):
        problems.append("steps are not numbered 1..n")
    for step in trace:
        if step.get("tigergraph") and not all(key in step for key in ("query", "params", "rows")):
            problems.append(f"step {step.get('step')} lacks query, params or rows")
    if sum(int(step.get("ms", 0)) for step in trace) > int(line.get("latency_ms", 0)) + 50:
        problems.append("step times exceed latency")
    for key in ("qid", "status", "answer", "explanation", "citations", "latency_ms", "trace"):
        if key not in line:
            problems.append(f"missing {key}")
    return problems
