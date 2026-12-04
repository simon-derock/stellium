# The two non-agentic baselines of the three-pipeline comparison. Both use the agent's LLM (the
# composer model), embeddings, answer prompt and answer validation, so the only difference
# between the three pipelines is how evidence is gathered:
#   rag       the question's embedding -> the k nearest sections in TigerGraph's HNSW vector
#             index -> one answer call. No graph traversal.
#   graphrag  the same seed sections -> a fixed one-hop expansion of every seed document in the
#             graph (event infobox facts, medals and results; LA 2028 source records linked to
#             the event or record; film credits; officeholder handovers) -> one answer call.
#             No planner, no tool choice, no second step: the expansion is the same for every
#             question.
# The agent (agent.py) instead plans one tool per question and lets code count and compare.
#   python -m src.round2.baselines rag|graphrag questions.jsonl answers.jsonl
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.round2.clients import open_chat
from src.round2.llm import ChatClient, LlmError, model_from_env
from src.round2.querylog import QueryLog
from src.round2.run import log_path_for, read_questions
from src.round2.text import fold
from src.round2.textual import (
    _EVIDENCE_CHARS,
    Evidence,
    _authority,
    _facts_evidence,
    _film_credits,
    _record_evidence,
    compose,
    court_notes,
    share_budget,
    within_budget,
)
from src.round2.tigergraph import TgSettings, TigerGraph, TigerGraphError
from src.round2.tools import NOT_IN_CORPUS, Outcome, event_rows, nothing
from src.round2.trace import Tracer

K = 8  # sections retrieved by vector search, as in the agent's semantic fallback
_GRAPH_CHARS = 6_000  # graph facts and records; the seed sections share what is left
_TOTAL_CHARS = _EVIDENCE_CHARS + 3_000  # the agent's budget for an evidence pack
_MAX_OFFICEHOLDERS = 2


def seeds(tracer: Tracer, question: str) -> list[Evidence]:
    # Plain top-k dense retrieval: no distance cut-off, no keyword search, no reranking.
    vector = tracer.embed("embed_query", question)
    printed = tracer.graph("similar_sections", "similar_sections", {"query_vector": vector, "k": K})
    return [
        Evidence(
            str(row["doc_id"]),
            f"{row['title']} – {row['heading'] or 'Introduction'}",
            str(row["body"]).strip(),
            str(row["kind"]),
        )
        for row in printed[0]["passages"]
        if str(row["body"]).strip()
    ]


def rag(tracer: Tracer, question: str, model: str) -> Outcome:
    found = seeds(tracer, question)
    if not found:
        return nothing("Vector search returned no sections.")
    return compose(
        tracer,
        question,
        share_budget(found, [], _EVIDENCE_CHARS),
        model=model,
        sources=any(item.kind == "record" for item in found),
        gathered=f"RAG: the {len(found)} sections nearest the question by embedding "
        "(TigerGraph HNSW vector index).",
    )


def _ordered(found: Sequence[Evidence], kind: str) -> list[str]:
    return list(dict.fromkeys(item.doc_id for item in found if item.kind == kind))


def _handovers(tracer: Tracer, found: Sequence[Evidence]) -> list[Evidence]:
    # Officeholder pages one hop out: who preceded and succeeded the person the page is about.
    titles = list(
        dict.fromkeys(item.label.split(" – ")[0] for item in found if item.kind == "officeholder")
    )
    out: list[Evidence] = []
    for title in titles[:_MAX_OFFICEHOLDERS]:
        printed = tracer.graph("lookup_person", "lookup", {"needle": fold(title), "k": 5})
        people = [row for row in printed[0]["people"] if fold(str(row["name"])) == fold(title)]
        if not people:
            continue
        person = {"id": str(people[0]["id"]), "type": "Person"}
        rows = tracer.graph("succession", "succession", {"person": person, "hops": 2})[0][
            "handovers"
        ]
        lines = sorted(
            {
                f"{row['predecessor']} was succeeded by {row['successor']} as {row['office']}"
                for row in rows
            }
        )
        if lines:
            doc = str(people[0].get("doc_id") or str(rows[0]["term_id"]).split("#")[0])
            out.append(Evidence(doc, f"{title} – office handovers (graph)", ". ".join(lines)))
    return out


def graphrag(tracer: Tracer, question: str, model: str) -> Outcome:
    found = seeds(tracer, question)
    if not found:
        return nothing("Vector search returned no sections.")
    facts: list[Evidence] = []
    records: list[Mapping[str, Any]] = []
    steps = []
    event_ids = _ordered(found, "event")
    synthetic: list[str] = []
    events = {}
    if event_ids:
        printed = tracer.graph("event_detail", "event_detail", {"event_ids": event_ids})
        events = {row.event_id: row for row in event_rows(printed[0]["events"])}
        facts += _facts_evidence(events, printed[1]["medals"], printed[2]["results"])
        synthetic = [event_id for event_id, row in events.items() if row.synthetic]
        steps.append(f"infobox facts of {len(events)} events")
    record_ids = _ordered(found, "record")
    if synthetic or record_ids:
        params = {"event_ids": synthetic, "athlete_ids": [], "record_ids": record_ids}
        pack = tracer.graph("evidence_pack", "evidence_pack", params)
        linked = {r.event_id: r for r in event_rows(pack[0]["events"]) if r.event_id not in events}
        facts += _facts_evidence(linked, pack[1]["medals"], pack[2]["results"])
        records = list(pack[4]["records"])
        steps.append(f"{len(records)} linked LA 2028 source records")
    credits = _film_credits(tracer, found)
    if credits:
        steps.append(f"credits of {len(credits)} films")
    handovers = _handovers(tracer, found)
    if handovers:
        steps.append(f"office handovers of {len(handovers)} officeholders")
    weighed = sorted(_record_evidence(records), key=lambda pair: (-_authority(pair[1]), pair[0]))
    graph_part = within_budget(facts + credits + handovers + [e for _, e in weighed], _GRAPH_CHARS)
    used = sum(len(item.render()) for item in graph_part)
    evidence = graph_part + share_budget(found, [], _TOTAL_CHARS - used)
    chosen = {item.doc_id for item in evidence}
    notes = court_notes([vertex for vertex in records if str(vertex["v_id"]) in chosen])
    summary = (
        f"GraphRAG: the {len(found)} sections nearest the question by embedding (TigerGraph "
        "HNSW), expanded one hop in the graph"
        + (f" ({'; '.join(steps)})" if steps else " (nothing linked)")
        + "."
    )
    return compose(
        tracer,
        question,
        evidence,
        model=model,
        sources=bool(records),
        gathered=summary,
        notes=notes,
    )


PIPELINES: Mapping[str, Callable[[Tracer, str, str], Outcome]] = {
    "rag": rag,
    "graphrag": graphrag,
}


class Baseline:
    # Same answer-line format as the agent, so one scorer and one metrics script cover all three.
    def __init__(self, name: str, tg: TigerGraph, chat: ChatClient, model: str) -> None:
        self.name = name
        self.pipeline = PIPELINES[name]
        self.tg = tg
        self.chat = chat
        self.model = model

    def answer(self, qid: str, question: str) -> dict[str, Any]:
        started = time.perf_counter()
        tracer = Tracer(self.tg, self.chat)
        with self.tg.tagged(qid):
            try:
                outcome = self.pipeline(tracer, question, self.model)
            except (LlmError, TigerGraphError, KeyError, IndexError) as exc:
                outcome = Outcome(
                    NOT_IN_CORPUS, None, (), f"Could not complete: {type(exc).__name__}: {exc}"
                )
        return {
            "qid": qid,
            "status": outcome.status,
            "answer": outcome.answer,
            "explanation": outcome.explanation,
            "citations": list(outcome.citations),
            "input_tokens": tracer.input_tokens,
            "output_tokens": tracer.output_tokens,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "trace": [step.to_json() for step in tracer.steps],
            "tool": self.name,
            "llm_calls": tracer.llm_calls,
            "tigergraph_queries": tracer.graph_queries,
            "cost_usd": round(tracer.cost_usd, 6),
        }


def run(name: str, questions_path: Path, answers_path: Path, env: Mapping[str, str]) -> None:
    questions = read_questions(questions_path)
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = log_path_for(answers_path)
    for stale in (answers_path, log_path):
        stale.unlink(missing_ok=True)
    log = QueryLog(log_path)
    graph = TigerGraph(TgSettings.from_env(env), log=log)
    chat = open_chat(env)
    baseline = Baseline(name, graph, chat, model_from_env(env, "composer"))
    try:
        with graph.tagged("setup"):
            graph.wait_ready()
        with answers_path.open("w", encoding="utf-8") as out:
            for index, question in enumerate(questions, start=1):
                line = baseline.answer(question["qid"], question["question"])
                out.write(json.dumps(line, ensure_ascii=False) + "\n")
                out.flush()
                print(
                    f"[{name}] {index}/{len(questions)} {line['qid']} {line['status']:<13} "
                    f"{line['latency_ms']:>6} ms {line['input_tokens'] + line['output_tokens']:>6} tok",
                    flush=True,
                )
    finally:
        log.close()
        chat.close()
        graph.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer a question file with a baseline.")
    parser.add_argument("pipeline", choices=sorted(PIPELINES))
    parser.add_argument("questions", type=Path)
    parser.add_argument("answers", type=Path)
    args = parser.parse_args(argv)
    try:
        import dotenv

        dotenv.load_dotenv(".env")
    except ImportError:
        pass
    run(args.pipeline, args.questions, args.answers, os.environ)
    return 0


if __name__ == "__main__":
    sys.exit(main())
