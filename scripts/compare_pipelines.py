# The three-pipeline comparison on the 50 public questions: RAG, GraphRAG and the agent, scored
# by the same grader (src/round2/score.py, LLM judge for free-text answers) and measured from
# their own answer lines (tokens, latency, LLM calls, TigerGraph queries, cost).
#   python -m scripts.compare_pipelines GOLD OUT_DIR rag=PATH graphrag=PATH agentic=PATH [--judge]
# Writes OUT_DIR/summary.json and OUT_DIR/summary.md. Judge grades are cached by
# scripts/eval_stats (scratch/judge_cache.json), so every pipeline is graded the same way.
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

from scripts.eval_stats import (
    bootstrap_ci,
    cached_judge,
    cohen_kappa,
    judge_cache_path,
    mcnemar_exact,
    paired_bootstrap,
)
from src.round2.llm import model_from_env
from src.round2.metrics import summarise
from src.round2.score import accuracy_method, score_run

ORDER = ("rag", "graphrag", "agentic")
NAMES = {"rag": "RAG", "graphrag": "GraphRAG", "agentic": "Agentic GraphRAG"}


def models_used(lines: Sequence[Mapping[str, Any]]) -> tuple[set[str], set[str]]:
    # The chat and embedding models named in the traces' model steps, so the table states what
    # actually ran rather than what was configured.
    chat: set[str] = set()
    embed: set[str] = set()
    for line in lines:
        for step in line.get("trace", []):
            if step.get("model"):
                (embed if "embed" in str(step["model"]) else chat).add(str(step["model"]))
    return chat, embed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("gold", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", nargs=3, help="NAME=answers.jsonl for rag, graphrag, agentic")
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args(argv)
    gold = [json.loads(x) for x in args.gold.read_text(encoding="utf-8").splitlines() if x]
    paths = dict(spec.split("=", 1) for spec in args.runs)
    import dotenv

    dotenv.load_dotenv(".env")
    cache_path = judge_cache_path()
    cache: dict[str, float] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    chat = judge = None
    judge_model = model_from_env(os.environ, "judge") if args.judge else None
    if args.judge:
        from src.round2.clients import open_chat
        from src.round2.score import llm_judge

        chat = open_chat(os.environ)
        judge = llm_judge(chat, model_from_env(os.environ, "judge"))
    grade = cached_judge(judge, cache)
    qids = [str(g["qid"]) for g in gold]
    truth = [str(g["status"]) for g in gold]
    rows: dict[str, dict[str, Any]] = {}
    per_q: dict[str, list[float]] = {}
    used: dict[str, tuple[set[str], set[str]]] = {}
    try:
        for name in ORDER:
            lines = [json.loads(x) for x in Path(paths[name]).read_text().splitlines() if x]
            by_qid = {str(line["qid"]): line for line in lines}
            used[name] = models_used(lines)
            scores = {s.qid: s for s in score_run(gold, lines, grade)}
            values = [scores[q].score for q in qids]
            lo, hi = bootstrap_ci(values)
            accuracy = round(100 * mean(values), 1)
            metrics = summarise(
                lines, accuracy_pct=accuracy, accuracy_method=accuracy_method(judge_model)
            )
            pred = [str(by_qid[q]["status"]) for q in qids]
            rows[name] = {
                "pipeline": NAMES[name],
                "answers": paths[name],
                "accuracy_pct": accuracy,
                "accuracy_ci95": [round(100 * lo, 1), round(100 * hi, 1)],
                "full_credit": sum(v >= 0.999 for v in values),
                "status_correct": sum(t == p for t, p in zip(truth, pred, strict=True)),
                "status_kappa": round(cohen_kappa(truth, pred), 2),
                "citation_precision": round(mean(scores[q].citation_precision for q in qids), 2),
                "citation_recall": round(mean(scores[q].citation_recall for q in qids), 2),
                "invented_answers": sum(
                    g["status"] == "not_in_corpus"
                    and by_qid[str(g["qid"])]["status"] != g["status"]
                    for g in gold
                ),
                **{
                    key: metrics[key]
                    for key in (
                        "tokens_per_question_avg",
                        "latency_ms_avg",
                        "latency_ms_p50",
                        "latency_ms_p95",
                        "llm_calls_per_question_avg",
                        "tigergraph_queries_per_question_avg",
                        "trace_steps_per_question_avg",
                        "answers_with_tigergraph_step",
                        "cost_usd_total",
                    )
                },
            }
            per_q[name] = values
    finally:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
        if chat is not None:
            chat.close()
    pairs = []
    for a, b in combinations(ORDER, 2):
        diff, (lo, hi), p = paired_bootstrap(per_q[a], per_q[b])
        only_a = sum(x >= 0.999 > y for x, y in zip(per_q[a], per_q[b], strict=True))
        only_b = sum(y >= 0.999 > x for x, y in zip(per_q[a], per_q[b], strict=True))
        pairs.append(
            {
                "comparison": f"{NAMES[b]} vs {NAMES[a]}",
                "accuracy_gain_pts": round(100 * diff, 1),
                "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
                "p_bootstrap": round(p, 3),
                "mcnemar_p": round(mcnemar_exact(only_a, only_b), 3),
            }
        )
    chat_models = {model for name in ORDER for model in used[name][0]}
    embed_models = {model for name in ORDER for model in used[name][1]}
    if any(used[name][0] != chat_models for name in ORDER):
        raise SystemExit(f"the pipelines used different chat models: {used}")
    summary = {
        "questions": len(gold),
        "llm": f"{' + '.join(sorted(chat_models))}, temperature 0, seed 2028, in all three pipelines",
        "embeddings": f"{' + '.join(sorted(embed_models))}, 512 dimensions, in all three pipelines",
        "judge": judge_model,
        "vector_db": "TigerGraph Community Edition 4.2.6 native vector search (HNSW, cosine)",
        "graph_backend": "TigerGraph Community Edition 4.2.6 (Docker)",
        "accuracy_method": accuracy_method(judge_model),
        "pipelines": [rows[name] for name in ORDER],
        "paired_comparisons": pairs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(markdown(summary), encoding="utf-8")
    print(markdown(summary))
    return 0


def markdown(summary: dict[str, Any]) -> str:
    rows = summary["pipelines"]
    head = "| | " + " | ".join(r["pipeline"] for r in rows) + " |\n|---|" + "---:|" * len(rows)
    fields = [
        ("Accuracy (public 50)", lambda r: f"**{r['accuracy_pct']}%**"),
        ("95% interval", lambda r: f"{r['accuracy_ci95'][0]}–{r['accuracy_ci95'][1]}%"),
        ("Full-credit answers", lambda r: f"{r['full_credit']} / {summary['questions']}"),
        (
            "Status right (answered / partial / not_in_corpus)",
            lambda r: f"{r['status_correct']} / {summary['questions']}",
        ),
        ("Invented answers to not_in_corpus questions", lambda r: str(r["invented_answers"])),
        (
            "Citation precision / recall",
            lambda r: f"{r['citation_precision']:.2f} / {r['citation_recall']:.2f}",
        ),
        ("Tokens per question", lambda r: f"{r['tokens_per_question_avg']:,.0f}"),
        ("Latency avg (s)", lambda r: f"{r['latency_ms_avg'] / 1000:.2f}"),
        (
            "Latency p50 / p95 (s)",
            lambda r: f"{r['latency_ms_p50'] / 1000:.1f} / {r['latency_ms_p95'] / 1000:.1f}",
        ),
        ("LLM calls per question", lambda r: f"{r['llm_calls_per_question_avg']:.2f}"),
        (
            "TigerGraph queries per question",
            lambda r: f"{r['tigergraph_queries_per_question_avg']:.2f}",
        ),
        ("Trace steps per question", lambda r: f"{r['trace_steps_per_question_avg']:.2f}"),
        ("Cost, 50 questions (USD)", lambda r: f"{r['cost_usd_total']:.2f}"),
    ]
    body = "\n".join(f"| {label} | " + " | ".join(f(r) for r in rows) + " |" for label, f in fields)
    pairs = "\n".join(
        f"| {p['comparison']} | {p['accuracy_gain_pts']:+.1f} pts | "
        f"{p['ci95'][0]:+.1f} to {p['ci95'][1]:+.1f} | {p['p_bootstrap']} | {p['mcnemar_p']} |"
        for p in summary["paired_comparisons"]
    )
    return (
        f"# Three pipelines on the {summary['questions']} public questions\n\n"
        f"Same LLM in all three: {summary['llm']}. Same embeddings: {summary['embeddings']}. "
        f"Vector search: {summary['vector_db']}.\n\n{head}\n{body}\n\n"
        "| Paired comparison | Accuracy gain | 95% interval | p (bootstrap) | p (McNemar) |\n"
        f"|---|---:|---|---:|---:|\n{pairs}\n\n"
        f"Accuracy method: {summary['accuracy_method']}\n"
    )


if __name__ == "__main__":
    sys.exit(main())
