# Check a Round 2 submission folder against every format rule in the brief: fields, statuses,
# citations in the corpus, token sums, step timings, TigerGraph steps in the query log, and
# metrics.json recomputed from the answer files. It checks format only, never answer content.
#   uv run python -m scripts.check_submission CORPUS QUESTIONS_DIR [--submission submission/round2]
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from src.round2.metrics import summarise

FIELDS = (
    "qid",
    "status",
    "answer",
    "explanation",
    "citations",
    "input_tokens",
    "output_tokens",
    "latency_ms",
    "trace",
)
STATUSES = {"answered", "partial", "not_in_corpus"}


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def check_answers(
    name: str, questions: Path, answers: Path, log: Path, corpus_ids: set[str]
) -> list[str]:
    problems: list[str] = []
    lines = _lines(answers)
    logged = {(entry["started_at"], entry["query"]) for entry in _lines(log)}
    if [q["qid"] for q in _lines(questions)] != [a.get("qid") for a in lines]:
        problems.append(f"{name}: qids differ from the question file (order or set)")
    ratios = []
    for line in lines:
        qid = line.get("qid")
        problems += [f"{name} {qid}: missing {field}" for field in FIELDS if field not in line]
        if line.get("status") not in STATUSES:
            problems.append(f"{name} {qid}: status {line.get('status')}")
        empty = line.get("answer") in (None, "", [], {}) or not line.get("citations")
        if line.get("status") != "not_in_corpus" and empty:
            problems.append(f"{name} {qid}: {line.get('status')} with no answer or citations")
        if not line.get("explanation"):
            problems.append(f"{name} {qid}: empty explanation")
        problems += [
            f"{name} {qid}: citation {doc} is not in the corpus"
            for doc in line.get("citations", [])
            if doc not in corpus_ids
        ]
        steps = line.get("trace", [])
        if [step.get("step") for step in steps] != list(range(1, len(steps) + 1)):
            problems.append(f"{name} {qid}: step numbers are not 1, 2, 3, ...")
        tokens = (
            sum(step.get("input_tokens", 0) for step in steps),
            sum(step.get("output_tokens", 0) for step in steps),
        )
        if tokens != (line.get("input_tokens"), line.get("output_tokens")):
            problems.append(f"{name} {qid}: step tokens {tokens} do not add up")
        if not any(step.get("tigergraph") for step in steps):
            problems.append(f"{name} {qid}: no TigerGraph step")
        for step in steps:
            needed = ["step", "tool", "tigergraph", "ms"]
            if step.get("tigergraph"):
                needed += ["query", "params", "rows"]
                if (step.get("started_at"), step.get("query")) not in logged:
                    problems.append(f"{name} {qid}: step {step.get('step')} not in the query log")
            problems += [
                f"{name} {qid}: step {step.get('step')} lacks {field}"
                for field in needed
                if field not in step
            ]
        ratios.append(sum(step.get("ms", 0) for step in steps) / max(line.get("latency_ms", 1), 1))
    if ratios:
        print(
            f"{name}: {len(lines)} answers, {len(logged)} logged queries, step ms / latency "
            f"min {min(ratios):.2f} median {statistics.median(ratios):.2f}"
        )
    return problems


def check_metrics(submission: Path) -> list[str]:
    problems: list[str] = []
    metrics = json.loads((submission / "metrics.json").read_text(encoding="utf-8"))
    for name in ("public", "hidden"):
        stated = metrics[name]
        again = summarise(
            _lines(submission / f"answers_{name}.jsonl"),
            accuracy_pct=stated.get("accuracy_pct"),
            accuracy_method=stated.get("accuracy_method"),
        )
        problems += [
            f"metrics {name}.{key}: {stated.get(key)} but the answers give {value}"
            for key, value in again.items()
            if stated.get(key) != value
        ]
    if metrics["hidden"].get("accuracy_pct") is not None:
        problems.append("metrics hidden.accuracy_pct must be null")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("questions_dir", type=Path, help="folder with questions_*.jsonl")
    parser.add_argument("--submission", type=Path, default=Path("submission/round2"))
    args = parser.parse_args(argv)
    corpus_ids = {row["doc_id"] for row in _lines(args.corpus)}
    problems: list[str] = []
    for name in ("public", "hidden"):
        problems += check_answers(
            name,
            args.questions_dir / f"questions_{name}.jsonl",
            args.submission / f"answers_{name}.jsonl",
            args.submission / "logs" / f"tigergraph_query_log_{name}.jsonl",
            corpus_ids,
        )
    problems += check_metrics(args.submission)
    counts = json.loads((args.submission / "graph_counts.json").read_text(encoding="utf-8"))
    print(f"graph: {counts['totals']}")
    print(f"problems: {len(problems)}")
    for problem in problems:
        print(f"  - {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
