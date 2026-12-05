# Build the data file behind the site's Round 2 page from the committed result files: the
# submitted metrics, graph counts, dev and re-run results, and every public answer with its
# grade against the published answer and its full trace, plus the dev set's recorded run. The
# hidden questions are the organisers'; the site shows only their summary metrics.
#   uv run python -m scripts.export_round2_site QUESTIONS_DIR [--judge]
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from scripts.eval_stats import cached_judge, judge_cache_path
from src.round2.build import read_records
from src.round2.clients import open_chat
from src.round2.corpus import read_corpus
from src.round2.graphdata import GraphData, build_graph
from src.round2.llm import EMBED_DIMENSION, model_from_env
from src.round2.metrics import models_used, read_answers
from src.round2.score import llm_judge, score_run

SUBMISSION = Path("submission/round2")
RESULTS = Path("benchmarks/round2/results")
PIPELINES = Path("benchmarks/round2/pipelines/summary.json")
FRESH = Path("benchmarks/round2/fresh")
OUT = Path("web/public/round2/data.json")
CATALOG = Path("web/public/round2/catalog.json")
# Trace fields the page shows; the rest (started_at, notes) stay in the repo files.
STEP_FIELDS = ("step", "tool", "tigergraph", "query", "params", "rows", "ms")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _step(step: dict[str, Any]) -> dict[str, Any]:
    kept = {key: step[key] for key in STEP_FIELDS if key in step}
    if isinstance(kept.get("params"), dict) and "query_vector" in kept["params"]:
        # An embedding's numbers say nothing on a page; its size does.
        vector = kept["params"]["query_vector"]
        size = len(vector) if isinstance(vector, list) else EMBED_DIMENSION
        kept["params"] = kept["params"] | {"query_vector": f"[{size} floats]"}
    for key in ("input_tokens", "output_tokens"):
        if step.get(key):
            kept[key] = step[key]
    return kept


def _reproduced(path: Path) -> dict[str, str]:
    # "status: 50/50 reproduced" lines from scripts/reproduce.py.
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.endswith(" reproduced"):
            key, _, value = line.partition(": ")
            rows[key] = value.removesuffix(" reproduced")
    return rows


def _int(value: Any) -> int:
    try:
        return int(str(value))
    except ValueError:
        return 0


def catalog(graph: GraphData) -> dict[str, Any]:
    # What the console canvas draws, read from the same graph data the build loads: events with
    # their Games, sport and venue; films and directors; officeholders and their handovers; and
    # the LA 2028 source records with their publisher and the events they are about.
    v, edges = graph.vertices, list(graph.edges.values())

    def targets(kind: str, source: str) -> list[str]:
        return [e.target_id for e in edges if e.kind == kind and e.source_id == source]

    events = [
        [
            event_id,
            str(a.get("name", "")),
            _int(a.get("year")),
            str(a.get("season", "")),
            str(a.get("sport", "")),
            str(a.get("venue", "")),
            1 if str(a.get("synthetic")) == "True" else 0,
        ]
        for event_id, a in sorted(v.get("Event", {}).items())
    ]
    people = v.get("Person", {})
    directed: dict[str, list[str]] = {}
    for e in edges:
        if e.kind == "DIRECTED":
            directed.setdefault(e.target_id, []).append(str(people[e.source_id]["name"]))
    films = [
        [film_id, str(a.get("title", "")), _int(a.get("year")), sorted(directed.get(film_id, []))]
        for film_id, a in sorted(v.get("Film", {}).items())
    ]
    holder = {e.target_id: e.source_id for e in edges if e.kind == "HELD"}
    terms: dict[str, list[Any]] = {}
    for term_id, a in sorted(v.get("OfficeTerm", {}).items()):
        person = people.get(holder.get(term_id, ""), {})
        doc_id = term_id.split("#")[0]
        terms.setdefault(doc_id, [str(person.get("name", ""))]).append(
            [
                str(a.get("office", "")),
                _int(a.get("start_year")),
                _int(a.get("end_year")),
                str(a.get("predecessor", "")),
                str(a.get("successor", "")),
            ]
        )
    sources = v.get("Source", {})
    records = [
        [
            record_id,
            str(a.get("title", "")),
            str(
                sources.get(next(iter(targets("PUBLISHED_BY", record_id)), ""), {}).get("name", "")
            ),
            f"{a.get('published_local', '')} {a.get('zone', '')}".strip(),
            str(a.get("finality", "")),
            _int(a.get("authority")),
            sorted(targets("ABOUT", record_id)),
        ]
        for record_id, a in sorted(v.get("SourceRecord", {}).items())
    ]
    offices = [[doc_id, rows[0], rows[1:]] for doc_id, rows in sorted(terms.items())]
    return {"events": events, "films": films, "people": offices, "records": records}


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def recorded(questions: Path, answers: Path) -> list[dict[str, Any]]:
    # A recorded run for the console's replay: question, answer line and trace, no grading.
    asked = {row["qid"]: row for row in _lines(questions)}
    rows = []
    for line in _lines(answers):
        rows.append(
            {
                "qid": line["qid"],
                "question": asked[line["qid"]]["question"],
                "status": line["status"],
                "answer": line["answer"],
                "explanation": line["explanation"],
                "citations": line["citations"],
                "tool": line.get("tool"),
                "input_tokens": line["input_tokens"],
                "output_tokens": line["output_tokens"],
                "latency_ms": line["latency_ms"],
                "trace": [_step(step) for step in line["trace"]],
            }
        )
    return rows


def fresh_summary() -> dict[str, Any] | None:
    # The 180 fresh questions (gold computed from the corpus) answered by the submitted code.
    questions, answers = FRESH / "questions_fresh.jsonl", FRESH / "answers_fresh.jsonl"
    if not (questions.exists() and answers.exists()):
        return None
    gold = _lines(questions)
    scores = score_run(gold, _lines(answers))
    styles: dict[str, list[float]] = {}
    for question, score in zip(gold, scores, strict=True):
        styles.setdefault(str(question["qid"]).split("-")[1], []).append(score.score)
    count = len(scores)
    return {
        "questions": count,
        "accuracy_pct": round(100 * sum(s.score for s in scores) / count, 1),
        "full_credit": sum(s.score >= 0.999 for s in scores),
        "status_ok": sum(s.status_ok for s in scores),
        "styles": {name: round(100 * sum(v) / len(v), 1) for name, v in sorted(styles.items())},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions_dir", type=Path)
    parser.add_argument("--judge", action="store_true", help="grade prose answers with an LLM")
    args = parser.parse_args(argv)
    try:
        import dotenv

        dotenv.load_dotenv(".env")
    except ImportError:
        pass
    gold = [json.loads(line) for line in (args.questions_dir / "questions_public.jsonl").open()]
    answers = read_answers(SUBMISSION / "answers_public.jsonl")
    chat = open_chat(os.environ) if args.judge else None
    judge = llm_judge(chat, model_from_env(os.environ, "judge")) if chat else None
    # Judge grades are cached (scripts/eval_stats), so re-exporting regrades nothing.
    cache_path = judge_cache_path()
    cache: dict[str, float] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    scores = {score.qid: score for score in score_run(gold, answers, cached_judge(judge, cache))}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache))
    if chat is not None:
        chat.close()
    by_qid = {line["qid"]: line for line in answers}
    rows = []
    for question in gold:
        line, score = by_qid[question["qid"]], scores[question["qid"]]
        rows.append(
            {
                "qid": question["qid"],
                "question": question["question"],
                "gold_status": question["status"],
                "gold_answer": question.get("answer"),
                "status": line["status"],
                "answer": line["answer"],
                "explanation": line["explanation"],
                "citations": line["citations"],
                "tool": line.get("tool"),
                "score": round(score.score, 2),
                "status_ok": score.status_ok,
                "input_tokens": line["input_tokens"],
                "output_tokens": line["output_tokens"],
                "latency_ms": line["latency_ms"],
                "trace": [_step(step) for step in line["trace"]],
            }
        )
    metrics = _json(SUBMISSION / "metrics.json")
    data = {
        "metrics": metrics,
        "graded_accuracy_pct": round(100 * sum(r["score"] for r in rows) / len(rows), 1),
        "dev": _json(RESULTS / "metrics_dev.json")["public"],
        "rerun": _json(RESULTS / "metrics_public_rerun.json")["public"],
        "reproduced": _reproduced(RESULTS / "reproduce_public.txt"),
        "graph": _json(SUBMISSION / "graph_counts.json"),
        "answers": rows,
        "dev_answers": recorded(
            Path("benchmarks/round2/dev_questions.jsonl"), RESULTS / "answers_dev.jsonl"
        ),
    }
    chat_models, embed_models = models_used(answers)
    data["models"] = {
        "llm": " + ".join(sorted(chat_models)),
        "embeddings": " + ".join(sorted(embed_models)),
        "judge": model_from_env(os.environ, "judge") if args.judge else None,
    }
    # Shown on the site only when the result files exist.
    if PIPELINES.exists():
        data["pipelines"] = _json(PIPELINES)
    if fresh := fresh_summary():
        data["fresh"] = fresh
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{OUT}: {len(rows)} answers, graded {data['graded_accuracy_pct']}%")
    docs = read_corpus(args.questions_dir / "corpus.jsonl")
    shape = catalog(build_graph(docs, read_records(docs, os.environ)))
    CATALOG.write_text(
        json.dumps(shape, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(f"{CATALOG}: " + ", ".join(f"{len(rows)} {name}" for name, rows in shape.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
