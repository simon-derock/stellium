# Build the data file behind the site's Round 2 page from the committed result files: the
# submitted metrics, graph counts, dev and re-run results, and every public answer with its
# grade against the published answer and its full trace. Hidden answers are summarised only.
#   uv run python -m scripts.export_round2_site QUESTIONS_DIR [--judge]
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from src.round2.llm import CohereChat, model_from_env
from src.round2.metrics import read_answers
from src.round2.score import llm_judge, score_run

SUBMISSION = Path("submission/round2")
RESULTS = Path("benchmarks/round2/results")
OUT = Path("web/public/round2/data.json")
# Trace fields the page shows; the rest (started_at, notes) stay in the repo files.
STEP_FIELDS = ("step", "tool", "tigergraph", "query", "params", "rows", "ms")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _step(step: dict[str, Any]) -> dict[str, Any]:
    kept = {key: step[key] for key in STEP_FIELDS if key in step}
    if isinstance(kept.get("params"), dict) and "query_vector" in kept["params"]:
        # A 512-float embedding says nothing on a page; its size does.
        kept["params"] = kept["params"] | {"query_vector": "[512 floats]"}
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
    chat = CohereChat() if args.judge else None
    judge = llm_judge(chat, model_from_env(os.environ, "judge")) if chat else None
    scores = {score.qid: score for score in score_run(gold, answers, judge)}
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
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{OUT}: {len(rows)} answers, graded {data['graded_accuracy_pct']}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
