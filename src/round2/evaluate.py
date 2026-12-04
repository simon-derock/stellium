# Score an answer file against the public questions and write metrics.json for one or both runs.
#   python -m src.round2.evaluate --public answers_public.jsonl --gold questions_public.jsonl
#       [--hidden answers_hidden.jsonl] [--judge] [--metrics submission/round2/metrics.json]
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from src.round2.clients import open_chat
from src.round2.llm import model_from_env
from src.round2.metrics import check_line, read_answers, summarise
from src.round2.score import (
    Judge,
    accuracy_method,
    cache_path_for,
    cached_judge,
    llm_judge,
    score_run,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score answers and write metrics.json.")
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--hidden", type=Path)
    parser.add_argument("--judge", action="store_true", help="grade prose answers with an LLM")
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        import dotenv

        dotenv.load_dotenv(".env")
    except ImportError:
        pass
    import os

    gold = [json.loads(line) for line in args.gold.read_text(encoding="utf-8").splitlines() if line]
    public = read_answers(args.public)
    judge: Judge | None = None
    judge_model = model_from_env(os.environ, "judge") if args.judge else None
    chat = open_chat(os.environ) if judge_model else None
    cache_path = cache_path_for(judge_model) if judge_model else None
    cache = json.loads(cache_path.read_text()) if cache_path and cache_path.exists() else {}
    if chat is not None and judge_model:
        judge = cached_judge(llm_judge(chat, judge_model), cache)
    scores = score_run(gold, public, judge)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
    accuracy = round(100 * sum(score.score for score in scores) / len(scores), 1)
    by_qid = {line["qid"]: line for line in public}
    problems = 0
    for score in scores:
        line = by_qid.get(score.qid, {})
        issues = check_line(line) if line else ["missing answer"]
        problems += bool(issues)
        if not args.quiet and (score.score < 1 or not score.status_ok or issues):
            print(
                f"{score.qid} score={score.score:.2f} status={'ok' if score.status_ok else 'WRONG'}"
                f" ({line.get('status')}) method={score.method} cites P={score.citation_precision:.2f}"
                f" R={score.citation_recall:.2f} tool={line.get('tool')} {'; '.join(issues)}"
            )
    status_ok = sum(score.status_ok for score in scores)
    precision = sum(score.citation_precision for score in scores) / len(scores)
    recall = sum(score.citation_recall for score in scores) / len(scores)
    print(
        f"accuracy {accuracy}% | status {status_ok}/{len(scores)} | citation precision "
        f"{precision:.2f} recall {recall:.2f} | lines with problems {problems}"
    )
    if args.metrics:
        metrics = {
            "public": summarise(
                public, accuracy_pct=accuracy, accuracy_method=accuracy_method(judge_model)
            )
        }
        if args.hidden:
            metrics["hidden"] = summarise(
                read_answers(args.hidden), accuracy_pct=None, accuracy_method=None
            )
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics["public"], indent=1))
    if chat is not None:
        chat.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
