# Re-run submitted questions through the same agent and compare each new line with the submitted
# one: status, answer, citations and the TigerGraph queries in the trace. This is the check the
# judges run in the live call. New lines go to --out, never into the submission folder.
#   uv run python -m scripts.reproduce submission/round2/answers_hidden.jsonl QUESTIONS QID ...
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from src.round2 import run


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def graph_calls(line: dict[str, Any]) -> list[tuple[str, str]]:
    # The TigerGraph part of a trace: which query ran with which parameters, in order.
    return [
        (step["query"], json.dumps(step.get("params"), sort_keys=True))
        for step in line["trace"]
        if step.get("tigergraph")
    ]


def compare(old: dict[str, Any], new: dict[str, Any]) -> dict[str, bool]:
    return {
        "status": old["status"] == new["status"],
        "answer": json.dumps(old["answer"], sort_keys=True)
        == json.dumps(new["answer"], sort_keys=True),
        "citations": sorted(old["citations"]) == sorted(new["citations"]),
        "graph_queries": graph_calls(old) == graph_calls(new),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path, help="submitted answer file")
    parser.add_argument("questions", type=Path, help="question file it answered")
    parser.add_argument("qids", nargs="*", help="questions to re-run (default: all)")
    parser.add_argument("--out", type=Path, default=Path("scratch/reproduce"))
    args = parser.parse_args(argv)
    try:
        import dotenv

        dotenv.load_dotenv(".env")
    except ImportError:
        pass
    submitted = {line["qid"]: line for line in _lines(args.answers)}
    wanted = set(args.qids) or set(submitted)
    picked = [q for q in run.read_questions(args.questions) if q["qid"] in wanted]
    if missing := wanted - {q["qid"] for q in picked}:
        parser.error(f"not in {args.questions.name}: {', '.join(sorted(missing))}")
    args.out.mkdir(parents=True, exist_ok=True)
    subset = args.out / "questions.jsonl"
    subset.write_text("".join(json.dumps(q) + "\n" for q in picked), encoding="utf-8")
    fresh = run.run(subset, args.out / "answers_reproduce.jsonl", os.environ)
    rows = [(line["qid"], compare(submitted[line["qid"]], line)) for line in fresh]
    print(f"{'qid':<14} {'status':<7} {'answer':<7} {'cites':<7} queries")
    for qid, same in rows:
        marks = ["same" if same[key] else "DIFF" for key in same]
        print(f"{qid:<14} {marks[0]:<7} {marks[1]:<7} {marks[2]:<7} {marks[3]}")
    for key in ("status", "answer", "citations", "graph_queries"):
        print(f"{key}: {sum(same[key] for _, same in rows)}/{len(rows)} reproduced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
