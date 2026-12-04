# ./run.sh questions.jsonl answers.jsonl: answer every question with the same agent and
# settings, writing each answer line and every TigerGraph call as it happens.
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.round2.agent import Agent, Settings
from src.round2.clients import open_chat
from src.round2.llm import ChatClient
from src.round2.querylog import QueryLog
from src.round2.tigergraph import TgSettings, TigerGraph


def read_questions(path: Path) -> list[dict[str, Any]]:
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("qid"), str) or not isinstance(row.get("question"), str):
            raise ValueError(f"{path.name} line {number} needs a qid and a question")
        questions.append({"qid": row["qid"], "question": row["question"]})
    return questions


def log_path_for(answers: Path) -> Path:
    # answers_public.jsonl -> logs/tigergraph_query_log_public.jsonl next to it.
    stem = answers.stem.removeprefix("answers_") or answers.stem
    return answers.parent / "logs" / f"tigergraph_query_log_{stem}.jsonl"


def run(
    questions_path: Path,
    answers_path: Path,
    env: Mapping[str, str],
    *,
    chat: ChatClient | None = None,
    tg: TigerGraph | None = None,
) -> list[dict[str, Any]]:
    questions = read_questions(questions_path)
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = log_path_for(answers_path)
    for stale in (answers_path, log_path):
        stale.unlink(missing_ok=True)
    log = QueryLog(log_path)
    graph = tg or TigerGraph(TgSettings.from_env(env), log=log)
    graph.log = log
    client = chat or open_chat(env)
    agent = Agent(graph, client, Settings.from_env(env))
    lines: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        with graph.tagged("setup"):
            graph.wait_ready()
            agent.catalog()
        with answers_path.open("w", encoding="utf-8") as out:
            for index, question in enumerate(questions, start=1):
                line = agent.answer(question["qid"], question["question"])
                out.write(json.dumps(line, ensure_ascii=False) + "\n")
                out.flush()
                lines.append(line)
                print(
                    f"[run] {index}/{len(questions)} {line['qid']} {line['status']:<13} "
                    f"{line['tool']:<22} {line['latency_ms']:>6} ms "
                    f"{line['input_tokens'] + line['output_tokens']:>5} tok",
                    flush=True,
                )
    finally:
        log.close()
        if chat is None:
            client.close()
        if tg is None:
            graph.close()
    print(f"[run] {len(lines)} answers in {time.perf_counter() - started:.0f}s -> {answers_path}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer a question file with the agent.")
    parser.add_argument("questions", type=Path)
    parser.add_argument("answers", type=Path)
    args = parser.parse_args(argv)
    try:
        import dotenv

        dotenv.load_dotenv(".env")
    except ImportError:
        pass
    run(args.questions, args.answers, os.environ)
    return 0


if __name__ == "__main__":
    sys.exit(main())
