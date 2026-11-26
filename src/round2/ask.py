# ./ask.sh "question": answer one question live and show how it was reached, for the judging
# call. Same agent, settings and logging as ./run.sh; the query log is appended to logs/.
from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.round2.agent import Agent, Settings
from src.round2.llm import CohereChat
from src.round2.querylog import QueryLog
from src.round2.tigergraph import TgSettings, TigerGraph

LIVE_LOG = Path("submission/round2/logs/tigergraph_query_log_live.jsonl")


def render(line: Mapping[str, Any]) -> str:
    answer = line["answer"]
    shown = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False, indent=1)
    out = [
        f"status      {line['status']}",
        f"answer      {shown}",
        f"citations   {', '.join(line['citations']) or '-'}",
        f"explanation {line['explanation']}",
        "",
        f"trace ({line['latency_ms']} ms, {line['input_tokens']} in / {line['output_tokens']} out "
        f"tokens, {line['tigergraph_queries']} TigerGraph queries)",
    ]
    for step in line["trace"]:
        if step["tigergraph"]:
            shown_params = {
                key: f"[{len(value)} floats]"
                if isinstance(value, list) and len(value) > 16
                else value
                for key, value in step["params"].items()
            }
            params = json.dumps(shown_params, ensure_ascii=False)
            detail = f"[TigerGraph] {step['query']} {params} -> {step['rows']} rows"
        elif step.get("input_tokens") is not None:
            detail = (
                f"[LLM {step['model']}] {step['input_tokens']} in / {step['output_tokens']} out"
            )
        else:
            detail = step.get("note") or ""
        out.append(f"  {step['step']:>2}. {step['tool']:<16} {step['ms']:>5} ms  {detail}")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print('usage: ./ask.sh "question"', file=sys.stderr)
        return 2
    try:
        import dotenv

        dotenv.load_dotenv(".env")
    except ImportError:
        pass
    log = QueryLog(LIVE_LOG)
    tg = TigerGraph(TgSettings.from_env(os.environ), log=log)
    chat = CohereChat()
    try:
        agent = Agent(tg, chat, Settings.from_env(os.environ))
        with tg.tagged("setup"):
            tg.wait_ready()
            agent.catalog()
        qid = "live-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        print(render(agent.answer(qid, " ".join(args))))
    finally:
        chat.close()
        tg.close()
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
