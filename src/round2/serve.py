# ./serve.sh: the STELLIUM console with the live agent behind it, for demos and the judging call.
# Serves the built site (web/dist) and two routes the console looks for: /api/r2/health, which
# tells it a live agent is attached, and /api/r2/ask, which answers a new question through the
# same agent and settings as ./run.sh, against the TigerGraph in .env. One question at a time.
from __future__ import annotations

import argparse
import os
import sys
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.round2.agent import Agent, Settings
from src.round2.ask import LIVE_LOG
from src.round2.clients import open_chat
from src.round2.querylog import QueryLog
from src.round2.tigergraph import TgSettings, TigerGraph

SITE = Path(__file__).resolve().parents[2] / "web" / "dist"


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(agent: Agent, site: Path = SITE) -> FastAPI:
    app = FastAPI(title="STELLIUM live agent", docs_url=None, redoc_url=None)
    lock = threading.Lock()

    @app.get("/api/r2/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "agent": "live"}

    @app.post("/api/r2/ask")
    def ask(body: Question) -> dict[str, Any]:
        # The agent and its TigerGraph client are not shared between questions at once.
        with lock:
            qid = "live-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")[:-3]
            try:
                return agent.answer(qid, body.question.strip())
            except Exception as exc:  # the agent reports its own failures; this is the rest
                raise HTTPException(status_code=502, detail=type(exc).__name__) from exc

    if site.is_dir():
        app.mount("/assets", StaticFiles(directory=site / "assets"), name="assets")

        @app.get("/{path:path}")
        def page(path: str) -> FileResponse:
            # Files the site publishes (data, images); every other path is the single-page app.
            target = (site / path).resolve()
            if path and target.is_file() and target.is_relative_to(site):
                return FileResponse(target)
            return FileResponse(site / "index.html")

    return app


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the console with the live agent.")
    parser.add_argument("--port", type=int, default=8710)
    args = parser.parse_args(argv)
    try:
        import dotenv

        dotenv.load_dotenv(".env")
    except ImportError:
        pass
    import uvicorn

    log = QueryLog(LIVE_LOG)
    tg = TigerGraph(TgSettings.from_env(os.environ), log=log)
    chat = open_chat(os.environ)
    agent = Agent(tg, chat, Settings.from_env(os.environ))
    try:
        with tg.tagged("setup"):
            tg.wait_ready()
            agent.catalog()
        print(
            f"[serve] STELLIUM console with the live agent: http://127.0.0.1:{args.port}",
            flush=True,
        )
        uvicorn.run(create_app(agent), host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        chat.close()
        tg.close()
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
