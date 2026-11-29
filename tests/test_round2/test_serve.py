from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.round2.serve import create_app


class FakeAgent:
    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    def answer(self, qid: str, question: str) -> dict[str, Any]:
        self.asked.append((qid, question))
        return {"qid": qid, "status": "answered", "answer": "Sven Kramer", "trace": []}


def test_the_console_finds_the_live_agent_and_asks_it(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<html>console</html>", encoding="utf-8")
    (tmp_path / "round2").mkdir()
    (tmp_path / "round2" / "data.json").write_text("{}", encoding="utf-8")
    agent = FakeAgent()
    client = TestClient(create_app(agent, tmp_path))  # type: ignore[arg-type]
    assert client.get("/api/r2/health").json()["agent"] == "live"
    line = client.post("/api/r2/ask", json={"question": "  Who won the 5000 m?  "}).json()
    assert line["answer"] == "Sven Kramer" and agent.asked[0][1] == "Who won the 5000 m?"
    assert line["qid"].startswith("live-")
    assert client.post("/api/r2/ask", json={"question": ""}).status_code == 422
    assert client.get("/round2/data.json").text == "{}"
    assert "console" in client.get("/results").text
    assert "console" in client.get("/../../etc/passwd").text
