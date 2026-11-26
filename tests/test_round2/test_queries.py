# Query files and their installer.
from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from src.round2.queries import QUERY_DIR, install_queries, query_sources
from src.round2.tigergraph import TgSettings, TigerGraph


def test_every_query_file_declares_its_own_name_for_the_graph() -> None:
    sources = query_sources()
    assert set(sources) == {path.stem for path in QUERY_DIR.glob("*.gsql")}
    for name, text in sources.items():
        assert f"CREATE OR REPLACE QUERY {name}(" in text
        assert "FOR GRAPH StelliumR2 SYNTAX v2" in text


def test_a_misnamed_query_file_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "medals.gsql").write_text("CREATE OR REPLACE QUERY tally() FOR GRAPH G {}\n")
    with pytest.raises(ValueError, match="medals.gsql"):
        query_sources(tmp_path)


def test_install_creates_then_installs_for_the_configured_graph() -> None:
    statements: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        statements.append(request.content.decode())
        return httpx.Response(200, text="Query installation finished. failed: 0")

    tg = TigerGraph(
        TgSettings("http://tg", "OtherGraph", "u", "p", None), transport=httpx.MockTransport(handle)
    )
    sources = {"b": "CREATE OR REPLACE QUERY b() FOR GRAPH StelliumR2 SYNTAX v2 {}", "a": "x"}
    assert install_queries(tg, sources) == ["a", "b"]
    assert statements[0].startswith("USE GRAPH OtherGraph\n")
    assert "FOR GRAPH OtherGraph SYNTAX v2" in statements[0]
    assert statements[1] == "USE GRAPH OtherGraph\nINSTALL QUERY a, b"
