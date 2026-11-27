# The build entry point end to end against a scripted TigerGraph.
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.round2 import build
from src.round2.corpus import read_corpus
from src.round2.graphdata import build_graph
from tests.test_round2.fakechat import FakeChat

_LINES = [
    {
        "doc_id": "Q1",
        "title": "Fencing at the 2016 Summer Olympics – Men's sabre",
        "text": "[Infobox Olympic event]\n  gold: Áron Szilágyi\n  goldNOC: HUN\n\nBody.",
        "url": None,
        "wikidata_qid": "Q1",
        "synthetic": False,
        "approx_tokens": 20,
    },
    {
        "doc_id": "Q2",
        "title": "Splash (film)",
        "text": "[Infobox film]\n  director: Ron Howard\n  released: 1984\n\nPlot.",
        "url": None,
        "wikidata_qid": "Q2",
        "synthetic": False,
        "approx_tokens": 20,
    },
]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in _LINES), encoding="utf-8")
    return path


def _server(expected: dict[str, int]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/ping":
            return httpx.Response(200, json={"message": "pong"})
        if path == "/gsql/v1/tokens":
            return httpx.Response(200, json={"token": "t"})
        if path == "/gsql/v1/statements":
            return httpx.Response(200, text="Local schema change succeeded.")
        body: dict[str, Any] = json.loads(request.content)
        if path.startswith("/restpp/builtins/"):
            key = "v_type" if body["function"] == "stat_vertex_number" else "e_type"
            rows = [{key: name, "count": count} for name, count in expected.items()]
            return httpx.Response(200, json={"results": rows})
        accepted = sum(len(rows) for rows in body.get("vertices", {}).values())
        return httpx.Response(200, json={"results": [{"accepted_vertices": accepted}]})

    return httpx.MockTransport(handle)


def test_build_writes_counts_and_a_query_log(corpus: Path, tmp_path: Path) -> None:
    expected = build_graph(read_corpus(corpus)).counts()
    out = tmp_path / "out"
    env = {"TG_HOST": "http://tg", "TG_PASSWORD": "pw"}
    chat = FakeChat()
    cache = tmp_path / "vectors.npz"
    document = build.run(
        corpus, out, env, transport=_server(expected), chat=chat, vector_cache=cache
    )
    assert len(chat.embedded) == 2 and cache.exists()
    written = json.loads((out / "graph_counts.json").read_text(encoding="utf-8"))
    assert written["vertices"] == document["vertices"]
    assert written["vertices"]["Event"] == 1 and written["vertices"]["Film"] == 1
    assert written["edges"]["WON"] == 1 and written["edges"]["ABOUT"] == 0
    assert written["corpus"]["documents"] == 2 and len(written["corpus"]["sha256"]) == 64
    assert written["totals"]["vertices"] == sum(written["vertices"].values())
    log = [
        json.loads(line)
        for line in (out / "logs" / "build_query_log.jsonl").read_text().splitlines()
    ]
    assert {entry["tag"] for entry in log} == {"build"}
    assert any(entry["endpoint"] == "/restpp/graph/StelliumR2" for entry in log)
    assert "pw" not in (out / "logs" / "build_query_log.jsonl").read_text()


def test_main_requires_a_host(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TG_HOST", raising=False)
    with pytest.raises(Exception, match="TG_HOST"):
        build.main([str(corpus), "--out", str(corpus.parent / "out")])


def test_a_second_build_embeds_nothing(corpus: Path, tmp_path: Path) -> None:
    expected = build_graph(read_corpus(corpus)).counts()
    env = {"TG_HOST": "http://tg", "TG_PASSWORD": "pw"}
    cache = tmp_path / "vectors.npz"
    build.run(
        corpus,
        tmp_path / "a",
        env,
        transport=_server(expected),
        chat=FakeChat(),
        vector_cache=cache,
    )
    again = FakeChat()
    build.run(
        corpus, tmp_path / "b", env, transport=_server(expected), chat=again, vector_cache=cache
    )
    assert getattr(again, "embedded", []) == []


def test_a_rebuild_replaces_the_query_log(corpus: Path, tmp_path: Path) -> None:
    expected = build_graph(read_corpus(corpus)).counts()
    env = {"TG_HOST": "http://tg", "TG_PASSWORD": "pw"}
    cache = tmp_path / "vectors.npz"
    out = tmp_path / "out"
    log = out / "logs" / "build_query_log.jsonl"
    for _ in range(2):
        build.run(
            corpus, out, env, transport=_server(expected), chat=FakeChat(), vector_cache=cache
        )
        lines = log.read_text().splitlines()
    # Two builds leave one build's entries: the schema is dropped once, not twice.
    assert sum(json.loads(line)["query"].startswith("DROP GRAPH") for line in lines) == 1
