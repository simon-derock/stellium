# Loader: RESTPP payload shapes, batching, upload order and the count check.
from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from src.round2 import load
from src.round2.graphdata import GraphData
from src.round2.load import (
    edge_batches,
    live_counts,
    recreate_schema,
    upload,
    vertex_batches,
    wait_for_counts,
)
from src.round2.tigergraph import TgSettings, TigerGraph, TigerGraphError


def _graph() -> GraphData:
    graph = GraphData()
    graph.vertex("Noc", "ITA", code="ITA")
    graph.vertex("Noc", "USA", code="USA")
    graph.vertex("Venue", "v", name="Arena")
    for event_id in ("E1", "E2"):
        graph.vertex(
            "Event",
            event_id,
            name="Men's sabre",
            sport="Fencing",
            year=2028,
            season="Summer",
            gender="men",
            numbers=[],
            competitors=32,
            nations=-1,
            venue="Arena",
            dates="",
            win_value="",
            is_team=False,
            synthetic=True,
        )
        graph.edge("HELD_AT", ("Event", event_id), ("Venue", "v"))
    for noc, slot in (("ITA", 1), ("USA", 2)):
        graph.edge(
            "MEDAL_FOR",
            ("Noc", noc),
            ("Event", "E1"),
            colour="bronze",
            slot=slot,
            team=False,
            holder=noc,
        )
    graph.edge(
        "MEDAL_FOR", ("Noc", "ITA"), ("Event", "E1"), colour="gold", slot=1, team=False, holder="x"
    )
    return graph


class _FakeServer:
    def __init__(self, stats: list[dict[str, list[dict[str, Any]]]] | None = None) -> None:
        self.requests: list[tuple[str, Any]] = []
        self.stats = stats or []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/gsql/v1/tokens":
            return httpx.Response(200, json={"token": "t"})
        if path == "/gsql/v1/statements":
            self.requests.append(("gsql", request.content.decode()))
            if request.content.startswith(b"DROP GRAPH"):
                return httpx.Response(200, text="The graph StelliumR2 could not be dropped!")
            return httpx.Response(200, text="Local schema change succeeded.")
        body = json.loads(request.content)
        if path.startswith("/restpp/builtins/"):
            snapshot = self.stats[0] if len(self.stats) == 1 else self.stats.pop(0)
            return httpx.Response(200, json={"results": snapshot[body["function"]]})
        self.requests.append(("upsert", body))
        accepted = sum(len(rows) for rows in body.get("vertices", {}).values())
        return httpx.Response(200, json={"results": [{"accepted_vertices": accepted}]})


def _client(server: _FakeServer) -> TigerGraph:
    settings = TgSettings("http://tg", "StelliumR2", "tigergraph", "pw", None)
    return TigerGraph(settings, transport=httpx.MockTransport(server))


def test_vertex_payload_wraps_values() -> None:
    batches = dict(vertex_batches(_graph()))
    assert set(batches) == {"Event vertices #1", "Noc vertices #1", "Venue vertices #1"}
    noc = batches["Noc vertices #1"]["vertices"]["Noc"]
    assert noc == {"ITA": {"code": {"value": "ITA"}}, "USA": {"code": {"value": "USA"}}}


def test_discriminated_edges_go_up_as_lists_and_plain_edges_as_objects() -> None:
    batches = dict(edge_batches(_graph()))
    medals = batches["MEDAL_FOR edges #1"]["edges"]["Noc"]
    assert [entry["slot"]["value"] for entry in medals["ITA"]["MEDAL_FOR"]["Event"]["E1"]] == [1, 1]
    assert len(medals["USA"]["MEDAL_FOR"]["Event"]["E1"]) == 1
    held = batches["HELD_AT edges #1"]["edges"]["Event"]
    assert held["E1"]["HELD_AT"]["Venue"]["v"] == {}


def test_batches_split_on_item_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(load, "MAX_BATCH_ITEMS", 1)
    labels = [label for label, _ in vertex_batches(_graph())]
    assert labels.count("Noc vertices #2") == 1 and "Noc vertices #3" not in labels
    edge_labels = [label for label, _ in edge_batches(_graph())]
    assert "MEDAL_FOR edges #3" in edge_labels


def test_recreate_tolerates_a_missing_graph_then_creates_it() -> None:
    server = _FakeServer()
    recreate_schema(_client(server))
    statements = [text for kind, text in server.requests if kind == "gsql"]
    assert statements[0] == "DROP GRAPH StelliumR2 CASCADE\n"
    assert statements[1].startswith("CREATE GRAPH StelliumR2()")


def test_upload_sends_every_vertex_before_any_edge() -> None:
    server = _FakeServer()
    messages: list[str] = []
    upload(_client(server), _graph(), progress=messages.append)
    kinds = ["vertices" if "vertices" in body else "edges" for _, body in server.requests]
    assert kinds == sorted(kinds, key=lambda kind: kind != "vertices")
    assert messages[0].startswith("Event vertices #1: 2 vertices")


def _stats(vertices: dict[str, int], edges: dict[str, int]) -> dict[str, list[dict[str, Any]]]:
    return {
        "stat_vertex_number": [{"v_type": name, "count": n} for name, n in vertices.items()],
        "stat_edge_number": [{"e_type": name, "count": n} for name, n in edges.items()],
    }


def test_live_counts_ignore_reverse_edge_types() -> None:
    server = _FakeServer([_stats({"Noc": 2}, {"MEDAL_FOR": 3, "reverse_MEDAL_FOR": 3})])
    assert live_counts(_client(server)) == {"Noc": 2, "MEDAL_FOR": 3}


def test_wait_for_counts_polls_until_statistics_settle() -> None:
    server = _FakeServer([_stats({"Noc": 1}, {}), _stats({"Noc": 2}, {"MEDAL_FOR": 3})])
    slept: list[float] = []
    counts = wait_for_counts(
        _client(server), {"Noc": 2, "MEDAL_FOR": 3}, sleep=slept.append, clock=lambda: 0.0
    )
    assert counts == {"Noc": 2, "MEDAL_FOR": 3}
    assert len(slept) == 1


def test_wait_for_counts_fails_with_the_mismatch() -> None:
    server = _FakeServer([_stats({"Noc": 1}, {})])
    ticks = iter([0.0, 10.0])
    with pytest.raises(TigerGraphError, match=r"'Noc': \(1, 2\)"):
        wait_for_counts(
            _client(server),
            {"Noc": 2},
            timeout_s=5.0,
            sleep=lambda _: None,
            clock=lambda: next(ticks),
        )
