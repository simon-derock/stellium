# The client against a scripted HTTP transport: auth paths, error handling and the query log.
from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from src.round2.tigergraph import (
    TgSettings,
    TigerGraph,
    TigerGraphError,
    count_rows,
    gsql_failed,
)

Handler = Callable[[httpx.Request], httpx.Response]


def _settings(secret: str | None = None) -> TgSettings:
    return TgSettings("http://tg.local", "StelliumR2", "tigergraph", "pw", secret)


def _client(handler: Handler, secret: str | None = None) -> tuple[TigerGraph, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    ticks = itertools.count()
    start = datetime(2026, 11, 27, 10, 0, tzinfo=UTC)
    client = TigerGraph(
        _settings(secret),
        transport=httpx.MockTransport(record),
        wall=lambda: start + timedelta(milliseconds=10 * next(ticks)),
        perf=lambda: 0.0,
    )
    return client, seen


def _token_or(response: Handler) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/gsql/v1/tokens":
            return httpx.Response(200, json={"error": False, "token": "tok"})
        return response(request)

    return handler


def test_settings_from_env_defaults_and_requires_host() -> None:
    settings = TgSettings.from_env({"TG_HOST": "https://x.tgcloud.io/", "TG_PASSWORD": "p"})
    assert settings == TgSettings("https://x.tgcloud.io", "StelliumR2", "tigergraph", "p", None)
    with pytest.raises(TigerGraphError, match="TG_HOST"):
        TgSettings.from_env({})


def test_gsql_failure_markers() -> None:
    assert gsql_failed("Graph 'Nope' does not exist.")
    assert gsql_failed("Type Check Error in query broken (TYP-523)")
    assert gsql_failed("The graph Nope could not be dropped!")
    assert not gsql_failed("Local schema change succeeded.")
    assert not gsql_failed("Query installation summary: succeeded: 9, skipped: 0, failed: 0.")
    assert gsql_failed("Query installation summary: succeeded: 8, skipped: 0, failed: 1.")
    assert gsql_failed("Query installation failed.")


def test_count_rows_sums_printed_lists() -> None:
    assert count_rows([{"rows": [1, 2, 3]}, {"other": [4]}, {"scalar": 5}]) == 4
    assert count_rows(None) == 0


def test_gsql_uses_basic_auth_and_logs_the_first_line() -> None:
    client, seen = _client(lambda request: httpx.Response(200, text="Successfully created."))
    assert client.gsql("USE GRAPH StelliumR2\nls") == "Successfully created."
    assert seen[0].headers["Authorization"].startswith("Basic ")
    assert seen[0].content == b"USE GRAPH StelliumR2\nls"
    entry = client.log.entries[0]
    assert (entry.api, entry.query, entry.status, entry.error) == (
        "gsql",
        "USE GRAPH StelliumR2",
        200,
        None,
    )


def test_gsql_failure_raises_and_is_logged() -> None:
    client, _ = _client(lambda request: httpx.Response(200, text="Graph 'X' does not exist."))
    with pytest.raises(TigerGraphError, match="does not exist"):
        client.gsql("USE GRAPH X")
    assert client.log.entries[0].error is not None
    assert client.gsql("USE GRAPH X", check=False) == "Graph 'X' does not exist."


def test_installed_query_mints_token_once_and_logs_rows() -> None:
    def query(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tok"
        assert request.method == "POST" and not request.url.params
        assert json.loads(request.content) == {"year": 2024}
        return httpx.Response(200, json={"error": False, "results": [{"rows": [{"a": 1}, {}]}]})

    client, seen = _client(_token_or(query))
    with client.tagged("r2-pub-006"):
        assert client.run_query("golds_by_nation", {"year": 2024}) == [{"rows": [{"a": 1}, {}]}]
    client.run_query("golds_by_nation", {"year": 2024})
    assert [request.url.path for request in seen].count("/gsql/v1/tokens") == 1
    entry = client.log.entries[1]
    assert entry.endpoint == "/restpp/query/StelliumR2/golds_by_nation"
    assert (entry.rows, entry.tag, entry.params) == (2, "r2-pub-006", {"year": 2024})
    assert entry.started_at < entry.finished_at
    assert client.log.entries[2].tag is None


def test_secret_is_used_for_the_token_and_never_logged() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body == {"secret": "s3cret"}
        return httpx.Response(500, json={"error": True, "message": "The secret 's3cret' is bad"})

    client, _ = _client(handler, secret="s3cret")
    with pytest.raises(TigerGraphError, match="HTTP 500"):
        client.run_query("q", {})
    logged = json.dumps([entry.error for entry in client.log.entries])
    assert "s3cret" not in logged


def test_restpp_error_body_raises() -> None:
    client, _ = _client(
        _token_or(lambda request: httpx.Response(200, json={"error": True, "message": "bad"}))
    )
    with pytest.raises(TigerGraphError, match="bad"):
        client.run_query("q", {})


def test_upsert_is_strict_and_fails_on_skipped_edges() -> None:
    def upsert(request: httpx.Request) -> httpx.Response:
        assert request.url.params["vertex_must_exist"] == "true"
        body = json.loads(request.content)
        accepted = len(body.get("vertices", {}))
        summary: dict[str, object] = {"accepted_vertices": accepted, "accepted_edges": 0}
        if "edges" in body:
            summary |= {"skipped_edges": 1, "edge_vertices_not_exist": [{"v_id": "e9"}]}
        return httpx.Response(200, json={"error": False, "results": [summary]})

    client, _ = _client(_token_or(upsert))
    result = client.upsert({"vertices": {"Noc": {"JPN": {}}}}, label="nocs 1/1")
    assert result["accepted_vertices"] == 1
    assert client.log.entries[-1].rows == 1
    assert client.log.entries[-1].query == "nocs 1/1"
    with pytest.raises(TigerGraphError, match="skipped 1"):
        client.upsert({"edges": {"Noc": {}}}, label="medals 1/1")
    assert client.log.entries[-1].error is not None


def test_builtin_counts_rows_and_transport_errors_are_wrapped() -> None:
    counts = [{"v_type": "Event", "count": 3}, {"v_type": "Film", "count": 1}]
    client, _ = _client(
        _token_or(lambda request: httpx.Response(200, json={"error": False, "results": counts}))
    )
    assert client.builtin("stat_vertex_number") == counts
    assert client.log.entries[-1].rows == 2

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    offline, _ = _client(broken)
    with pytest.raises(TigerGraphError, match="ConnectError"):
        offline.gsql("ls")
    assert offline.log.entries[0].status is None
    client.close()


def test_vector_upserts_count_accepted_vectors_not_skips() -> None:
    # TigerGraph reports a vector written onto an existing vertex as accepted plus skipped.
    def upsert(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        count = len(body["vertices"]["Section"])
        written = count if "short" not in json.dumps(body) else count - 1
        summary = {"accepted_vertices": written, "skipped_vertices": count, "accepted_edges": 0}
        return httpx.Response(200, json={"error": False, "results": [summary]})

    client, _ = _client(_token_or(upsert))
    payload: dict[str, Any] = {"vertices": {"Section": {"A#s0": {}, "A#s1": {}}}}
    assert client.upsert(payload, label="vectors #1", vectors=2)["accepted_vertices"] == 2
    with pytest.raises(TigerGraphError, match="accepted 1 of 2 vectors"):
        client.upsert({"vertices": {"Section": {"short": {}, "B": {}}}}, label="v #2", vectors=2)
