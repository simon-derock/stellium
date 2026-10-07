# Mock-based contract tests for graph DDL, upsert mapping, and parameterized queries.
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

from src.graph import GraphClient
from src.models import Chunk, ParsedInbox


def test_graph_schema_setup_and_query_installation() -> None:
    connection = MagicMock()
    client = GraphClient(conn=connection)

    client.setup_schema()
    client.setup_bitemporal_schema()
    client.install_queries()

    assert connection.gsql.call_count == 10
    ddl_statements = [call.args[0] for call in connection.gsql.call_args_list]
    assert "CREATE GRAPH OlympicsGraph" in ddl_statements[0]
    assert "VECTOR ATTRIBUTE" in ddl_statements[1]
    assert "CONFLICTS_WITH" in ddl_statements[2]
    assert any("lower(e.name) LIKE" in statement for statement in ddl_statements)
    assert any("lower(e.sport) == lower(sport)" in statement for statement in ddl_statements)
    assert any("lower(e.gender) == lower(gender)" in statement for statement in ddl_statements)
    assert any("-(PRECEDES:p)-> Event:prior" in statement for statement in ddl_statements)
    assert "INSTALL QUERY" in ddl_statements[-1]


def test_graph_upserts_preserve_schema_fields_and_limits() -> None:
    connection = MagicMock()
    client = GraphClient(conn=connection)
    chunk = Chunk(
        chunk_id="Q1#0",
        doc_id="Q1",
        chunk_index=0,
        section_title="Results",
        text="t" * 8_001,
        raw_text="r" * 4_001,
    )
    infobox = ParsedInbox(
        event_name="Men's Marathon",
        year=2008,
        season="Summer",
        sport="Athletics",
        gender="Women",
        competitor_count=95,
    )

    client.upsert_chunks([chunk])
    client.upsert_chunk_embeddings("Q1#0", [0.25] * 1024)
    client.upsert_event("Q1", infobox, "Athletics at the 2008 Summer Olympics")
    client.upsert_conflict_edge("Q1", "Q2")
    client.upsert_temporal_edges("Q2", "Q1", None)

    chunk_attrs = connection.upsertVertices.call_args.args[1][0][1]
    assert len(chunk_attrs["text"]) == 8_000
    assert len(chunk_attrs["raw_text"]) == 4_000
    assert chunk_attrs["prev_chunk_id"] == ""
    assert connection.upsertVertex.call_args_list[0].args[2] == {"embedding": [0.25] * 1024}
    event_attrs = connection.upsertVertex.call_args_list[-1].args[2]
    assert event_attrs["year"] == 2008
    assert event_attrs["gender"] == "Women"
    assert event_attrs["competitor_count"] == 95
    assert connection.upsertEdge.call_count == 4


def test_graph_queries_pass_untrusted_values_only_as_parameters() -> None:
    connection = MagicMock()
    connection.runInstalledQuery.return_value = [{"events": ["matched event"]}]
    client = GraphClient(conn=connection)
    hostile_value = "Athletics' OR 1=1 --"

    client.run_aggregation(sport=hostile_value, year=2012, min_competitors=74)
    client.run_temporal(
        sport=hostile_value,
        event_name_fragment="marathon",
        current_year=2016,
        gender="Men",
    )
    client.run_superlative(sport=hostile_value, year=2008, order="desc", limit=2)
    client.run_multihop(venue_fragment=hostile_value, date_fragment="12 August 2012", year=2012)
    client.run_lookup(event_fragment=hostile_value, year=2004, gender="Women")

    calls = connection.runInstalledQuery.call_args_list
    assert [call.args[0] for call in calls] == [
        "get_event_aggregates",
        "get_preceding_event",
        "get_superlative_event",
        "get_event_by_venue_date",
        "get_event_attribute",
    ]
    assert calls[0].kwargs["params"]["sport"] == hostile_value
    assert calls[1].kwargs["params"]["sport"] == hostile_value
    assert calls[1].kwargs["params"]["gender"] == "men"
    assert calls[2].kwargs["params"]["sport"] == hostile_value
    assert calls[3].kwargs["params"]["venue_name_fragment"] == hostile_value
    assert calls[3].kwargs["params"]["target_date_fragment"] == "12 August"
    assert calls[3].kwargs["params"]["target_year"] == 2012
    assert calls[4].kwargs["params"]["event_name_fragment"] == hostile_value
    assert calls[4].kwargs["params"]["gender"] == "women"
    assert all("timeout" in call.kwargs for call in calls)


def test_generated_gsql_uses_bearer_auth_and_bounded_v4_endpoint() -> None:
    connection = MagicMock()
    connection._version_greater_than_4_0.return_value = True
    connection.gsUrl = "https://tigergraph.example"
    connection._post.return_value = [{"@@match_count": 5}]
    client = GraphClient(conn=connection)
    query = (
        "INTERPRET QUERY () FOR GRAPH OlympicsGraph { Events = {Event.*}; "
        "Matched = SELECT e FROM Events:e WHERE e.year == 2018 LIMIT 10; "
        "PRINT Matched[Matched.name]; }"
    )

    result = client.run_generated_gsql(query)

    connection._post.assert_called_once_with(
        "https://tigergraph.example/gsql/v1/queries/interpret",
        authMode="token",
        headers={"Content-Type": "text/plain", "GSQL-TIMEOUT": "15000"},
        data=query,
    )
    connection.runInterpretedQuery.assert_not_called()
    assert result["rows"] == [{"@@match_count": 5}]


def test_generated_gsql_normalizes_single_quotes_before_execution() -> None:
    connection = MagicMock()
    connection._version_greater_than_4_0.return_value = True
    connection.gsUrl = "https://tigergraph.example"
    event_name = "Fencing at the 2008 Summer Olympics – Men's épée"
    connection._post.return_value = [
        {
            "Ranked": [
                {
                    "v_id": "Q2570052",
                    "v_type": "Event",
                    "attributes": {
                        "Ranked.name": event_name,
                        "Ranked.competitor_count": 41,
                    },
                }
            ]
        }
    ]
    client = GraphClient(conn=connection)
    query = (
        "INTERPRET QUERY () FOR GRAPH OlympicsGraph { Events = {Event.*}; "
        "Matched = SELECT e FROM Events:e WHERE lower(e.sport) == 'fencing' "
        "AND e.year == 2008 LIMIT 10; PRINT Matched[Matched.name]; }"
    )

    result = client.run_generated_gsql(query)

    assert result["quotes_normalized"]
    assert connection._post.call_args.kwargs["data"].find('== "fencing"') >= 0
    assert result["event_candidates"] == [{"name": event_name, "competitor_count": 41}]


def test_multihop_relaxes_venue_fragment_only_after_empty_result() -> None:
    connection = MagicMock()
    connection.runInstalledQuery.side_effect = [
        [{"events": [], "gold_athletes": []}],
        [{"events": [], "gold_athletes": []}],
        [{"events": ["Judo event"], "gold_athletes": ["Athlete"]}],
    ]
    client = GraphClient(conn=connection)

    result = client.run_multihop(
        venue_fragment="Beijing Science and Technology University Gymnasium",
        date_fragment="August 12, 2008",
        year=2008,
    )

    assert result["events"] == ["Judo event"]
    assert result["gold_athletes"] == ["Athlete"]
    calls = connection.runInstalledQuery.call_args_list
    assert [call.kwargs["params"]["venue_name_fragment"] for call in calls] == [
        "Beijing Science and Technology University Gymnasium",
        "Beijing Science and Technology University",
        "Beijing Science and Technology",
    ]
    assert all(call.kwargs["params"]["target_date_fragment"] == "August 12" for call in calls)
    assert all(call.kwargs["params"]["target_year"] == 2008 for call in calls)


def test_multihop_does_not_broaden_without_date_or_year_constraints() -> None:
    connection = MagicMock()
    connection.runInstalledQuery.return_value = [{"events": []}]
    client = GraphClient(conn=connection)

    client.run_multihop(venue_fragment="Beijing Science and Technology University Gymnasium")

    assert connection.runInstalledQuery.call_count == 1


def test_multihop_with_no_constraints_skips_graph_query() -> None:
    connection = MagicMock()
    client = GraphClient(conn=connection)

    result = client.run_multihop()

    assert result["events"] == []
    assert result["gold_athletes"] == []
    assert result["gold_doc_ids"] == []
    connection.runInstalledQuery.assert_not_called()


def test_multihop_with_year_only_skips_graph_query() -> None:
    connection = MagicMock()
    client = GraphClient(conn=connection)

    result = client.run_multihop(year=2012)

    assert result["events"] == []
    connection.runInstalledQuery.assert_not_called()


def test_multihop_discards_unbounded_graph_results() -> None:
    connection = MagicMock()
    connection.runInstalledQuery.return_value = [
        {
            "events": [f"Event {index}" for index in range(21)],
            "gold_athletes": [f"Athlete {index}" for index in range(21)],
            "gold_doc_ids": [f"Q{index}" for index in range(21)],
        }
    ]
    client = GraphClient(conn=connection)

    result = client.run_multihop(venue_fragment="Olympic Stadium", year=2012)

    assert result["events"] == []
    assert result["gold_athletes"] == []
    assert result["gold_doc_ids"] == []


def test_lookup_without_event_fragment_skips_graph_query() -> None:
    connection = MagicMock()
    client = GraphClient(conn=connection)

    result = client.run_lookup(year=2012)

    assert result["events"] == []
    assert result["gold_doc_ids"] == []
    connection.runInstalledQuery.assert_not_called()


def test_multihop_omits_parenthetical_date_stage_annotations() -> None:
    connection = MagicMock()
    connection.runInstalledQuery.return_value = [{"events": ["Swimming event"]}]
    client = GraphClient(conn=connection)

    client.run_multihop(
        venue_fragment="Olympic Aquatic Centre",
        date_fragment="August 14 (heats & final)",
        year=2004,
    )

    call = connection.runInstalledQuery.call_args
    assert call.kwargs["params"]["target_date_fragment"] == "August 14"


def test_graph_gender_filters_normalize_possessive_question_forms() -> None:
    connection = MagicMock()
    connection.runInstalledQuery.return_value = [{}]
    client = GraphClient(conn=connection)

    client.run_temporal(gender="Women’s")
    client.run_lookup(event_fragment="foil", gender="Men's")

    calls = connection.runInstalledQuery.call_args_list
    assert calls[0].kwargs["params"]["gender"] == "women"
    assert calls[1].kwargs["params"]["gender"] == "men"


def test_vector_search_converts_distance_to_similarity() -> None:
    connection = MagicMock()
    connection.runInstalledQuery.return_value = [
        {
            "TopChunks": [
                {
                    "v_id": "Q1#0",
                    "attributes": {"TopChunks.chunk_id": "Q1#0"},
                },
                {"chunk_id": "Q2#1"},
            ]
        },
        {"@@distances": {"Q1#0": 0.2, "Q2#1": 0.7}},
    ]
    client = GraphClient(conn=connection)

    results = client.vector_search([0.1] * 1024, top_k=2)

    assert results == [
        ("Q1#0", 0.8),
        ("Q2#1", 0.30000000000000004),
    ]
    assert connection.runInstalledQuery.call_args.kwargs["params"]["top_k"] == 2


def test_vector_search_sorts_hits_by_similarity_instead_of_graph_row_order() -> None:
    connection = MagicMock()
    connection.runInstalledQuery.return_value = [
        {
            "TopChunks": [
                {"chunk_id": "Q_LOW#0"},
                {"chunk_id": "Q_HIGH#0"},
            ]
        },
        {"@@distances": {"Q_LOW#0": 0.6, "Q_HIGH#0": 0.1}},
    ]
    client = GraphClient(conn=connection)

    results = client.vector_search([0.1] * 1024, top_k=2)

    assert results == [("Q_HIGH#0", 0.9), ("Q_LOW#0", 0.4)]


def test_wait_for_graph_ready_polls_through_workspace_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests

    from src.graph import wait_for_graph_ready

    statuses = iter([503, 502, 200])
    calls: list[str] = []

    class _Response:
        text = "Starting workspace"

        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

    def fake_get(url: str, timeout: float) -> _Response:
        calls.append(url)
        return _Response(next(statuses))

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr("src.graph.time.sleep", lambda _: None)

    wait_for_graph_ready("https://graph.example/", timeout_s=60.0, poll_interval_s=1.0)

    assert calls == ["https://graph.example/api/ping"] * 3


def test_a_workspace_that_cannot_start_fails_at_once_and_stays_offline_briefly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests

    import src.graph as graph_module
    from src.graph import GraphOffline, graph_offline, wait_for_graph_ready

    monkeypatch.setattr(graph_module, "_offline_until", 0.0)
    calls: list[str] = []

    class _Refused:
        status_code = 500
        text = "<h1>Failed to start workspace</h1><p>Payment validation failed</p>"

    def refused(url: str, timeout: float) -> _Refused:
        calls.append(url)
        return _Refused()

    monkeypatch.setattr(requests, "get", refused)
    monkeypatch.setattr("src.graph.time.sleep", lambda _: pytest.fail("must not poll"))

    with pytest.raises(GraphOffline):
        wait_for_graph_ready("https://graph.example", timeout_s=180.0)
    assert graph_offline()
    # Within the hold, neither the readiness check nor a read touches the network again.
    with pytest.raises(GraphOffline):
        wait_for_graph_ready("https://graph.example", timeout_s=180.0)
    client = graph_module.GraphClient(conn=MagicMock())
    with pytest.raises(GraphOffline):
        client.ping()
    client.conn.getVertexCount.assert_not_called()
    assert calls == ["https://graph.example/api/ping"]


def test_wait_for_graph_ready_fails_closed_after_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    from src.graph import wait_for_graph_ready

    def unreachable(url: str, timeout: float) -> None:
        raise requests.ConnectionError("unreachable")

    monkeypatch.setattr(requests, "get", unreachable)
    with pytest.raises(RuntimeError, match="did not become ready"):
        wait_for_graph_ready("https://graph.example", timeout_s=0.0, poll_interval_s=1.0)


def test_reads_reconnect_once_after_a_stale_token(monkeypatch: pytest.MonkeyPatch) -> None:
    graph_module = sys.modules[GraphClient.__module__]
    stale = MagicMock()
    stale.runInstalledQuery.side_effect = RuntimeError("User authentication failed")
    fresh = MagicMock()
    fresh.runInstalledQuery.return_value = [{"match_count": 3, "events": [], "gold_doc_ids": []}]
    monkeypatch.setattr(graph_module, "connect", lambda: fresh)
    client = GraphClient(conn=stale)

    result = client.run_aggregation(sport="Rowing", year=2008, min_competitors=10)

    assert result["count"] == 3
    assert client.conn is fresh
    assert stale.runInstalledQuery.call_count == 1


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Cannot parse json: <html><title>Starting workspace</title></html>"),
        RuntimeError("502 Server Error: Bad Gateway for url: https://graph.example/restpp"),
    ],
)
def test_reads_wait_for_a_resuming_workspace_then_retry_once(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    graph_module = sys.modules[GraphClient.__module__]
    waking = MagicMock(host="https://graph.example")
    waking.runInstalledQuery.side_effect = error
    fresh = MagicMock()
    fresh.runInstalledQuery.return_value = [{"match_count": 2, "events": [], "gold_doc_ids": []}]
    waited = MagicMock(return_value=12.0)
    monkeypatch.setattr(graph_module, "wait_for_graph_ready", waited)
    monkeypatch.setattr(graph_module, "connect", lambda: fresh)
    client = GraphClient(conn=waking)

    result = client.run_aggregation(sport="Rowing", year=2008, min_competitors=10)

    assert result["count"] == 2
    assert waited.call_args.args == ("https://graph.example",)
    assert client.conn is fresh


def test_a_workspace_that_never_resumes_surfaces_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_module = sys.modules[GraphClient.__module__]
    waking = MagicMock(host="https://graph.example")
    waking.runInstalledQuery.side_effect = RuntimeError("Starting workspace")
    reconnect = MagicMock()
    monkeypatch.setattr(
        graph_module,
        "wait_for_graph_ready",
        MagicMock(side_effect=RuntimeError("did not become ready")),
    )
    monkeypatch.setattr(graph_module, "connect", reconnect)

    with pytest.raises(RuntimeError, match="did not become ready"):
        GraphClient(conn=waking).run_aggregation(sport="Rowing")
    reconnect.assert_not_called()


def test_other_graph_errors_are_raised_without_reconnecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_module = sys.modules[GraphClient.__module__]
    broken = MagicMock()
    broken.runInstalledQuery.side_effect = RuntimeError("query timed out")
    reconnect = MagicMock()
    monkeypatch.setattr(graph_module, "connect", reconnect)

    with pytest.raises(RuntimeError, match="timed out"):
        GraphClient(conn=broken).run_aggregation(sport="Rowing")
    reconnect.assert_not_called()


def test_mock_connections_never_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.graph.mock import MockTigerGraphConnection

    graph_module = sys.modules[GraphClient.__module__]
    conn = MockTigerGraphConnection()
    monkeypatch.setattr(
        conn, "runInstalledQuery", MagicMock(side_effect=RuntimeError("authentication failed"))
    )
    reconnect = MagicMock()
    monkeypatch.setattr(graph_module, "connect", reconnect)

    with pytest.raises(RuntimeError):
        GraphClient(conn=conn).run_aggregation(sport="Rowing")
    reconnect.assert_not_called()
