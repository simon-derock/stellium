# Graph rows to TigerGraph: recreate the schema, upsert every vertex and then every edge in
# size-capped RESTPP batches, and confirm the live counts equal the counts built in memory.
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from src.round2.graphdata import EdgeRow, GraphData, Value
from src.round2.schema import EDGES, VERTICES, drop_graph_gsql, edge_type, schema_change_gsql
from src.round2.tigergraph import TigerGraph, TigerGraphError

# RESTPP accepts large bodies, but small batches keep one failure cheap to retry and to read.
MAX_BATCH_BYTES = 2_000_000
MAX_BATCH_ITEMS = 5_000

Payload = dict[str, Any]


def _wrap(attrs: Mapping[str, Value]) -> dict[str, dict[str, Value]]:
    return {name: {"value": value} for name, value in attrs.items()}


def _size(attrs: Mapping[str, Value]) -> int:
    return len(json.dumps(attrs, ensure_ascii=False)) + 64


def vertex_batches(graph: GraphData) -> Iterator[tuple[str, Payload]]:
    for spec in VERTICES:
        rows = graph.vertices.get(spec.name, {})
        batch: dict[str, Any] = {}
        size = 0
        number = 0
        for vertex_id, attrs in rows.items():
            batch[vertex_id] = _wrap(attrs)
            size += _size(attrs)
            if size >= MAX_BATCH_BYTES or len(batch) >= MAX_BATCH_ITEMS:
                number += 1
                yield f"{spec.name} vertices #{number}", {"vertices": {spec.name: batch}}
                batch, size = {}, 0
        if batch:
            number += 1
            yield f"{spec.name} vertices #{number}", {"vertices": {spec.name: batch}}


def _add_edge(edges: Payload, row: EdgeRow) -> None:
    targets = (
        edges.setdefault(row.source_type, {})
        .setdefault(row.source_id, {})
        .setdefault(row.kind, {})
        .setdefault(row.target_type, {})
    )
    attrs = _wrap(row.attrs)
    if edge_type(row.kind).discriminator:
        # Parallel edges between one pair go up as a list, one entry per discriminator value.
        targets.setdefault(row.target_id, []).append(attrs)
    else:
        targets[row.target_id] = attrs


def edge_batches(graph: GraphData) -> Iterator[tuple[str, Payload]]:
    by_kind: dict[str, list[EdgeRow]] = {}
    for row in graph.edges.values():
        by_kind.setdefault(row.kind, []).append(row)
    for spec in EDGES:
        edges: Payload = {}
        size = 0
        count = 0
        number = 0
        for row in by_kind.get(spec.name, []):
            _add_edge(edges, row)
            size += _size(row.attrs)
            count += 1
            if size >= MAX_BATCH_BYTES or count >= MAX_BATCH_ITEMS:
                number += 1
                yield f"{spec.name} edges #{number}", {"edges": edges}
                edges, size, count = {}, 0, 0
        if edges:
            number += 1
            yield f"{spec.name} edges #{number}", {"edges": edges}


def recreate_schema(tg: TigerGraph) -> None:
    # Dropping a graph that does not exist yet is the normal first build, not a failure.
    tg.gsql(drop_graph_gsql(tg.settings.graph), check=False)
    tg.gsql(schema_change_gsql(tg.settings.graph))


def upload(tg: TigerGraph, graph: GraphData, *, progress: Callable[[str], None]) -> None:
    for label, payload in [*vertex_batches(graph), *edge_batches(graph)]:
        summary = tg.upsert(payload, label=label)
        progress(
            f"{label}: {summary.get('accepted_vertices', 0)} vertices, "
            f"{summary.get('accepted_edges', 0)} edges"
        )


def live_counts(tg: TigerGraph) -> dict[str, int]:
    # Declared types only: TigerGraph also counts each reverse edge type separately.
    declared = {spec.name for spec in VERTICES} | {spec.name for spec in EDGES}
    counts: dict[str, int] = {}
    for function, key in (("stat_vertex_number", "v_type"), ("stat_edge_number", "e_type")):
        for row in tg.builtin(function):
            if isinstance(row, Mapping) and row.get(key) in declared:
                counts[str(row[key])] = int(row["count"])
    return counts


def wait_for_counts(
    tg: TigerGraph,
    expected: Mapping[str, int],
    *,
    timeout_s: float = 120.0,
    poll_s: float = 3.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, int]:
    # Statistics settle a moment after the last upsert; a count that never settles on the
    # expected value is a load bug and fails the build.
    deadline = clock() + timeout_s
    while True:
        counts = live_counts(tg)
        if all(counts.get(name, 0) == value for name, value in expected.items()):
            return {name: counts.get(name, 0) for name in expected}
        if clock() >= deadline:
            wrong = {
                name: (counts.get(name, 0), value)
                for name, value in expected.items()
                if counts.get(name, 0) != value
            }
            raise TigerGraphError(f"graph counts never matched (live, expected): {wrong}")
        sleep(poll_s)
