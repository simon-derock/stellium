# Structural checks on the declared schema: these catch a broken DDL before it reaches TigerGraph.
from __future__ import annotations

import pytest

from src.round2.schema import (
    ATTRIBUTE_TYPES,
    EDGES,
    GRAPH_NAME,
    VERTICES,
    VertexType,
    drop_graph_gsql,
    edge_type,
    schema_change_gsql,
    vertex_type,
)

# GSQL reserved words that could plausibly be chosen as attribute names.
_RESERVED = frozenset(
    (
        "accum add all and any as asc avg bag between bool by case count datetime default delete "
        "desc do double drop edge else end file filter float for foreach from graph group having "
        "if in index insert int interval into is job key like limit list load log map max min not "
        "null offset on or order primary print query range return run select set string sum "
        "target then to true false type uint union update upsert using values vertex when where "
        "while with"
    ).split()
)


def test_type_names_are_unique() -> None:
    names = [vertex.name for vertex in VERTICES] + [edge.name for edge in EDGES]
    assert len(names) == len(set(names))


def test_every_edge_endpoint_is_a_declared_vertex() -> None:
    declared = {vertex.name for vertex in VERTICES}
    for edge in EDGES:
        for source, target in edge.pairs:
            assert source in declared and target in declared, edge.name


@pytest.mark.parametrize("vertex", VERTICES, ids=lambda vertex: vertex.name)
def test_vertex_attributes_are_typed_and_safe(vertex: VertexType) -> None:
    assert vertex_type(vertex.name) is vertex
    names = [vertex.key] + [attr.name for attr in vertex.attrs]
    assert len(names) == len(set(names))
    for attr in vertex.attrs:
        assert attr.type in ATTRIBUTE_TYPES, attr
        assert attr.name.casefold() not in _RESERVED, attr


def test_edge_attributes_are_typed_safe_and_discriminators_exist() -> None:
    for edge in EDGES:
        names = {attr.name for attr in edge.attrs}
        assert set(edge.discriminator) <= names, edge.name
        for attr in edge.attrs:
            assert attr.type in ATTRIBUTE_TYPES, attr
            assert attr.name.casefold() not in _RESERVED, attr


def test_schema_job_declares_every_type_once() -> None:
    ddl = schema_change_gsql()
    assert ddl.startswith(f"CREATE GRAPH {GRAPH_NAME}()\n")
    for vertex in VERTICES:
        assert ddl.count(f"ADD VERTEX {vertex.name} (") == 1
    for edge in EDGES:
        assert ddl.count(f"ADD DIRECTED EDGE {edge.name} (") == 1
    assert "RUN SCHEMA_CHANGE JOB stellium_r2_schema" in ddl


def test_multi_pair_edge_and_discriminator_render() -> None:
    ddl = schema_change_gsql()
    assert (
        "ADD DIRECTED EDGE IN_SPORT (FROM Event, TO Sport | FROM EventSeries, TO Sport)"
        ' WITH REVERSE_EDGE="reverse_IN_SPORT";'
    ) in ddl
    assert (
        "ADD DIRECTED EDGE WON (FROM Athlete, TO Event, DISCRIMINATOR(colour STRING, slot INT),"
        ' noc STRING) WITH REVERSE_EDGE="reverse_WON";'
    ) in ddl


def test_vertex_renders_primary_id_as_attribute() -> None:
    assert (
        "ADD VERTEX Venue (PRIMARY_ID venue_id STRING, name STRING)"
        ' WITH PRIMARY_ID_AS_ATTRIBUTE="true";'
    ) in schema_change_gsql()


def test_lookup_helpers_and_drop() -> None:
    assert edge_type("WON").reverse == "reverse_WON"
    assert vertex_type("Event").key == "event_id"
    with pytest.raises(KeyError):
        vertex_type("Nope")
    assert drop_graph_gsql("G") == "DROP GRAPH G CASCADE\n"


def test_vector_attributes_are_added_by_a_second_job() -> None:
    from src.round2.schema import VECTORS, schema_change_gsql

    gsql = schema_change_gsql()
    first, second = gsql.split("CREATE SCHEMA_CHANGE JOB stellium_r2_schema_vectors")
    assert "VECTOR" not in first
    assert 'ADD VECTOR ATTRIBUTE embedding (DIMENSION=1536, METRIC="COSINE");' in second
    assert {v.vertex for v in VECTORS} <= {vertex.name for vertex in VERTICES}
