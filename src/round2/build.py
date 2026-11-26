# ./build.sh corpus.jsonl: corpus -> graph rows -> TigerGraph, then graph_counts.json.
# The build is a full rebuild every time (drop, create, load), so its result depends only on
# the corpus file and this code; the corpus hash is recorded next to the counts.
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

from src.round2.corpus import file_sha256, read_corpus
from src.round2.graphdata import build_graph, check_against_schema
from src.round2.load import recreate_schema, upload, wait_for_counts
from src.round2.queries import install_queries
from src.round2.querylog import QueryLog, utc_stamp
from src.round2.schema import EDGES, VERTICES
from src.round2.tigergraph import TgSettings, TigerGraph

DEFAULT_OUT = Path("submission/round2")


def graph_counts_document(
    graph_name: str, corpus: Path, digest: str, documents: int, counts: Mapping[str, int]
) -> dict[str, object]:
    vertices = {spec.name: counts.get(spec.name, 0) for spec in VERTICES}
    edges = {spec.name: counts.get(spec.name, 0) for spec in EDGES}
    return {
        "graph": graph_name,
        "corpus": {"file": corpus.name, "sha256": digest, "documents": documents},
        "vertices": vertices,
        "edges": edges,
        "totals": {"vertices": sum(vertices.values()), "edges": sum(edges.values())},
        "counted_at": utc_stamp(datetime.now(UTC)),
    }


def _say(message: str) -> None:
    print(f"[build] {message}", flush=True)


def run(
    corpus: Path,
    out: Path,
    env: Mapping[str, str],
    *,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    docs = read_corpus(corpus)
    digest = file_sha256(corpus)
    graph = build_graph(docs)
    check_against_schema(graph)
    expected = graph.counts()
    _say(f"{len(docs)} documents -> {sum(expected.values())} vertices and edges")

    settings = TgSettings.from_env(env)
    log = QueryLog(out / "logs" / "build_query_log.jsonl")
    tg = TigerGraph(settings, log=log, transport=transport)
    try:
        with tg.tagged("build"):
            tg.wait_ready()
            recreate_schema(tg)
            _say(f"schema {settings.graph} created")
            upload(tg, graph, progress=_say)
            installed = install_queries(tg)
            _say(f"installed {len(installed)} queries: {', '.join(installed)}")
            counts = wait_for_counts(tg, expected)
    finally:
        tg.close()
        log.close()

    document = graph_counts_document(settings.graph, corpus, digest, len(docs), counts)
    out.mkdir(parents=True, exist_ok=True)
    (out / "graph_counts.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    _say(f"counts verified and written to {out / 'graph_counts.json'}")
    _say(f"done in {time.perf_counter() - started:.0f}s")
    return document


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the StelliumR2 graph from a corpus.")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        import dotenv

        dotenv.load_dotenv(".env")
    except ImportError:
        pass
    run(args.corpus, args.out, os.environ)
    return 0


if __name__ == "__main__":
    sys.exit(main())
