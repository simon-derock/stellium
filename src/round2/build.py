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

from src.round2.clients import open_chat
from src.round2.corpus import Doc, file_sha256, read_corpus
from src.round2.events import parse_event
from src.round2.extract import RecordFacts, extract_records
from src.round2.graphdata import GraphData, build_graph, check_against_schema
from src.round2.llm import ChatClient, embed_model_from_env, model_from_env
from src.round2.load import recreate_schema, upload, wait_for_counts
from src.round2.queries import install_queries
from src.round2.querylog import QueryLog, utc_stamp
from src.round2.records import parse_record
from src.round2.schema import EDGES, VERTICES
from src.round2.tigergraph import TgSettings, TigerGraph
from src.round2.vectors import embed_sections, section_texts, vector_payloads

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


def read_records(
    docs: Sequence[Doc], env: Mapping[str, str], *, chat: ChatClient | None = None
) -> dict[str, RecordFacts]:
    # Cached readings are used as they are; the model is only called for a record whose text,
    # prompt or model changed since the cache was written.
    records = [record for doc in docs if (record := parse_record(doc)) is not None]
    events = [event for doc in docs if (event := parse_event(doc)) is not None and event.synthetic]
    if not records:
        return {}
    model = model_from_env(env, "extract")
    try:
        return extract_records(records, events, chat=chat, model=model)
    except RuntimeError:
        if chat is not None:
            raise
        _say("reading source records with the model (first build or changed records)")
        client = open_chat(env)
        try:
            return extract_records(records, events, chat=client, model=model)
        finally:
            client.close()


def read_vectors(
    graph: GraphData,
    env: Mapping[str, str],
    *,
    chat: ChatClient | None = None,
    cache_path: Path | None = None,
) -> dict[str, list[float]]:
    # Like read_records: the cache answers unchanged sections, the model embeds the rest. The
    # embedding model is STELLIUM_R2_EMBED_MODEL, and each model has its own cache file.
    texts = section_texts(graph)
    model = embed_model_from_env(env)
    try:
        return embed_sections(texts, chat, model=model, cache_path=cache_path, progress=_say)
    except RuntimeError:
        if chat is not None:
            raise
        client = open_chat(env)
        try:
            return embed_sections(texts, client, model=model, cache_path=cache_path, progress=_say)
        finally:
            client.close()


def run(
    corpus: Path,
    out: Path,
    env: Mapping[str, str],
    *,
    transport: httpx.BaseTransport | None = None,
    chat: ChatClient | None = None,
    vector_cache: Path | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    settings = TgSettings.from_env(env)
    docs = read_corpus(corpus)
    digest = file_sha256(corpus)
    facts = read_records(docs, env, chat=chat)
    graph = build_graph(docs, facts)
    check_against_schema(graph)
    expected = graph.counts()
    _say(f"{len(docs)} documents -> {sum(expected.values())} vertices and edges")
    vectors = read_vectors(graph, env, chat=chat, cache_path=vector_cache)
    _say(f"{len(vectors)} {embed_model_from_env(env)} section embeddings ready")

    # Each build starts its own log, so the file holds exactly the build that wrote the counts.
    log_path = out / "logs" / "build_query_log.jsonl"
    log_path.unlink(missing_ok=True)
    log = QueryLog(log_path)
    tg = TigerGraph(settings, log=log, transport=transport)
    try:
        with tg.tagged("build"):
            tg.wait_ready()
            recreate_schema(tg)
            _say(f"schema {settings.graph} created")
            upload(tg, graph, progress=_say)
            for label, payload in vector_payloads(vectors):
                tg.upsert(payload, label=label, vectors=len(payload["vertices"]["Section"]))
            _say(f"{len(vectors)} section embeddings loaded into the HNSW index")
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
