# Write the saved event catalog the API draws the canvas and docs counts from while TigerGraph is
# offline. It is built offline from the corpus parser, which the live graph was reconciled against
# on 2026-10-01 (scripts/reconcile_graph_attributes.py), through the same ingestion plan and the
# same EventCatalog.from_graph reader the live path uses. No pipeline answers from this file.
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.graph.mock import create_mock_graph_client
from src.ingest.batch_upsert import execute_ingestion, prepare_ingestion_plan
from src.linking import EventCatalog

DEFAULT_OUT = Path("src/api/event_catalog.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the saved event catalog")
    parser.add_argument("--corpus-path", default="hackathon-resources/corpus/corpus.jsonl")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    # A missing cache path keeps plan preparation from loading or generating any embeddings.
    plan = prepare_ingestion_plan(args.corpus_path, cache_path=Path("/nonexistent/embedding-cache"))
    client = create_mock_graph_client()
    execute_ingestion(client, plan)
    catalog = EventCatalog.from_graph(client.conn)
    rows = [asdict(record) for record in sorted(catalog.records, key=lambda r: r.event_id)]
    args.out.write_text(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(rows)} events to {args.out}")


if __name__ == "__main__":
    main()
