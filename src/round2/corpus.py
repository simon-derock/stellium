# Typed view of corpus.jsonl. The corpus is the only source of truth, so parsing is strict:
# a line without doc_id, title or text fails loudly instead of silently dropping a document.
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SOURCE_RECORD_PREFIX = "SYN-LA28-S"


@dataclass(frozen=True, slots=True)
class Doc:
    doc_id: str
    title: str
    text: str
    url: str | None
    wikidata_qid: str | None
    synthetic: bool
    approx_tokens: int

    @property
    def is_source_record(self) -> bool:
        # LA 2028 source records (scoreboards, decisions, blogs) carry their own Source and
        # Published lines and are weighed by the evidence court, not parsed as event articles.
        return self.doc_id.startswith(_SOURCE_RECORD_PREFIX)


def _doc_from_row(row: dict[str, Any], line_number: int) -> Doc:
    missing = [name for name in ("doc_id", "title", "text") if not row.get(name)]
    if missing:
        raise ValueError(f"corpus line {line_number} is missing {', '.join(missing)}")
    return Doc(
        doc_id=str(row["doc_id"]),
        title=str(row["title"]),
        text=str(row["text"]),
        url=row.get("url"),
        wikidata_qid=row.get("wikidata_qid"),
        synthetic=bool(row.get("synthetic", False)),
        approx_tokens=int(row.get("approx_tokens") or 0),
    )


def iter_corpus(path: Path) -> Iterator[Doc]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                yield _doc_from_row(json.loads(line), line_number)


def read_corpus(path: Path) -> list[Doc]:
    docs = list(iter_corpus(path))
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"duplicate doc_id {doc.doc_id}")
        seen.add(doc.doc_id)
    return docs


def file_sha256(path: Path) -> str:
    # Recorded in the run manifest so a reviewer can confirm which corpus produced the answers.
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
