# Corpus reader for the Round 2 engine: typed rows, strict validation, source-record flag.
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from src.round2.corpus import file_sha256, read_corpus


def _write_corpus(tmp_path: Path, rows: Sequence[Mapping[str, object]]) -> Path:
    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_read_corpus_types_fields_and_flags_source_records(tmp_path: Path) -> None:
    path = _write_corpus(
        tmp_path,
        [
            {"doc_id": "Q1", "title": "A", "text": "x", "approx_tokens": 3},
            {"doc_id": "SYN-LA28-S001", "title": "B", "text": "y", "synthetic": True},
        ],
    )
    docs = read_corpus(path)
    assert [doc.doc_id for doc in docs] == ["Q1", "SYN-LA28-S001"]
    assert docs[0].approx_tokens == 3 and not docs[0].synthetic
    assert docs[1].is_source_record and not docs[0].is_source_record
    assert len(file_sha256(path)) == 64


def test_read_corpus_rejects_missing_fields_and_duplicates(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="line 1 is missing text"):
        read_corpus(_write_corpus(tmp_path, [{"doc_id": "Q1", "title": "A"}]))
    duplicate = [{"doc_id": "Q1", "title": "A", "text": "x"}] * 2
    with pytest.raises(ValueError, match="duplicate doc_id Q1"):
        read_corpus(_write_corpus(tmp_path, duplicate))
