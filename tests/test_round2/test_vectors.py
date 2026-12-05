# Section embeddings: what is embedded, the cache that spares a rebuild, and the upsert batches.
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.round2.graphdata import GraphData
from src.round2.vectors import (
    MAX_CHARS,
    embed_sections,
    section_texts,
    text_key,
    vector_payloads,
)
from tests.test_round2.fakechat import FakeChat


def _graph() -> GraphData:
    graph = GraphData()
    graph.vertex("Document", "D1", title="Splash (film)")
    graph.vertex("Section", "D1#s0", heading="", body="A mermaid story. " * 1_500, position=0)
    graph.vertex("Section", "D1#s1", heading="Cast", body="Tom Hanks", position=1)
    graph.vertex("Section", "D1#s2", heading="Empty", body="  ", position=2)
    return graph


def test_sections_are_embedded_with_title_and_heading_and_capped() -> None:
    texts = section_texts(_graph())
    assert set(texts) == {"D1#s0", "D1#s1"}
    assert texts["D1#s1"] == "Splash (film) - Cast\nTom Hanks"
    assert texts["D1#s0"].startswith("Splash (film) - Introduction\n")
    assert len(texts["D1#s0"]) == len("Splash (film) - Introduction\n") + MAX_CHARS


def test_cache_spares_the_second_build_and_keys_on_text(tmp_path: Path) -> None:
    cache = tmp_path / "v.npz"
    texts = section_texts(_graph())
    chat = FakeChat()
    first = embed_sections(texts, chat, cache_path=cache)
    again = FakeChat()
    assert embed_sections(texts, again, cache_path=cache) == first
    assert getattr(again, "embedded", []) == []
    assert text_key("a") != text_key("b") and text_key("a") == text_key("a")


def test_vector_payloads_put_each_vector_on_its_section() -> None:
    batches = list(vector_payloads({"D1#s0": [0.1, 0.2], "D1#s1": [0.3, 0.4]}))
    assert batches == [
        (
            "Section embedding #1",
            {
                "vertices": {
                    "Section": {
                        "D1#s0": {"embedding": {"value": [0.1, 0.2]}},
                        "D1#s1": {"embedding": {"value": [0.3, 0.4]}},
                    }
                }
            },
        )
    ]


def test_cache_drops_vectors_no_current_section_uses(tmp_path: Path) -> None:
    from src.round2.vectors import load_cache, save_cache

    cache = tmp_path / "v.npz"
    save_cache(cache, {"stale": np.zeros(2, dtype=np.float16)})
    texts = section_texts(_graph())
    embed_sections(texts, FakeChat(), cache_path=cache)
    assert "stale" not in load_cache(cache) and len(load_cache(cache)) == len(texts)
