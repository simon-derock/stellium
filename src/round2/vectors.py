# Section embeddings for the semantic side of text search. Every section is embedded once
# (document title, heading and its whole body, up to the model's input limit) and cached by a
# hash of model, dimension and text, so a rebuild of an unchanged corpus makes no embedding call.
# The vectors are stored on Section vertices, where TigerGraph's HNSW index serves vectorSearch.
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from src.round2.graphdata import GraphData
from src.round2.llm import EMBED_DIMENSION, EMBED_MODEL, ChatClient
from src.round2.schema import VECTORS

CACHE_PATH = Path("data/round2/section_vectors.npz")  # embed-v4.0; other models name theirs
# gemini-embedding-2 reads 8,192 tokens, about 27,000 characters of this corpus; six sections
# are longer and are embedded from their start.
MAX_CHARS = 24_000
BATCH = 96
_WORKERS = 2
_SAVE_EVERY = 20
# Vectors are sent rounded: 5 decimals change cosine distances by well under 1e-4.
_DECIMALS = 5
# 300 vectors of 1,536 numbers make a request of about 4 MB.
_MAX_PAYLOAD_ITEMS = 300


def section_texts(graph: GraphData) -> dict[str, str]:
    titles = {doc: str(attrs.get("title", "")) for doc, attrs in graph.vertices["Document"].items()}
    out: dict[str, str] = {}
    for section_id, attrs in graph.vertices.get("Section", {}).items():
        body = str(attrs.get("body", "")).strip()
        if not body:
            continue
        title = titles.get(section_id.split("#", 1)[0], "")
        heading = str(attrs.get("heading", "")) or "Introduction"
        out[section_id] = f"{title} - {heading}\n{body[:MAX_CHARS]}"
    return out


def text_key(text: str, model: str = EMBED_MODEL, dimension: int = EMBED_DIMENSION) -> str:
    return hashlib.sha256(f"{model}|{dimension}|{text}".encode()).hexdigest()[:24]


def cache_path_for(model: str) -> Path:
    return (
        CACHE_PATH if model == EMBED_MODEL else CACHE_PATH.with_name(f"section_vectors.{model}.npz")
    )


def load_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path) as data:
        keys = [str(key) for key in data["keys"]]
        matrix = data["vectors"]
    return {key: matrix[row] for row, key in enumerate(keys)}


def save_cache(path: Path, cache: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(cache)
    matrix = np.stack([cache[key] for key in keys]).astype(np.float16) if keys else np.zeros((0,))
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, keys=np.array(keys), vectors=matrix)
    partial.replace(path)


def embed_sections(
    texts: Mapping[str, str],
    chat: ChatClient | None,
    *,
    model: str = EMBED_MODEL,
    cache_path: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, list[float]]:
    cache_path = cache_path or cache_path_for(model)
    keys = {section_id: text_key(text, model) for section_id, text in texts.items()}
    # Only vectors of the current sections are kept: entries for other texts or another
    # dimension would never be read again, and one file holds one dimension.
    wanted = set(keys.values())
    cache = {key: vector for key, vector in load_cache(cache_path).items() if key in wanted}
    todo = sorted(
        {keys[sid]: text for sid, text in texts.items() if keys[sid] not in cache}.items()
    )
    if todo:
        if chat is None:
            raise RuntimeError(f"{len(todo)} sections have no cached embedding")
        batches = [todo[start : start + BATCH] for start in range(0, len(todo), BATCH)]
        if progress:
            progress(f"embedding {len(todo)} sections in {len(batches)} requests")

        def one(batch: list[tuple[str, str]]) -> list[tuple[str, np.ndarray]]:
            result = chat.embed(
                [text for _, text in batch], input_type="search_document", model=model, patient=True
            )
            return [
                (key, np.asarray(vector, dtype=np.float16))
                for (key, _), vector in zip(batch, result.vectors, strict=True)
            ]

        with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
            for done, rows in enumerate(pool.map(one, batches), start=1):
                cache.update(rows)
                if done % _SAVE_EVERY == 0:
                    save_cache(cache_path, cache)
                    if progress:
                        progress(f"embedded {done}/{len(batches)} requests")
        save_cache(cache_path, cache)
    return {
        section_id: [round(float(x), _DECIMALS) for x in cache[key]]
        for section_id, key in keys.items()
    }


def vector_payloads(vectors: Mapping[str, list[float]]) -> Iterator[tuple[str, dict[str, Any]]]:
    spec = VECTORS[0]
    items = sorted(vectors.items())
    for number, start in enumerate(range(0, len(items), _MAX_PAYLOAD_ITEMS), start=1):
        batch = {
            vertex_id: {spec.name: {"value": vector}}
            for vertex_id, vector in items[start : start + _MAX_PAYLOAD_ITEMS]
        }
        yield f"{spec.vertex} {spec.name} #{number}", {"vertices": {spec.vertex: batch}}
