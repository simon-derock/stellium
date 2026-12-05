# Cohere chat for Round 2: one synchronous call per planner, composer or extraction step, with
# JSON-schema output, temperature 0 and a fixed seed so a rerun asks the model the same way.
# Keys come from the shared tiered pool (COHERE_KEY_TIERS); a throttled key hands the request
# to the next one, a spent or rejected key is parked for the rest of the process. Gemini models
# (src/round2/gemini.py) are called the same way and return the same results.
from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from src.credentials import (
    available_cohere_keys,
    cohere_keys,
    is_monthly_cap,
    live_key_count,
    park_exhausted_key,
    record_key_call,
    rest_key,
)

CHAT_URL = "https://api.cohere.com/v2/chat"
EMBED_URL = "https://api.cohere.com/v2/embed"
DEFAULT_MODEL = "command-a-03-2025"
EMBED_MODEL = "embed-v4.0"
# Both embedding models are trained Matryoshka-style; 1,536 dimensions keep finer detail than the
# 512 used before and the vectors still fit the repository (gemini-embedding-2 tops out at 3,072).
EMBED_DIMENSION = 1536
SEED = 2028
# Gemini answers since 4 December 2026: the Cohere trial keys reached their monthly cap, and the
# organisers gave every team a Gemini key. gemini-3.8-flash tied the best accuracy of the Gemini
# models tried on the public questions at a third of command-a's cost, and gemini-4-neon judges
# accuracy so the answering model never grades itself. Record readings at build time stay with
# command-a: they are cached in data/round2/record_extractions.json, so a build calls no model.
ROLE_MODELS: Mapping[str, str] = {
    "planner": "gemini-3.8-flash",
    "composer": "gemini-3.8-flash",
    "judge": "gemini-4-neon",
    "extract": DEFAULT_MODEL,
}
DEFAULT_EMBED_MODEL = "gemini-embedding-2"
# USD per million tokens (input, output), from Cohere's published price list.
PRICES: Mapping[str, tuple[float, float]] = {
    "command-a-03-2025": (2.50, 10.00),
    "command-r-plus-08-2024": (2.50, 10.00),
    "command-r-08-2024": (0.15, 0.60),
    "command-r7b-12-2024": (0.0375, 0.15),
    "embed-v4.0": (0.12, 0.0),
    # Gemini API paid tier, standard rates in December 2026; output includes thinking tokens.
    # gemini-3.8-flash rises to (1.50, 7.50) on 1 January 2027.
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-embedding-2": (0.20, 0.0),
}
_RETRY_ELSEWHERE = frozenset({429, 500, 502, 503, 504})
_MAX_ATTEMPTS = 12


class LlmError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class LlmResult:
    text: str
    data: Any
    input_tokens: int
    output_tokens: int
    ms: int
    model: str
    key_alias: str

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.model, self.input_tokens, self.output_tokens)


@dataclass(frozen=True, slots=True)
class EmbedResult:
    vectors: list[list[float]]
    input_tokens: int
    ms: int
    model: str

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.model, self.input_tokens, 0)


# Gemini service tiers relative to standard; a trace names a non-standard tier as model@tier.
TIER_PRICE_FACTORS: Mapping[str, float] = {"priority": 1.8, "flex": 0.5}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    base, _, tier = model.partition("@")
    price_in, price_out = PRICES.get(base, PRICES[DEFAULT_MODEL])
    factor = TIER_PRICE_FACTORS.get(tier, 1.0)
    return factor * (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def model_from_env(env: Mapping[str, str], role: str) -> str:
    # STELLIUM_R2_MODEL_<ROLE> overrides one role, STELLIUM_R2_MODEL all of them.
    return (
        env.get(f"STELLIUM_R2_MODEL_{role.upper()}")
        or env.get("STELLIUM_R2_MODEL")
        or ROLE_MODELS.get(role, DEFAULT_MODEL)
    )


def embed_model_from_env(env: Mapping[str, str]) -> str:
    # Queries must be embedded by the model that embedded the sections in the graph.
    return env.get("STELLIUM_R2_EMBED_MODEL") or DEFAULT_EMBED_MODEL


def is_gemini(model: str) -> bool:
    return model.startswith("gemini-")


class ChatClient(Protocol):
    # What the agent, the baselines, the build and the judge need from a model client.
    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str = ...,
        schema: Mapping[str, Any] | None = ...,
        max_tokens: int = ...,
    ) -> LlmResult: ...

    def embed(
        self,
        texts: Sequence[str],
        *,
        input_type: str,
        model: str = ...,
        dimension: int = ...,
        patient: bool = ...,
    ) -> EmbedResult: ...

    def close(self) -> None: ...


def _text_of(body: Mapping[str, Any]) -> str:
    content = body.get("message", {}).get("content", [])
    return "".join(
        str(part.get("text", ""))
        for part in content
        if isinstance(part, Mapping) and part.get("type") == "text"
    )


def _tokens(body: Mapping[str, Any]) -> tuple[int, int]:
    # Billed units are what Cohere charges for and what we report.
    usage = body.get("usage", {})
    billed = usage.get("billed_units", {}) or {}
    raw = usage.get("tokens", {}) or {}
    return (
        int(billed.get("input_tokens") or raw.get("input_tokens") or 0),
        int(billed.get("output_tokens") or raw.get("output_tokens") or 0),
    )


class CohereChat:
    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        keys: Callable[[], Sequence[tuple[str, str]]] = available_cohere_keys,
        sleep: Callable[[float], None] = time.sleep,
        timeout_s: float = 90.0,
    ) -> None:
        self._http = httpx.Client(transport=transport, timeout=timeout_s)
        self._keys = keys
        self._sleep = sleep
        self._cursor = 0

    def close(self) -> None:
        self._http.close()

    def _next_key(self) -> tuple[str, str]:
        keys = list(self._keys())
        if not keys:
            if cohere_keys():
                raise LlmError("every configured Cohere key is spent or rejected")
            raise LlmError("no Cohere key configured (see COHERE_KEY_TIERS in .env.example)")
        alias, key = keys[self._cursor % len(keys)]
        self._cursor += 1
        return alias, key

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str = DEFAULT_MODEL,
        schema: Mapping[str, Any] | None = None,
        max_tokens: int = 800,
    ) -> LlmResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [dict(message) for message in messages],
            "temperature": 0.0,
            "seed": SEED,
            "max_tokens": max_tokens,
        }
        if schema is not None:
            payload["response_format"] = {"type": "json_object", "json_schema": dict(schema)}
        started = time.perf_counter()
        alias, body = self._post(CHAT_URL, payload, "chat")
        text = _text_of(body)
        data: Any = None
        if schema is not None:
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise LlmError(f"model returned invalid JSON: {text[:200]}") from exc
        input_tokens, output_tokens = _tokens(body)
        return LlmResult(
            text=text,
            data=data,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            ms=round((time.perf_counter() - started) * 1000),
            model=model,
            key_alias=alias,
        )

    def embed(
        self,
        texts: Sequence[str],
        *,
        input_type: str,
        model: str = EMBED_MODEL,
        dimension: int = EMBED_DIMENSION,
        patient: bool = False,
    ) -> EmbedResult:
        # One request of at most 96 texts; input_type is search_document or search_query. A
        # bulk build is patient: when every key is throttled it waits out the rate window.
        payload = {
            "model": model,
            "input_type": input_type,
            "embedding_types": ["float"],
            "output_dimension": dimension,
            "truncate": "END",
            "texts": list(texts),
        }
        started = time.perf_counter()
        _, body = self._post(EMBED_URL, payload, "embed", patient=patient)
        vectors = (body.get("embeddings") or {}).get("float") or []
        if len(vectors) != len(texts):
            raise LlmError(f"Cohere embed returned {len(vectors)} vectors for {len(texts)} texts")
        billed = (body.get("meta") or {}).get("billed_units") or {}
        return EmbedResult(
            vectors=[[float(x) for x in vector] for vector in vectors],
            input_tokens=int(billed.get("input_tokens") or 0),
            ms=round((time.perf_counter() - started) * 1000),
            model=model,
        )

    def _post(
        self, url: str, payload: Mapping[str, Any], kind: str, *, patient: bool = False
    ) -> tuple[str, Any]:
        last = "no attempt"
        attempts = _MAX_ATTEMPTS * (5 if patient else 1)
        for attempt in range(attempts):
            alias, key = self._next_key()
            try:
                response = self._http.post(
                    url, json=dict(payload), headers={"Authorization": f"Bearer {key}"}
                )
            except httpx.TransportError as exc:
                last = type(exc).__name__
                rest_key(key, 10.0)
                continue
            record_key_call(key, kind, response.status_code, response.headers)
            if is_monthly_cap(response.status_code, response.text) or response.status_code in (
                401,
                403,
            ):
                park_exhausted_key(key)
                last = f"HTTP {response.status_code} (key parked)"
                continue
            if response.status_code in _RETRY_ELSEWHERE:
                rest_key(key, 30.0 if response.status_code == 429 else 5.0)
                last = f"HTTP {response.status_code}"
                # Every key throttled at once: wait for the per-minute window to move on.
                if attempt + 1 >= max(1, live_key_count()):
                    self._sleep(60.0 if patient else min(2.0 * (attempt + 1), 15.0))
                continue
            if response.status_code != 200:
                raise LlmError(f"Cohere HTTP {response.status_code}: {response.text[:200]}")
            return alias, response.json()
        raise LlmError(f"Cohere {kind} failed after {attempts} attempts ({last})")
