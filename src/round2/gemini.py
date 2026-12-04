# Gemini chat and embeddings for Round 2, called like CohereChat and returning the same results.
# Chat asks for JSON-schema output with temperature 0, a fixed seed and the model's lowest
# thinking level; thinking tokens are billed as output, so they are counted as output tokens.
# The key (GEMINI_COMPETITION_API_KEY, or GEMINI_API_KEY) travels in a request header, never in
# a URL, a log or an error message. Every call's cost is appended to a local ledger, and no call
# is made once the ledger reaches the spend cap.
from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from src.round2.llm import EMBED_DIMENSION, SEED, EmbedResult, LlmError, LlmResult, cost_usd

API = "https://generativelanguage.googleapis.com/v1beta/models"
KEY_NAMES = ("GEMINI_COMPETITION_API_KEY", "GEMINI_API_KEY")
CHAT_MODEL = "gemini-3.8-flash"
EMBED_MODEL = "gemini-embedding-2"
THINKING = "low"
LEDGER = Path.home() / ".cache" / "stellium" / "gemini_spend.jsonl"
SPEND_CAP_USD = 45.0
# maxOutputTokens counts thinking and answer together: room for thinking on top of the answer.
_THINKING_ROOM = 8_192
_RETRY = frozenset({429, 500, 502, 503, 504})
_ATTEMPTS = 8
_BATCH = 100
_ledger_lock = threading.Lock()


def gemini_key(env: Mapping[str, str]) -> str:
    for name in KEY_NAMES:
        value = env.get(name, "").strip()
        if value:
            return value
    raise LlmError("no Gemini key configured (GEMINI_COMPETITION_API_KEY, see .env.example)")


def spent_usd(ledger: Path = LEDGER) -> float:
    if not ledger.exists():
        return 0.0
    total = 0.0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        try:
            total += float(json.loads(line).get("usd", 0.0))
        except (ValueError, AttributeError):
            continue
    return total


def _document(text: str) -> str:
    # Section texts are "title – heading\nbody"; gemini-embedding-2 takes its task in the text.
    title, _, body = text.partition("\n")
    return f"title: {title.strip() or 'none'} | text: {body.strip()}"


def _query(text: str) -> str:
    return f"task: search result | query: {text}"


def _json(text: str) -> Any:
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    return json.loads(cleaned)


class GeminiChat:
    def __init__(
        self,
        env: Mapping[str, str] | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        timeout_s: float = 120.0,
        ledger: Path | None = LEDGER,
    ) -> None:
        env = os.environ if env is None else env
        self._key = gemini_key(env)
        self._http = httpx.Client(transport=transport, timeout=timeout_s)
        self._sleep = sleep
        self._ledger = ledger
        self._cap = float(env.get("GEMINI_SPEND_CAP_USD") or SPEND_CAP_USD)
        self._thinking = env.get("STELLIUM_R2_THINKING") or THINKING
        # priority answers in seconds even when the service is busy, at 1.8 times the price.
        self._tier = (env.get("GEMINI_SERVICE_TIER") or "standard").lower()

    def close(self) -> None:
        self._http.close()

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str = CHAT_MODEL,
        schema: Mapping[str, Any] | None = None,
        max_tokens: int = 800,
    ) -> LlmResult:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        config: dict[str, Any] = {
            "temperature": 0.0,
            "seed": SEED,
            "maxOutputTokens": max_tokens + _THINKING_ROOM,
            "thinkingConfig": {"thinkingLevel": self._thinking},
        }
        if schema is not None:
            config["responseMimeType"] = "application/json"
            config["responseJsonSchema"] = dict(schema)
        payload: dict[str, Any] = {
            "contents": [
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "parts": [{"text": m["content"]}],
                }
                for m in messages
                if m["role"] != "system"
            ],
            "generationConfig": config,
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if self._tier != "standard":
            payload["service_tier"] = self._tier
        started = time.perf_counter()
        body = self._post(f"{API}/{model}:generateContent", payload)
        usage = body.get("usageMetadata") or {}
        # The tier that actually served the call (priority can fall back to standard).
        served = str(usage.get("serviceTier") or "standard").lower()
        label = model if served in ("standard", "unspecified") else f"{model}@{served}"
        input_tokens = int(usage.get("promptTokenCount") or 0) + int(
            usage.get("toolUsePromptTokenCount") or 0
        )
        output_tokens = int(usage.get("candidatesTokenCount") or 0) + int(
            usage.get("thoughtsTokenCount") or 0
        )
        self._record(label, "chat", input_tokens, output_tokens)
        candidate = (body.get("candidates") or [{}])[0]
        text = "".join(
            str(part.get("text", ""))
            for part in (candidate.get("content") or {}).get("parts", [])
            if isinstance(part, Mapping) and not part.get("thought")
        )
        data: Any = None
        if schema is not None:
            try:
                data = _json(text)
            except json.JSONDecodeError as exc:
                reason = candidate.get("finishReason", "unknown")
                raise LlmError(f"model returned invalid JSON ({reason}): {text[:200]}") from exc
        return LlmResult(
            text=text,
            data=data,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            ms=round((time.perf_counter() - started) * 1000),
            model=label,
            key_alias="gemini",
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
        # input_type is search_query or search_document, as for Cohere; gemini-embedding-2 has
        # no task field, so the task is written into the text in the form Google documents.
        wrap = _query if input_type == "search_query" else _document
        started = time.perf_counter()
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), _BATCH):
            batch = texts[start : start + _BATCH]
            body = self._post(
                f"{API}/{model}:batchEmbedContents",
                {
                    "requests": [
                        {
                            "model": f"models/{model}",
                            "content": {"parts": [{"text": wrap(text)}]},
                            "outputDimensionality": dimension,
                        }
                        for text in batch
                    ]
                },
                patient=patient,
            )
            got = [
                [float(x) for x in item.get("values", [])] for item in body.get("embeddings", [])
            ]
            if len(got) != len(batch):
                raise LlmError(f"Gemini embed returned {len(got)} vectors for {len(batch)} texts")
            used = int((body.get("usageMetadata") or {}).get("promptTokenCount") or 0)
            self._record(model, "embed", used, 0)
            vectors += got
            tokens += used
        return EmbedResult(
            vectors=vectors,
            input_tokens=tokens,
            ms=round((time.perf_counter() - started) * 1000),
            model=model,
        )

    def _record(self, model: str, kind: str, input_tokens: int, output_tokens: int) -> None:
        if self._ledger is None:
            return
        line = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": model,
            "kind": kind,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "usd": round(cost_usd(model, input_tokens, output_tokens), 6),
        }
        with _ledger_lock:
            self._ledger.parent.mkdir(parents=True, exist_ok=True)
            with self._ledger.open("a", encoding="utf-8") as out:
                out.write(json.dumps(line) + "\n")

    def _clean(self, text: str) -> str:
        return text.replace(self._key, "<key>")[:300]

    def _post(self, url: str, payload: Mapping[str, Any], *, patient: bool = False) -> Any:
        if self._ledger is not None and (spent := spent_usd(self._ledger)) >= self._cap:
            raise LlmError(f"Gemini spend cap reached: ${spent:.2f} of ${self._cap:.2f}")
        last = "no attempt"
        for attempt in range(_ATTEMPTS * (3 if patient else 1)):
            try:
                response = self._http.post(
                    url, json=dict(payload), headers={"x-goog-api-key": self._key}
                )
            except httpx.TransportError as exc:
                last = type(exc).__name__
                self._sleep(min(2.0 * (attempt + 1), 20.0))
                continue
            if response.status_code in _RETRY:
                last = f"HTTP {response.status_code}"
                wait = 20.0 if response.status_code == 429 else 3.0
                self._sleep(min(wait * (attempt + 1), 60.0))
                continue
            if response.status_code != 200:
                raise LlmError(f"Gemini HTTP {response.status_code}: {self._clean(response.text)}")
            return response.json()
        raise LlmError(f"Gemini call failed after retries ({last})")
