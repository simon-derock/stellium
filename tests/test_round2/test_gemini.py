from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.round2 import clients
from src.round2.gemini import GeminiChat, spent_usd
from src.round2.llm import EmbedResult, LlmError, LlmResult

KEY = "test-gemini-key-0001"
Handler = Callable[[httpx.Request], httpx.Response]


def _chat(handler: Handler, ledger: Path, **env: str) -> tuple[GeminiChat, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    settings = {"GEMINI_COMPETITION_API_KEY": KEY, **env}
    chat = GeminiChat(
        settings, transport=httpx.MockTransport(record), sleep=lambda _: None, ledger=ledger
    )
    return chat, seen


def _reply(text: str, *, prompt: int = 120, answer: int = 30, thoughts: int = 50) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": prompt,
                "candidatesTokenCount": answer,
                "thoughtsTokenCount": thoughts,
            },
        },
    )


def test_chat_sends_the_key_in_a_header_and_counts_thinking_as_output(tmp_path: Path) -> None:
    chat, seen = _chat(lambda _: _reply('{"answer": "Lena Ostrova"}'), tmp_path / "ledger.jsonl")
    result = chat.chat(
        [
            {"role": "system", "content": "Answer from the evidence."},
            {"role": "user", "content": "Who won?"},
        ],
        model="gemini-3.8-flash",
        schema={"type": "object", "properties": {"answer": {"type": "string"}}},
        max_tokens=300,
    )
    request = seen[0]
    assert str(request.url).endswith("/models/gemini-3.8-flash:generateContent")
    assert KEY not in str(request.url)
    assert request.headers["x-goog-api-key"] == KEY
    body = json.loads(request.content)
    assert body["systemInstruction"] == {"parts": [{"text": "Answer from the evidence."}]}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Who won?"}]}]
    config = body["generationConfig"]
    assert config["temperature"] == 0.0 and config["seed"] == 2028
    assert config["thinkingConfig"] == {"thinkingLevel": "low"}
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"]["properties"]["answer"] == {"type": "string"}
    assert result.data == {"answer": "Lena Ostrova"}
    assert (result.input_tokens, result.output_tokens) == (120, 80)
    assert result.cost_usd == pytest.approx((120 * 0.75 + 80 * 3.75) / 1e6)
    assert spent_usd(tmp_path / "ledger.jsonl") == pytest.approx(result.cost_usd, abs=1e-6)


def test_embed_writes_the_task_into_the_text_and_asks_for_1536_dimensions(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        count = len(json.loads(request.content)["requests"])
        return httpx.Response(
            200,
            json={
                "embeddings": [{"values": [0.1] * 1536} for _ in range(count)],
                "usageMetadata": {"promptTokenCount": 7 * count},
            },
        )

    chat, seen = _chat(handler, tmp_path / "ledger.jsonl")
    query = chat.embed(["who won the bronze"], input_type="search_query")
    docs = chat.embed(["Athletics – Final\nThe result stood."] * 150, input_type="search_document")
    first = json.loads(seen[0].content)["requests"][0]
    assert first["content"]["parts"][0]["text"] == "task: search result | query: who won the bronze"
    assert first["outputDimensionality"] == 1536
    document = json.loads(seen[1].content)["requests"][0]["content"]["parts"][0]["text"]
    assert document == "title: Athletics – Final | text: The result stood."
    assert [len(json.loads(r.content)["requests"]) for r in seen[1:]] == [100, 50]
    assert (len(query.vectors[0]), query.input_tokens, len(docs.vectors)) == (1536, 7, 150)


def test_no_call_is_made_once_the_ledger_reaches_the_cap(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"usd": 3.0}) + "\n" + json.dumps({"usd": 2.5}) + "\n")
    chat, seen = _chat(lambda _: _reply("{}"), ledger, GEMINI_SPEND_CAP_USD="5")
    with pytest.raises(LlmError, match="spend cap"):
        chat.chat([{"role": "user", "content": "hi"}], model="gemini-3.8-flash")
    assert seen == []


def test_errors_never_carry_the_key_and_throttling_is_retried(tmp_path: Path) -> None:
    replies = iter(
        [httpx.Response(429, text="slow down"), httpx.Response(400, text=f"bad key {KEY}")]
    )
    chat, seen = _chat(lambda _: next(replies), tmp_path / "ledger.jsonl")
    with pytest.raises(LlmError) as raised:
        chat.chat([{"role": "user", "content": "hi"}], model="gemini-3.8-flash")
    assert len(seen) == 2
    assert KEY not in str(raised.value) and "<key>" in str(raised.value)


def test_a_missing_key_is_reported_by_name() -> None:
    with pytest.raises(LlmError, match="GEMINI_COMPETITION_API_KEY"):
        GeminiChat({}, ledger=None)


class _Fake:
    def __init__(self, env: Any) -> None:
        self.calls: list[tuple[str, str]] = []

    def chat(self, messages: Any, *, model: str, schema: Any = None, max_tokens: int = 0) -> Any:
        self.calls.append(("chat", model))
        return LlmResult("", None, 1, 1, 1, model, "fake")

    def embed(
        self, texts: Any, *, input_type: str, model: str, dimension: int, patient: bool
    ) -> Any:
        self.calls.append(("embed", model))
        return EmbedResult([[0.0]], 1, 1, model)

    def close(self) -> None:
        pass


def test_router_sends_gemini_models_to_gemini_without_a_cohere_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clients, "GeminiChat", _Fake)
    monkeypatch.setattr(clients, "CohereChat", lambda: pytest.fail("Cohere was opened"))
    router = clients.open_chat({"STELLIUM_R2_EMBED_MODEL": "gemini-embedding-2"})
    router.chat([{"role": "user", "content": "hi"}], model="gemini-4-hydrogen")
    router.embed(["hi"], input_type="search_query")
    gemini = router._gemini
    assert isinstance(gemini, _Fake)
    assert gemini.calls == [("chat", "gemini-4-hydrogen"), ("embed", "gemini-embedding-2")]


def test_a_priority_call_is_labelled_with_its_tier_and_priced_higher(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["service_tier"] == "priority"
        reply = _reply("{}", prompt=1000, answer=100, thoughts=0)
        body = json.loads(reply.content)
        body["usageMetadata"]["serviceTier"] = "priority"
        return httpx.Response(200, json=body)

    chat, _ = _chat(handler, tmp_path / "ledger.jsonl", GEMINI_SERVICE_TIER="priority")
    result = chat.chat([{"role": "user", "content": "hi"}], model="gemini-3.8-flash", schema={})
    assert result.model == "gemini-3.8-flash@priority"
    assert result.cost_usd == pytest.approx(1.8 * (1000 * 0.75 + 100 * 3.75) / 1e6)
