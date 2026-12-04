# Cohere client against a scripted transport: payload, JSON mode, key rotation and failures.
from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from src import credentials
from src.round2.llm import CohereChat, LlmError, cost_usd, model_from_env

Handler = Callable[[httpx.Request], httpx.Response]


def _reply(text: str, tokens: tuple[int, int] = (120, 30)) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "message": {"content": [{"type": "text", "text": text}]},
            "usage": {"billed_units": {"input_tokens": tokens[0], "output_tokens": tokens[1]}},
        },
    )


@pytest.fixture(autouse=True)
def _fresh_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(credentials, "_exhausted", set())
    monkeypatch.setattr(credentials, "_resting", {})
    monkeypatch.setenv("CH_A", "key-a")
    monkeypatch.setenv("CH_B", "key-b")
    monkeypatch.setenv("COHERE_KEY_TIERS", "CH_A,CH_B")


def _chat(handler: Handler) -> tuple[CohereChat, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return CohereChat(transport=httpx.MockTransport(record), sleep=lambda _: None), seen


def test_json_mode_payload_and_parsed_result() -> None:
    chat, seen = _chat(lambda request: _reply('{"tool": "medal_leader"}'))
    schema = {"type": "object", "properties": {"tool": {"type": "string"}}}
    result = chat.chat([{"role": "user", "content": "q"}], model="command-a-03-2025", schema=schema)
    body = json.loads(seen[0].content)
    assert body["temperature"] == 0.0 and body["seed"] == 2028
    assert body["response_format"] == {"type": "json_object", "json_schema": schema}
    assert result.data == {"tool": "medal_leader"}
    assert (result.input_tokens, result.output_tokens) == (120, 30)
    assert result.cost_usd == pytest.approx((120 * 2.5 + 30 * 10) / 1e6)
    assert seen[0].headers["Authorization"] == "Bearer key-a"


def test_keys_rotate_across_calls() -> None:
    chat, seen = _chat(lambda request: _reply("ok"))
    chat.chat([{"role": "user", "content": "1"}])
    chat.chat([{"role": "user", "content": "2"}])
    assert [request.headers["Authorization"] for request in seen] == [
        "Bearer key-a",
        "Bearer key-b",
    ]


def test_throttled_key_hands_the_request_to_the_next() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers["Authorization"] == "Bearer key-a":
            return httpx.Response(429, json={"message": "too many requests per minute"})
        return _reply("ok")

    chat, seen = _chat(handler)
    assert chat.chat([{"role": "user", "content": "q"}]).key_alias == "CH_B"
    assert len(seen) == 2


def test_monthly_cap_parks_the_key_for_the_process() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers["Authorization"] == "Bearer key-a":
            return httpx.Response(429, json={"message": "limit of 1000 API calls / month"})
        return _reply("ok")

    chat, seen = _chat(handler)
    chat.chat([{"role": "user", "content": "q"}])
    chat.chat([{"role": "user", "content": "q"}])
    assert [request.headers["Authorization"] for request in seen][-1] == "Bearer key-b"
    assert credentials.parked_keys(["key-a"]) == {"key-a"}


def test_invalid_json_and_hard_errors_raise() -> None:
    chat, _ = _chat(lambda request: _reply("not json"))
    with pytest.raises(LlmError, match="invalid JSON"):
        chat.chat([{"role": "user", "content": "q"}], schema={"type": "object"})
    chat, _ = _chat(lambda request: httpx.Response(400, json={"message": "bad model"}))
    with pytest.raises(LlmError, match="HTTP 400"):
        chat.chat([{"role": "user", "content": "q"}])


def test_every_key_spent_is_reported() -> None:
    chat, _ = _chat(lambda request: httpx.Response(401, json={"message": "invalid api token"}))
    with pytest.raises(LlmError, match="spent or rejected"):
        chat.chat([{"role": "user", "content": "q"}])


def test_prices_and_model_overrides() -> None:
    assert cost_usd("command-r7b-12-2024", 1_000_000, 0) == pytest.approx(0.0375)
    env = {"STELLIUM_R2_MODEL": "command-r-08-2024", "STELLIUM_R2_MODEL_PLANNER": "x"}
    assert model_from_env(env, "planner") == "x"
    assert model_from_env(env, "composer") == "command-r-08-2024"
    assert model_from_env({}, "planner") == "gemini-3.8-flash"
    assert model_from_env({}, "judge") == "gemini-4-neon"
    # Cached record readings were made by command-a; a build keeps using them.
    assert model_from_env({}, "extract") == "command-a-03-2025"
