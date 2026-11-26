# A scripted LLM: each call pops the next reply, and the messages it was sent are kept.
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from src.round2.llm import CohereChat, LlmResult


class FakeChat(CohereChat):
    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.sent: list[Sequence[Mapping[str, str]]] = []

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str = "command-a-03-2025",
        schema: Mapping[str, Any] | None = None,
        max_tokens: int = 800,
    ) -> LlmResult:
        self.sent.append(messages)
        reply = self.replies.pop(0)
        return LlmResult(json.dumps(reply), reply, 1500, 60, 300, model, "CH_A")

    def close(self) -> None:
        pass
