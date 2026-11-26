# A scripted LLM: each call pops the next reply, and the messages it was sent are kept.
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from src.round2.llm import CohereChat, EmbedResult, LlmResult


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

    def embed(
        self,
        texts: Sequence[str],
        *,
        input_type: str,
        model: str = "embed-v4.0",
        dimension: int = 4,
        patient: bool = False,
    ) -> EmbedResult:
        # A text's vector is a fixed function of its length, so equal texts embed equally.
        self.embedded = [*getattr(self, "embedded", []), *texts]
        vectors = [[1.0, float(len(text) % 7), 0.0, 0.5] for text in texts]
        return EmbedResult(vectors, 10 * len(texts), 40, model)

    def close(self) -> None:
        pass
