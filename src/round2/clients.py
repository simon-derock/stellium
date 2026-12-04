# One client for every model call. A chat call goes to the provider of the model it names
# (Gemini for "gemini-*", Cohere otherwise); an embedding goes to the model the graph's section
# vectors were built with (STELLIUM_R2_EMBED_MODEL). Each provider's client opens on first use,
# so a run on Gemini alone needs no Cohere key, and the reverse.
from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

from src.round2.gemini import GeminiChat
from src.round2.llm import (
    DEFAULT_MODEL,
    EMBED_DIMENSION,
    CohereChat,
    EmbedResult,
    LlmResult,
    embed_model_from_env,
    is_gemini,
)


class Router:
    def __init__(self, env: Mapping[str, str]) -> None:
        self._env = env
        self.embed_model = embed_model_from_env(env)
        self._cohere: CohereChat | None = None
        self._gemini: GeminiChat | None = None
        self._lock = threading.Lock()

    def _client(self, model: str) -> CohereChat | GeminiChat:
        with self._lock:
            if is_gemini(model):
                if self._gemini is None:
                    self._gemini = GeminiChat(self._env)
                return self._gemini
            if self._cohere is None:
                self._cohere = CohereChat()
            return self._cohere

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str = DEFAULT_MODEL,
        schema: Mapping[str, Any] | None = None,
        max_tokens: int = 800,
    ) -> LlmResult:
        return self._client(model).chat(messages, model=model, schema=schema, max_tokens=max_tokens)

    def embed(
        self,
        texts: Sequence[str],
        *,
        input_type: str,
        model: str | None = None,
        dimension: int = EMBED_DIMENSION,
        patient: bool = False,
    ) -> EmbedResult:
        name = model or self.embed_model
        return self._client(name).embed(
            texts, input_type=input_type, model=name, dimension=dimension, patient=patient
        )

    def close(self) -> None:
        for client in (self._cohere, self._gemini):
            if client is not None:
                client.close()


def open_chat(env: Mapping[str, str]) -> Router:
    return Router(env)
