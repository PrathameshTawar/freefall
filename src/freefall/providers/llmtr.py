"""LLMTR gateway provider (`llmtr:<vendor/model>`)."""

from __future__ import annotations

from .base import ProviderError
from .openai_compatible import OpenAICompatibleProvider

BASE_URL = "https://llmtr.com/v1"


class LLMTRProvider(OpenAICompatibleProvider):
    vendor = "llmtr"

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError("no LLMTR API key (set LLMTR_API_KEY)")
        return super().headers()


def create(model: str, config) -> LLMTRProvider:
    return LLMTRProvider(model, config.api_key("llmtr"), config.base_url("llmtr") or BASE_URL)
