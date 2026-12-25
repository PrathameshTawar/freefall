"""Offline tests for the LLMTR provider (PR #170)."""

import asyncio
import json

import httpx
import pytest

from freefall.config import Config, load_config
from freefall.providers import _http, get_provider
from freefall.providers.base import Frame, Message, ProviderError
from freefall.providers.llmtr import BASE_URL, LLMTRProvider


def test_llmtr_resolves_default_and_override_base_url(monkeypatch):
    monkeypatch.setenv("LLMTR_API_KEY", "llmtr-secret-key-123456")
    cfg = load_config(None, {})
    p = get_provider("llmtr:openai/gpt-6-luna", cfg)
    assert isinstance(p, LLMTRProvider)
    assert p.base_url == BASE_URL

    monkeypatch.setenv("FREEFALL_LLMTR_BASE_URL", "https://custom.llmtr.example/v1")
    cfg2 = load_config(None, {})
    p2 = get_provider("llmtr:anthropic/claude-haiku-5.5", cfg2)
    assert isinstance(p2, LLMTRProvider)
    assert p2.base_url == "https://custom.llmtr.example/v1"


def test_llmtr_missing_key_fails_before_network(monkeypatch):
    monkeypatch.delenv("LLMTR_API_KEY", raising=False)
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    p = get_provider("llmtr:openai/gpt-6-luna", Config())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            monkeypatch.setattr(_http, "client", lambda _url: c)
            with pytest.raises(ProviderError, match="LLMTR_API_KEY"):
                async for _ in p.stream([Message("user", "hi")]):
                    pass

    asyncio.run(run())
    assert not called


def test_llmtr_streams_with_image_and_redacts_401_key(monkeypatch):
    secret = "llmtr-secret-token-987654"
    monkeypatch.setenv("LLMTR_API_KEY", secret)
    seen_payloads = []

    sse = (
        'data: {"choices":[{"delta":{"content":"click 10 20\\n"}}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":120,"completion_tokens":8}}\n\n'
        "data: [DONE]\n\n"
    ).encode()

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    p = get_provider("llmtr:openai/gpt-6-luna", Config())
    frame = Frame(b"\xff\xd8\xff\xe0", 100, 100, 1.0)

    async def run_ok():
        async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as c:
            monkeypatch.setattr(_http, "client", lambda _url: c)
            chunks = [c async for c in p.stream([Message("user", "click")], images=[frame])]
        assert "".join(chunks) == "click 10 20\n"
        assert p.timing.input_tokens == 120
        assert p.timing.output_tokens == 8
        assert any(part.get("type") == "image_url" for part in seen_payloads[0]["messages"][0]["content"])

    asyncio.run(run_ok())

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"invalid key {secret}"}})

    async def run_401():
        async with httpx.AsyncClient(transport=httpx.MockTransport(err_handler)) as c:
            monkeypatch.setattr(_http, "client", lambda _url: c)
            with pytest.raises(ProviderError) as exc_info:
                async for _ in p.stream([Message("user", "click")]):
                    pass
        assert secret not in str(exc_info.value)
        assert "[redacted]" in str(exc_info.value)

    asyncio.run(run_401())
