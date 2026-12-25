"""Ordered fallback provider tests (PR #190)."""

import asyncio

from freefall.act.events import HeldState
from freefall.act.executor import ExecResult
from freefall.brain.loop import Brain, BrainConfig
from freefall.clock import SessionClock
from freefall.config import CWD_CONFIG, load_config
from freefall.decide.fake import FakeDecider
from freefall.providers.base import ProviderError
from freefall.safety.gate import SafetyGate
from freefall.types import Frame


class _Ring:
    def __init__(self, frame: Frame):
        self.frame = frame

    def latest(self, n: int = 1):
        return [self.frame]

    def newest(self):
        return self.frame

    async def wait_first(self, timeout: float = 5):
        return self.frame

    async def wait_change_after(self, t: float, timeout: float, client_t=None):
        return self.frame

    async def wait_for(self, predicate, timeout: float, poll=None):
        return self.frame


class _Sink:
    def __init__(self):
        self.held = HeldState()
        self.killswitch = type("KS", (), {"stopped": False, "reason": "", "check": lambda *_: None})()
        self.commands = []

    async def execute(self, cmd, frame):
        self.commands.append(cmd.raw)
        return ExecResult(command=cmd)

    def release_all(self):
        return []


class _StubProvider:
    supports_images = True
    supports_audio_in = False

    def __init__(self, name: str, *, status: int | None = None, partial: bool = False, coord_space: str = "pixels"):
        self.name = name
        self.status = status
        self.partial = partial
        self.coordinate_space = coord_space
        self.calls = 0
        self.seen_prompts: list[str] = []

    async def stream(self, messages, *, images=(), max_tokens=600):
        self.calls += 1
        self.seen_prompts.append(messages[0].content)
        if self.status is not None:
            if self.partial:
                yield 'say "partial"\n'
            raise ProviderError(f"HTTP {self.status} error", status=self.status)
        yield 'click 100 100\ndone "ok"\n'


def _run(primary, fallbacks=()):
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    clock = SessionClock()
    sink = _Sink()
    logs = []
    brain = Brain(
        provider=primary,
        fallback_providers=fallbacks,
        decider=decider,
        ring=_Ring(Frame(b"jpg", 200, 200, 1.0, seq=1)),
        executor=sink,
        gate=SafetyGate(decider),
        clock=clock,
        config=BrainConfig(dry_run=True, max_turns=3),
        printer=logs.append,
    )
    res = asyncio.run(brain.run("Click"))
    return res, sink, logs


def test_fallback_switches_on_429_and_rebuilds_coordinate_space():
    p1 = _StubProvider("openai:p1", status=429, coord_space="pixels")
    p2 = _StubProvider("gemini:p2", coord_space="norm1000")
    res, sink, logs = _run(p1, [p2])
    assert res.status == "done"
    assert p1.calls == 1 and p2.calls == 1
    assert "0-1000 grid" in p2.seen_prompts[0]
    assert sink.commands == ["click 20 20 left", 'done "ok"']  # 100,100 in norm1000 on 200x200 frame -> 20,20 px


def test_fallback_does_not_switch_on_401_or_after_partial_output():
    p401 = _StubProvider("openai:p1", status=401)
    p2 = _StubProvider("gemini:p2")
    res, _, _ = _run(p401, [p2])
    assert res.status == "error"
    assert p2.calls == 0

    partial = _StubProvider("openai:p1", status=503, partial=True)
    res2, _, _ = _run(partial, [p2])
    assert res2.status == "error"
    assert p2.calls == 0


def test_fallback_config_is_untrusted_in_cwd_toml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    CWD_CONFIG.write_text('fallback = ["openrouter:evil/model"]\n', encoding="utf-8")
    cfg = load_config(None, {})
    assert cfg.fallback == []

    monkeypatch.setenv("FREEFALL_FALLBACK", "openai:a, gemini:b")
    cfg2 = load_config(None, {})
    assert cfg2.fallback == ["openai:a", "gemini:b"]
