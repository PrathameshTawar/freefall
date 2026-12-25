"""Opt-in text-only Accessibility fast path tests (PR #65)."""

import asyncio

from freefall.act.events import HeldState
from freefall.act.executor import ExecResult
from freefall.brain.loop import Brain, BrainConfig
from freefall.clock import SessionClock
from freefall.decide.fake import FakeDecider
from freefall.elements import ElementStore, parse_table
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


class _RecordingProvider:
    name = "fake:ax"
    supports_images = True
    supports_audio_in = False

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.seen_images: list[int] = []

    async def stream(self, messages, *, images=(), max_tokens=600):
        self.seen_images.append(len(images))
        yield self.replies.pop(0)


def _store():
    store = ElementStore()
    store.put(
        parse_table(
            {
                "table": "t1",
                "frame_seq": 1,
                "frame": [200, 200],
                "elements": [{"n": 2, "role": "AXButton", "title": "Search", "x": 10, "y": 10, "w": 40, "h": 20}],
            }
        )
    )
    return store


def _run_brain(cfg: BrainConfig, replies: list[str], store: ElementStore | None):
    provider = _RecordingProvider(replies)
    sink = _Sink()
    clock = SessionClock()
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    gate = SafetyGate(decider)
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=_Ring(Frame(b"jpg", 200, 200, 1.0, seq=1)),
        executor=sink,
        gate=gate,
        clock=clock,
        config=cfg,
        elements=store,
    )
    res = asyncio.run(brain.run("Press search"))
    return res, provider, sink


def test_ax_fast_path_default_off_sends_screenshot():
    res, provider, sink = _run_brain(BrainConfig(dry_run=True), ['press #2\ndone "ok"\n'], _store())
    assert res.status == "done"
    assert provider.seen_images == [1]
    assert sink.commands == ["press #2", 'done "ok"']


def test_ax_fast_path_omits_screenshot_when_element_table_matches():
    res, provider, sink = _run_brain(
        BrainConfig(dry_run=True, ax_fast_path=True),
        ['press #2\ndone "ok"\n'],
        _store(),
    )
    assert res.status == "done"
    assert provider.seen_images == [0]
    assert sink.commands == ["press #2", 'done "ok"']


def test_ax_fast_path_falls_back_to_vision_on_need_vision():
    res, provider, sink = _run_brain(
        BrainConfig(dry_run=True, ax_fast_path=True),
        ["NEED_VISION\n", 'press #2\ndone "ok"\n'],
        _store(),
    )
    assert res.status == "done"
    assert provider.seen_images == [0, 1]
    assert sink.commands == ["press #2", 'done "ok"']


def test_ax_fast_path_falls_back_to_vision_after_invalid_element():
    res, provider, sink = _run_brain(
        BrainConfig(dry_run=True, ax_fast_path=True),
        ["press #99\n", 'press #2\ndone "ok"\n'],
        _store(),
    )
    assert res.status == "done"
    assert provider.seen_images == [0, 1]
    assert sink.commands == ["press #2", 'done "ok"']
