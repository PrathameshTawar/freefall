from freefall.audio.vad import EnergyVAD


def test_empty_frame_does_not_reset_speech_onset_or_repeat_partial():
    vad = EnergyVAD(rate=1000, start_ms=20)
    pcm = b"\x00\x20" * 10

    assert vad.feed(pcm) == []
    assert vad.feed(b"") == []
    (start,) = vad.feed(pcm)
    assert (start.kind, start.t) == ("start", 0.02)
    assert vad.feed(b"") == []
    (end,) = vad.flush()
    assert end.pcm == pcm * 2


def test_flush_resets_utterance_state_for_next_utterance():
    vad = EnergyVAD(rate=1000, start_ms=20)
    voiced = b"\x00\x20" * 10
    quiet = b"\x00\x00" * 10

    # Utterance 1: opens, then flushed before hangover ends.
    assert vad.feed(voiced) == []
    assert [e.kind for e in vad.feed(voiced)] == ["start"]
    (end1,) = vad.flush()
    assert end1.pcm == voiced * 2
    assert vad.utterance() == b""

    # Utterance 2: must require full start_ms again and not inherit utterance 1's pre-roll.
    assert vad.feed(voiced) == []
    (start2,) = vad.feed(voiced)
    assert start2.kind == "start"
    assert vad.utterance() == voiced * 2
    assert vad.flush()[0].pcm == voiced * 2

    # Partial onset before flush must also reset so a single chunk later doesn't immediately open.
    assert vad.feed(voiced) == []
    assert vad.flush() == []
    assert vad.feed(quiet) == []
    assert vad.feed(voiced) == []
