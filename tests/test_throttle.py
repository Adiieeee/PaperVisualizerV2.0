"""Rate-limit turns of llm_client: the pause comes before a call, never after the last one; one turn per slot."""
import threading

import pytest

import src.llm.llm_client as lc
from src.config import LLMSlot

MAIN = LLMSlot("main", "gemini/x", api_key="k", min_interval=6.0)
SECOND = LLMSlot("secondary", "groq/y", api_key="g", min_interval=2.0)


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []
        self._lock = threading.Lock()

    def monotonic(self):
        return self.now

    def sleep(self, s):
        with self._lock:
            self.sleeps.append(s)


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(lc.time, "monotonic", c.monotonic)
    monkeypatch.setattr(lc.time, "sleep", c.sleep)
    monkeypatch.setattr(lc, "_next_start", {})
    return c


def test_first_call_does_not_wait(clock):
    lc._wait_for_turn(MAIN)
    assert clock.sleeps == []


def test_next_call_waits_only_the_rest_of_the_interval(clock):
    lc._wait_for_turn(MAIN)
    clock.now += 2.5  # e.g. the call itself + retrieval took 2.5 s
    lc._wait_for_turn(MAIN)
    assert clock.sleeps == [pytest.approx(6.0 - 2.5)]


def test_no_wait_after_a_long_gap(clock):
    lc._wait_for_turn(MAIN)
    clock.now += 7
    lc._wait_for_turn(MAIN)
    assert clock.sleeps == []


def test_each_slot_has_its_own_interval(clock):
    lc._wait_for_turn(MAIN)
    lc._wait_for_turn(SECOND)   # another slot: no wait for MAIN's turn
    lc._wait_for_turn(SECOND)
    assert clock.sleeps == [pytest.approx(2.0)]


def test_zero_interval_never_waits(clock):
    fast = LLMSlot("main", "openai/x", api_key="k", min_interval=0.0)
    for _ in range(3):
        lc._wait_for_turn(fast)
    assert clock.sleeps == []


def test_concurrent_calls_get_distinct_turns(clock):
    threads = [threading.Thread(target=lc._wait_for_turn, args=(MAIN,)) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # same instant, 3 callers: one starts now, the others 1 and 2 intervals later
    assert sorted(clock.sleeps) == [pytest.approx(6.0), pytest.approx(12.0)]
