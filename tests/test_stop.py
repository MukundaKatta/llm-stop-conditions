"""Tests for llm_stop_conditions."""

from __future__ import annotations

import pytest

from llm_stop_conditions import (
    Custom,
    MaxIters,
    MaxSeconds,
    MaxTokens,
    MaxUsd,
    NoProgress,
    StopConditions,
    StopReached,
    Trip,
)


# ---- MaxIters --------------------------------------------------------


def test_max_iters_trips_at_limit():
    c = MaxIters(5)
    assert c.check({"iter": 4}) is None
    trip = c.check({"iter": 5})
    assert trip is not None
    assert trip.condition_name == "max_iters"


def test_max_iters_custom_key():
    c = MaxIters(3, iter_key="step")
    assert c.check({"step": 3}) is not None


def test_max_iters_rejects_zero_or_negative():
    with pytest.raises(ValueError):
        MaxIters(0)
    with pytest.raises(ValueError):
        MaxIters(-1)


# ---- MaxUsd ----------------------------------------------------------


def test_max_usd_trips_at_limit():
    c = MaxUsd(5.00)
    assert c.check({"usd": 4.99}) is None
    assert c.check({"usd": 5.00}) is not None
    assert c.check({"usd": 5.01}) is not None


def test_max_usd_rejects_non_positive():
    with pytest.raises(ValueError):
        MaxUsd(0)
    with pytest.raises(ValueError):
        MaxUsd(-1)


def test_max_usd_no_key_no_trip():
    c = MaxUsd(5.00)
    assert c.check({}) is None


# ---- MaxTokens -------------------------------------------------------


def test_max_tokens_input_trips():
    c = MaxTokens(input_cap=1000)
    assert c.check({"input_tokens": 999}) is None
    assert c.check({"input_tokens": 1000}) is not None


def test_max_tokens_output_trips():
    c = MaxTokens(output_cap=500)
    assert c.check({"output_tokens": 500}) is not None


def test_max_tokens_both_caps():
    c = MaxTokens(input_cap=1000, output_cap=500)
    trip = c.check({"input_tokens": 100, "output_tokens": 501})
    assert trip is not None and "output" in trip.reason


def test_max_tokens_requires_at_least_one_cap():
    with pytest.raises(ValueError):
        MaxTokens()


# ---- MaxSeconds ------------------------------------------------------


def test_max_seconds_uses_clock():
    fake = iter([0.0, 5.0])  # one clock read per .check()
    c = MaxSeconds(3.0, clock=lambda: next(fake))
    # first check at "now=0", started_at=0 → elapsed 0
    assert c.check({"started_at_s": 0.0}) is None
    # second check at "now=5" → elapsed 5
    trip = c.check({"started_at_s": 0.0})
    assert trip is not None


def test_max_seconds_no_started_at_no_trip():
    c = MaxSeconds(1.0)
    assert c.check({}) is None


def test_max_seconds_rejects_zero():
    with pytest.raises(ValueError):
        MaxSeconds(0)


# ---- NoProgress ------------------------------------------------------


def test_no_progress_requires_full_window():
    c = NoProgress(window=3, predicate=lambda ws: True)
    c.record("a")
    c.record("b")
    assert c.check({}) is None  # window not yet full
    c.record("c")
    assert c.check({}) is not None  # window full and predicate True


def test_no_progress_predicate_can_decline():
    c = NoProgress(window=3, predicate=lambda ws: False)
    for _ in range(3):
        c.record("a")
    assert c.check({}) is None


def test_no_progress_window_slides():
    c = NoProgress(window=3, predicate=lambda ws: all(e == "x" for e in ws))
    c.record("x"); c.record("x"); c.record("y")
    assert c.check({}) is None  # not all x
    c.record("x")  # window slides: y, x, ... wait, deque keeps last N
    # window is now ["x", "y", "x"] -- not all x
    assert c.check({}) is None
    c.record("x")
    # window is now ["y", "x", "x"]
    assert c.check({}) is None
    c.record("x")
    # window is now ["x", "x", "x"]
    assert c.check({}) is not None


def test_no_progress_rejects_zero_window():
    with pytest.raises(ValueError):
        NoProgress(window=0, predicate=lambda ws: True)


# ---- Custom ---------------------------------------------------------


def test_custom_string_reason():
    c = Custom("c", lambda s: "tripped because reasons" if s.get("x") else None)
    assert c.check({}) is None
    trip = c.check({"x": True})
    assert trip is not None and "reasons" in trip.reason


def test_custom_true_default_reason():
    c = Custom("c", lambda s: True)
    trip = c.check({})
    assert trip is not None
    assert "custom" in trip.reason.lower()


def test_custom_false_no_trip():
    c = Custom("c", lambda s: False)
    assert c.check({}) is None


# ---- StopConditions orchestrator -----------------------------------


def test_returns_first_trip_in_order():
    c = StopConditions(
        MaxIters(10),
        MaxUsd(5.00),
    )
    trip = c.evaluate({"iter": 15, "usd": 10.0})
    assert trip.condition_name == "max_iters"  # iter checked first


def test_returns_none_when_all_pass():
    c = StopConditions(MaxIters(10), MaxUsd(5.00))
    assert c.evaluate({"iter": 0, "usd": 0.0}) is None


def test_empty_conditions_always_none():
    c = StopConditions()
    assert c.evaluate({}) is None


def test_add_appends_condition():
    c = StopConditions(MaxIters(10))
    c.add(MaxUsd(5.0))
    assert len(c) == 2


def test_conditions_property_returns_copy():
    inner = MaxIters(10)
    c = StopConditions(inner)
    snap = c.conditions
    snap.append("bogus")  # type: ignore[arg-type]
    assert len(c) == 1


def test_assert_ok_raises_stopreached():
    c = StopConditions(MaxIters(1))
    with pytest.raises(StopReached) as exc:
        c.assert_ok({"iter": 1})
    assert exc.value.trip.condition_name == "max_iters"


def test_assert_ok_no_raise_when_passing():
    c = StopConditions(MaxIters(10))
    c.assert_ok({"iter": 0})  # no raise


def test_stopreached_message_includes_reason():
    c = StopConditions(MaxIters(1))
    with pytest.raises(StopReached) as exc:
        c.assert_ok({"iter": 5})
    assert "iter=5" in str(exc.value)


# ---- Trip ----------------------------------------------------------


def test_trip_is_frozen():
    t = Trip("x", "y")
    with pytest.raises(Exception):
        t.condition_name = "z"  # type: ignore[misc]
