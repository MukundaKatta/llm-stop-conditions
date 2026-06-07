"""Tests for ``llm_stop_conditions``.

These tests use only the Python standard library (``unittest``) so they run
with zero third-party dependencies::

    python -m unittest discover -s tests

They are also discoverable by ``pytest`` (``unittest.TestCase`` classes are
fully supported), so CI that prefers pytest continues to work unchanged.
"""

from __future__ import annotations

import os
import sys
import unittest

# The project uses a ``src/`` layout, so make the package importable from a
# bare checkout without an install step.  This keeps ``python -m unittest
# discover -s tests`` working regardless of how discovery imports this module
# (as the ``tests`` package or as a top-level module).  No-op once installed.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from llm_stop_conditions import (  # noqa: E402  (path setup must precede import)
    AllOf,
    AnyOf,
    MaxCost,
    MaxTokens,
    MaxTurns,
    Never,
    NoneOf,
    OnToolCall,
    StopCondition,
    StopReason,
    StopResult,
    TurnContext,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ctx(
    turn: int = 1,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_input_tokens: int = 0,
    total_output_tokens: int = 0,
    cost_usd: float = 0.0,
    tool_calls: list[str] | None = None,
) -> TurnContext:
    return TurnContext(
        turn=turn,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        cost_usd=cost_usd,
        tool_calls=tool_calls or [],
    )


# ---------------------------------------------------------------------------
# TurnContext
# ---------------------------------------------------------------------------


class TestTurnContext(unittest.TestCase):
    def test_total_tokens(self) -> None:
        ctx = _ctx(input_tokens=100, output_tokens=50)
        self.assertEqual(ctx.total_tokens, 150)

    def test_cumulative_tokens(self) -> None:
        ctx = _ctx(total_input_tokens=200, total_output_tokens=100)
        self.assertEqual(ctx.cumulative_tokens, 300)

    def test_defaults(self) -> None:
        ctx = TurnContext(turn=1)
        self.assertEqual(ctx.input_tokens, 0)
        self.assertEqual(ctx.output_tokens, 0)
        self.assertEqual(ctx.cost_usd, 0.0)
        self.assertEqual(ctx.tool_calls, [])
        self.assertEqual(ctx.messages, [])
        self.assertEqual(ctx.metadata, {})

    def test_default_collections_are_independent(self) -> None:
        # default_factory must give each instance its own mutable container.
        a = TurnContext(turn=1)
        b = TurnContext(turn=2)
        a.tool_calls.append("search")
        a.messages.append({"role": "user"})
        a.metadata["k"] = "v"
        self.assertEqual(b.tool_calls, [])
        self.assertEqual(b.messages, [])
        self.assertEqual(b.metadata, {})


# ---------------------------------------------------------------------------
# StopResult / StopReason
# ---------------------------------------------------------------------------


class TestStopResult(unittest.TestCase):
    def test_continue(self) -> None:
        r = StopResult.continue_()
        self.assertIs(r.should_stop, False)
        self.assertIsNone(r.reason)

    def test_stop(self) -> None:
        r = StopResult.stop("test", "A test stop", limit=5)
        self.assertIs(r.should_stop, True)
        self.assertIsNotNone(r.reason)
        assert r.reason is not None  # for type checkers
        self.assertEqual(r.reason.code, "test")
        self.assertIn("test stop", r.reason.message)
        self.assertEqual(r.reason.data, {"limit": 5})

    def test_stop_without_data(self) -> None:
        r = StopResult.stop("test", "no extra data")
        assert r.reason is not None
        self.assertEqual(r.reason.data, {})

    def test_reason_str(self) -> None:
        r = StopReason(code="x", message="hello")
        self.assertEqual(str(r), "hello")


# ---------------------------------------------------------------------------
# MaxTurns
# ---------------------------------------------------------------------------


class TestMaxTurns(unittest.TestCase):
    def test_does_not_stop_before_limit(self) -> None:
        self.assertFalse(MaxTurns(5).check(_ctx(turn=4)).should_stop)

    def test_stops_at_limit(self) -> None:
        result = MaxTurns(5).check(_ctx(turn=5))
        self.assertTrue(result.should_stop)
        assert result.reason is not None
        self.assertEqual(result.reason.code, "max_turns")

    def test_stops_past_limit(self) -> None:
        self.assertTrue(MaxTurns(3).check(_ctx(turn=10)).should_stop)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            MaxTurns(0)

    def test_repr(self) -> None:
        self.assertEqual(repr(MaxTurns(10)), "MaxTurns(10)")

    def test_reason_data(self) -> None:
        result = MaxTurns(5).check(_ctx(turn=5))
        assert result.reason is not None
        self.assertEqual(result.reason.data["limit"], 5)
        self.assertEqual(result.reason.data["turn"], 5)


# ---------------------------------------------------------------------------
# MaxTokens
# ---------------------------------------------------------------------------


class TestMaxTokens(unittest.TestCase):
    def test_does_not_stop_below_limit(self) -> None:
        result = MaxTokens(1000).check(
            _ctx(total_input_tokens=400, total_output_tokens=400)
        )
        self.assertFalse(result.should_stop)

    def test_stops_at_limit(self) -> None:
        result = MaxTokens(1000).check(
            _ctx(total_input_tokens=600, total_output_tokens=400)
        )
        self.assertTrue(result.should_stop)
        assert result.reason is not None
        self.assertEqual(result.reason.code, "max_tokens")

    def test_stops_above_limit(self) -> None:
        result = MaxTokens(500).check(
            _ctx(total_input_tokens=300, total_output_tokens=300)
        )
        self.assertTrue(result.should_stop)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            MaxTokens(0)

    def test_repr(self) -> None:
        self.assertEqual(repr(MaxTokens(2000)), "MaxTokens(2000)")

    def test_reason_data(self) -> None:
        result = MaxTokens(100).check(
            _ctx(total_input_tokens=60, total_output_tokens=60)
        )
        assert result.reason is not None
        self.assertEqual(result.reason.data["limit"], 100)
        self.assertEqual(result.reason.data["cumulative_tokens"], 120)


# ---------------------------------------------------------------------------
# MaxCost
# ---------------------------------------------------------------------------


class TestMaxCost(unittest.TestCase):
    def test_does_not_stop_below_limit(self) -> None:
        self.assertFalse(MaxCost(1.0).check(_ctx(cost_usd=0.5)).should_stop)

    def test_stops_at_limit(self) -> None:
        result = MaxCost(1.0).check(_ctx(cost_usd=1.0))
        self.assertTrue(result.should_stop)
        assert result.reason is not None
        self.assertEqual(result.reason.code, "max_cost")

    def test_stops_above_limit(self) -> None:
        self.assertTrue(MaxCost(0.50).check(_ctx(cost_usd=0.75)).should_stop)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            MaxCost(0.0)
        with self.assertRaises(ValueError):
            MaxCost(-1.0)

    def test_repr(self) -> None:
        self.assertEqual(repr(MaxCost(2.5)), "MaxCost(2.5)")


# ---------------------------------------------------------------------------
# OnToolCall
# ---------------------------------------------------------------------------


class TestOnToolCall(unittest.TestCase):
    def test_no_match(self) -> None:
        self.assertFalse(
            OnToolCall("search").check(_ctx(tool_calls=["calculator"])).should_stop
        )

    def test_match(self) -> None:
        result = OnToolCall("search").check(_ctx(tool_calls=["search"]))
        self.assertTrue(result.should_stop)
        assert result.reason is not None
        self.assertEqual(result.reason.code, "on_tool_call")
        self.assertEqual(result.reason.data["tool"], "search")

    def test_multiple_watched(self) -> None:
        cond = OnToolCall("search", "browse")
        self.assertTrue(cond.check(_ctx(tool_calls=["browse"])).should_stop)
        self.assertFalse(cond.check(_ctx(tool_calls=["calculate"])).should_stop)

    def test_match_among_many_calls(self) -> None:
        cond = OnToolCall("finish")
        result = cond.check(_ctx(tool_calls=["search", "read", "finish"]))
        self.assertTrue(result.should_stop)
        assert result.reason is not None
        self.assertEqual(result.reason.data["tool"], "finish")

    def test_empty_calls(self) -> None:
        self.assertFalse(OnToolCall("search").check(_ctx(tool_calls=[])).should_stop)

    def test_no_names(self) -> None:
        with self.assertRaises(ValueError):
            OnToolCall()

    def test_repr(self) -> None:
        r = repr(OnToolCall("a", "b"))
        self.assertIn("OnToolCall", r)
        self.assertIn("'a'", r)


# ---------------------------------------------------------------------------
# AnyOf
# ---------------------------------------------------------------------------


class TestAnyOf(unittest.TestCase):
    def test_stops_on_first_match(self) -> None:
        result = AnyOf(MaxTurns(3), MaxTokens(100)).check(_ctx(turn=3))
        self.assertTrue(result.should_stop)
        assert result.reason is not None
        self.assertEqual(result.reason.code, "max_turns")

    def test_stops_on_second_match(self) -> None:
        result = AnyOf(MaxTurns(10), MaxTokens(100)).check(
            _ctx(turn=2, total_input_tokens=60, total_output_tokens=50)
        )
        self.assertTrue(result.should_stop)
        assert result.reason is not None
        self.assertEqual(result.reason.code, "max_tokens")

    def test_continues_when_none_match(self) -> None:
        result = AnyOf(MaxTurns(10), MaxTokens(1000)).check(
            _ctx(turn=2, total_input_tokens=100)
        )
        self.assertFalse(result.should_stop)

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            AnyOf()

    def test_repr(self) -> None:
        self.assertIn("AnyOf", repr(AnyOf(MaxTurns(5), Never())))

    def test_operator(self) -> None:
        self.assertIsInstance(MaxTurns(5) | MaxTokens(100), AnyOf)

    def test_operator_chain_three(self) -> None:
        # (a | b) | c nests to AnyOf(AnyOf(a, b), c) but must still behave.
        cond = MaxTurns(100) | MaxTokens(100) | MaxCost(1.0)
        result = cond.check(_ctx(turn=1, cost_usd=2.0))
        self.assertTrue(result.should_stop)
        assert result.reason is not None
        self.assertEqual(result.reason.code, "max_cost")


# ---------------------------------------------------------------------------
# AllOf
# ---------------------------------------------------------------------------


class TestAllOf(unittest.TestCase):
    def test_stops_only_when_all_match(self) -> None:
        # Only MaxTurns triggered, not MaxTokens.
        result = AllOf(MaxTurns(5), MaxTokens(100)).check(
            _ctx(turn=5, total_input_tokens=10)
        )
        self.assertFalse(result.should_stop)

    def test_stops_when_all_match(self) -> None:
        result = AllOf(MaxTurns(5), MaxTokens(100)).check(
            _ctx(turn=5, total_input_tokens=60, total_output_tokens=50)
        )
        self.assertTrue(result.should_stop)

    def test_reports_last_reason(self) -> None:
        result = AllOf(MaxTurns(5), MaxTokens(100)).check(
            _ctx(turn=5, total_input_tokens=60, total_output_tokens=50)
        )
        assert result.reason is not None
        self.assertEqual(result.reason.code, "max_tokens")

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            AllOf()

    def test_repr(self) -> None:
        self.assertIn("AllOf", repr(AllOf(MaxTurns(5), Never())))

    def test_operator(self) -> None:
        self.assertIsInstance(MaxTurns(5) & MaxTokens(100), AllOf)


# ---------------------------------------------------------------------------
# NoneOf
# ---------------------------------------------------------------------------


class TestNoneOf(unittest.TestCase):
    def test_stops_when_no_child_stops(self) -> None:
        # Child (MaxTurns 10) says continue at turn=1 -> NoneOf stops.
        result = NoneOf(MaxTurns(10)).check(_ctx(turn=1))
        self.assertTrue(result.should_stop)
        assert result.reason is not None
        self.assertEqual(result.reason.code, "none_of")

    def test_continues_when_child_stops(self) -> None:
        # Child (MaxTurns 1) says stop at turn=1 -> NoneOf continues.
        result = NoneOf(MaxTurns(1)).check(_ctx(turn=1))
        self.assertFalse(result.should_stop)

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            NoneOf()

    def test_repr(self) -> None:
        self.assertIn("NoneOf", repr(NoneOf(MaxTurns(5))))

    def test_invert_operator(self) -> None:
        self.assertIsInstance(~MaxTurns(5), NoneOf)


# ---------------------------------------------------------------------------
# Never
# ---------------------------------------------------------------------------


class TestNever(unittest.TestCase):
    def test_never_stops(self) -> None:
        cond = Never()
        for turn in range(1, 100):
            self.assertFalse(cond.check(_ctx(turn=turn)).should_stop)

    def test_repr(self) -> None:
        self.assertEqual(repr(Never()), "Never()")


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------


class _CountingCondition(StopCondition):
    """Test double that records how many times ``reset`` was called."""

    def __init__(self) -> None:
        self.resets = 0

    def check(self, ctx: TurnContext) -> StopResult:
        return StopResult.continue_()

    def reset(self) -> None:
        self.resets += 1


class TestReset(unittest.TestCase):
    def test_base_reset_is_noop(self) -> None:
        # Should not raise.
        MaxTurns(5).reset()

    def test_any_of_reset_delegates(self) -> None:
        a, b = _CountingCondition(), _CountingCondition()
        AnyOf(a, b).reset()
        self.assertEqual(a.resets, 1)
        self.assertEqual(b.resets, 1)

    def test_all_of_reset_delegates(self) -> None:
        a, b = _CountingCondition(), _CountingCondition()
        AllOf(a, b).reset()
        self.assertEqual(a.resets, 1)
        self.assertEqual(b.resets, 1)

    def test_none_of_reset_delegates(self) -> None:
        a = _CountingCondition()
        NoneOf(a).reset()
        self.assertEqual(a.resets, 1)


# ---------------------------------------------------------------------------
# StopCondition is abstract
# ---------------------------------------------------------------------------


class TestStopConditionAbstract(unittest.TestCase):
    def test_cannot_instantiate(self) -> None:
        with self.assertRaises(TypeError):
            StopCondition()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# End-to-end agent-loop style integration
# ---------------------------------------------------------------------------


class TestIntegration(unittest.TestCase):
    def test_loop_stops_on_turns(self) -> None:
        stop = AnyOf(MaxTurns(3), MaxTokens(10_000), MaxCost(1.0))
        stopped_at = None
        for turn in range(1, 100):
            result = stop.check(_ctx(turn=turn, total_input_tokens=10 * turn))
            if result.should_stop:
                stopped_at = (turn, result.reason.code if result.reason else None)
                break
        self.assertEqual(stopped_at, (3, "max_turns"))

    def test_loop_stops_on_tokens_before_turns(self) -> None:
        stop = MaxTurns(1000) | MaxTokens(50)
        stopped_at = None
        for turn in range(1, 100):
            result = stop.check(_ctx(turn=turn, total_input_tokens=20 * turn))
            if result.should_stop:
                stopped_at = (turn, result.reason.code if result.reason else None)
                break
        # 20 * 3 = 60 >= 50, so it stops on turn 3 via tokens.
        self.assertEqual(stopped_at, (3, "max_tokens"))


if __name__ == "__main__":
    unittest.main()
