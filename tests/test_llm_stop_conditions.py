"""Tests for llm_stop_conditions."""

from __future__ import annotations

import pytest

from llm_stop_conditions import (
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


def test_turn_context_total_tokens():
    ctx = _ctx(input_tokens=100, output_tokens=50)
    assert ctx.total_tokens == 150


def test_turn_context_cumulative_tokens():
    ctx = _ctx(total_input_tokens=200, total_output_tokens=100)
    assert ctx.cumulative_tokens == 300


def test_turn_context_defaults():
    ctx = TurnContext(turn=1)
    assert ctx.input_tokens == 0
    assert ctx.output_tokens == 0
    assert ctx.cost_usd == 0.0
    assert ctx.tool_calls == []
    assert ctx.messages == []
    assert ctx.metadata == {}


# ---------------------------------------------------------------------------
# StopResult
# ---------------------------------------------------------------------------


def test_stop_result_continue():
    r = StopResult.continue_()
    assert r.should_stop is False
    assert r.reason is None


def test_stop_result_stop():
    r = StopResult.stop("test", "A test stop", limit=5)
    assert r.should_stop is True
    assert r.reason is not None
    assert r.reason.code == "test"
    assert "test stop" in r.reason.message
    assert r.reason.data == {"limit": 5}


def test_stop_reason_str():
    r = StopReason(code="x", message="hello")
    assert str(r) == "hello"


# ---------------------------------------------------------------------------
# MaxTurns
# ---------------------------------------------------------------------------


def test_max_turns_does_not_stop_before_limit():
    cond = MaxTurns(5)
    assert cond.check(_ctx(turn=4)).should_stop is False


def test_max_turns_stops_at_limit():
    cond = MaxTurns(5)
    result = cond.check(_ctx(turn=5))
    assert result.should_stop is True
    assert result.reason.code == "max_turns"


def test_max_turns_stops_past_limit():
    cond = MaxTurns(3)
    assert cond.check(_ctx(turn=10)).should_stop is True


def test_max_turns_invalid():
    with pytest.raises(ValueError):
        MaxTurns(0)


def test_max_turns_repr():
    assert "MaxTurns(10)" == repr(MaxTurns(10))


def test_max_turns_reason_data():
    cond = MaxTurns(5)
    result = cond.check(_ctx(turn=5))
    assert result.reason.data["limit"] == 5
    assert result.reason.data["turn"] == 5


# ---------------------------------------------------------------------------
# MaxTokens
# ---------------------------------------------------------------------------


def test_max_tokens_does_not_stop_below_limit():
    cond = MaxTokens(1000)
    result = cond.check(_ctx(total_input_tokens=400, total_output_tokens=400))
    assert result.should_stop is False


def test_max_tokens_stops_at_limit():
    cond = MaxTokens(1000)
    result = cond.check(_ctx(total_input_tokens=600, total_output_tokens=400))
    assert result.should_stop is True
    assert result.reason.code == "max_tokens"


def test_max_tokens_stops_above_limit():
    cond = MaxTokens(500)
    result = cond.check(_ctx(total_input_tokens=300, total_output_tokens=300))
    assert result.should_stop is True


def test_max_tokens_invalid():
    with pytest.raises(ValueError):
        MaxTokens(0)


def test_max_tokens_repr():
    assert "MaxTokens(2000)" == repr(MaxTokens(2000))


def test_max_tokens_reason_data():
    cond = MaxTokens(100)
    result = cond.check(_ctx(total_input_tokens=60, total_output_tokens=60))
    assert result.reason.data["limit"] == 100
    assert result.reason.data["cumulative_tokens"] == 120


# ---------------------------------------------------------------------------
# MaxCost
# ---------------------------------------------------------------------------


def test_max_cost_does_not_stop_below_limit():
    cond = MaxCost(1.0)
    assert cond.check(_ctx(cost_usd=0.5)).should_stop is False


def test_max_cost_stops_at_limit():
    cond = MaxCost(1.0)
    result = cond.check(_ctx(cost_usd=1.0))
    assert result.should_stop is True
    assert result.reason.code == "max_cost"


def test_max_cost_stops_above_limit():
    cond = MaxCost(0.50)
    assert cond.check(_ctx(cost_usd=0.75)).should_stop is True


def test_max_cost_invalid():
    with pytest.raises(ValueError):
        MaxCost(0.0)
    with pytest.raises(ValueError):
        MaxCost(-1.0)


def test_max_cost_repr():
    assert "MaxCost(2.5)" == repr(MaxCost(2.5))


# ---------------------------------------------------------------------------
# OnToolCall
# ---------------------------------------------------------------------------


def test_on_tool_call_no_match():
    cond = OnToolCall("search")
    assert cond.check(_ctx(tool_calls=["calculator"])).should_stop is False


def test_on_tool_call_match():
    cond = OnToolCall("search")
    result = cond.check(_ctx(tool_calls=["search"]))
    assert result.should_stop is True
    assert result.reason.code == "on_tool_call"
    assert result.reason.data["tool"] == "search"


def test_on_tool_call_multiple_watched():
    cond = OnToolCall("search", "browse")
    assert cond.check(_ctx(tool_calls=["browse"])).should_stop is True
    assert cond.check(_ctx(tool_calls=["calculate"])).should_stop is False


def test_on_tool_call_empty_calls():
    cond = OnToolCall("search")
    assert cond.check(_ctx(tool_calls=[])).should_stop is False


def test_on_tool_call_no_names():
    with pytest.raises(ValueError):
        OnToolCall()


def test_on_tool_call_repr():
    r = repr(OnToolCall("a", "b"))
    assert "OnToolCall" in r
    assert "'a'" in r


# ---------------------------------------------------------------------------
# AnyOf
# ---------------------------------------------------------------------------


def test_any_of_stops_on_first_match():
    cond = AnyOf(MaxTurns(3), MaxTokens(100))
    result = cond.check(_ctx(turn=3))
    assert result.should_stop is True
    assert result.reason.code == "max_turns"


def test_any_of_stops_on_second_match():
    cond = AnyOf(MaxTurns(10), MaxTokens(100))
    result = cond.check(_ctx(turn=2, total_input_tokens=60, total_output_tokens=50))
    assert result.should_stop is True
    assert result.reason.code == "max_tokens"


def test_any_of_continues_when_none_match():
    cond = AnyOf(MaxTurns(10), MaxTokens(1000))
    assert cond.check(_ctx(turn=2, total_input_tokens=100)).should_stop is False


def test_any_of_empty_raises():
    with pytest.raises(ValueError):
        AnyOf()


def test_any_of_repr():
    assert "AnyOf" in repr(AnyOf(MaxTurns(5), Never()))


def test_any_of_operator():
    cond = MaxTurns(5) | MaxTokens(100)
    assert isinstance(cond, AnyOf)


# ---------------------------------------------------------------------------
# AllOf
# ---------------------------------------------------------------------------


def test_all_of_stops_only_when_all_match():
    cond = AllOf(MaxTurns(5), MaxTokens(100))
    # Only MaxTurns triggered, not MaxTokens
    assert cond.check(_ctx(turn=5, total_input_tokens=10)).should_stop is False


def test_all_of_stops_when_all_match():
    cond = AllOf(MaxTurns(5), MaxTokens(100))
    result = cond.check(_ctx(turn=5, total_input_tokens=60, total_output_tokens=50))
    assert result.should_stop is True


def test_all_of_empty_raises():
    with pytest.raises(ValueError):
        AllOf()


def test_all_of_repr():
    assert "AllOf" in repr(AllOf(MaxTurns(5), Never()))


def test_all_of_operator():
    cond = MaxTurns(5) & MaxTokens(100)
    assert isinstance(cond, AllOf)


# ---------------------------------------------------------------------------
# NoneOf
# ---------------------------------------------------------------------------


def test_none_of_stops_when_no_child_stops():
    # Child (MaxTurns 10) says continue at turn=1 -> NoneOf stops
    cond = NoneOf(MaxTurns(10))
    result = cond.check(_ctx(turn=1))
    assert result.should_stop is True
    assert result.reason.code == "none_of"


def test_none_of_continues_when_child_stops():
    # Child (MaxTurns 1) says stop at turn=1 -> NoneOf continues
    cond = NoneOf(MaxTurns(1))
    result = cond.check(_ctx(turn=1))
    assert result.should_stop is False


def test_none_of_empty_raises():
    with pytest.raises(ValueError):
        NoneOf()


def test_none_of_repr():
    assert "NoneOf" in repr(NoneOf(MaxTurns(5)))


def test_invert_operator():
    cond = ~MaxTurns(5)
    assert isinstance(cond, NoneOf)


# ---------------------------------------------------------------------------
# Never
# ---------------------------------------------------------------------------


def test_never_never_stops():
    cond = Never()
    for turn in range(1, 100):
        assert cond.check(_ctx(turn=turn)).should_stop is False


def test_never_repr():
    assert repr(Never()) == "Never()"


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------


def test_any_of_reset_delegates():
    # Smoke test — reset() should not raise
    cond = AnyOf(MaxTurns(5), MaxTokens(1000))
    cond.reset()


def test_all_of_reset_delegates():
    cond = AllOf(MaxTurns(5), MaxTokens(1000))
    cond.reset()


def test_none_of_reset_delegates():
    cond = NoneOf(MaxTurns(5))
    cond.reset()


# ---------------------------------------------------------------------------
# StopCondition is abstract
# ---------------------------------------------------------------------------


def test_stop_condition_is_abstract():
    with pytest.raises(TypeError):
        StopCondition()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# MaxCost reason data
# ---------------------------------------------------------------------------


def test_max_cost_reason_data():
    cond = MaxCost(1.0)
    result = cond.check(_ctx(cost_usd=2.5))
    assert result.reason.data["limit"] == 1.0
    assert result.reason.data["cost_usd"] == 2.5


# ---------------------------------------------------------------------------
# AllOf reason semantics
# ---------------------------------------------------------------------------


def test_all_of_returns_last_triggered_reason():
    # Both conditions trigger; AllOf reports the reason from the last one.
    cond = AllOf(MaxTurns(5), MaxTokens(100))
    result = cond.check(_ctx(turn=5, total_input_tokens=60, total_output_tokens=50))
    assert result.should_stop is True
    assert result.reason.code == "max_tokens"


# ---------------------------------------------------------------------------
# Operator overloads evaluate correctly (not just type checks)
# ---------------------------------------------------------------------------


def test_or_operator_stops():
    cond = MaxTurns(3) | MaxTokens(100)
    assert cond.check(_ctx(turn=3)).should_stop is True


def test_and_operator_stops_only_when_both():
    cond = MaxTurns(3) & MaxCost(1.0)
    assert cond.check(_ctx(turn=3, cost_usd=0.5)).should_stop is False
    assert cond.check(_ctx(turn=3, cost_usd=2.0)).should_stop is True


def test_invert_operator_evaluates():
    cond = ~MaxTurns(10)
    # MaxTurns(10) continues at turn 1, so NoneOf stops.
    assert cond.check(_ctx(turn=1)).should_stop is True
    # MaxTurns(10) stops at turn 10, so NoneOf continues.
    assert cond.check(_ctx(turn=10)).should_stop is False


# ---------------------------------------------------------------------------
# Custom StopCondition subclass (README pattern) using messages
# ---------------------------------------------------------------------------


def test_custom_condition_reads_messages_and_metadata():
    class OnEmptyResponse(StopCondition):
        def check(self, ctx: TurnContext) -> StopResult:
            last = ctx.messages[-1] if ctx.messages else None
            if last and last.get("content") == "":
                return StopResult.stop("empty_response", "Empty content")
            return StopResult.continue_()

    cond = OnEmptyResponse()
    ctx = TurnContext(
        turn=1,
        messages=[{"role": "assistant", "content": ""}],
        metadata={"trace_id": "abc"},
    )
    result = cond.check(ctx)
    assert result.should_stop is True
    assert result.reason.code == "empty_response"
    assert ctx.metadata["trace_id"] == "abc"

    cond2 = OnEmptyResponse()
    assert cond2.check(TurnContext(turn=1)).should_stop is False
