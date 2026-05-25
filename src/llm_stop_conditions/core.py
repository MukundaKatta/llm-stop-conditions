"""Composable stop conditions for LLM agent loops.

Define termination logic once, compose freely, and feed each turn to
:meth:`StopCondition.check` to get a :class:`StopResult`.

Example::

    from llm_stop_conditions import AnyOf, MaxTurns, MaxTokens, TurnContext

    stop = AnyOf(MaxTurns(20), MaxTokens(8000))

    # Inside your agent loop:
    ctx = TurnContext(
        turn=turn_number,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        messages=messages,
    )
    result = stop.check(ctx)
    if result.should_stop:
        break
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# TurnContext — data passed into each check
# ---------------------------------------------------------------------------


@dataclass
class TurnContext:
    """Snapshot of one agent loop turn.

    Attributes:
        turn:          1-based turn index (first turn = 1).
        input_tokens:  Input tokens used in this turn (0 if unknown).
        output_tokens: Output tokens used in this turn (0 if unknown).
        total_input_tokens:  Cumulative input tokens across all turns so far.
        total_output_tokens: Cumulative output tokens across all turns so far.
        cost_usd:      Cumulative USD cost so far (0.0 if not tracked).
        messages:      Current message list (may be empty).
        tool_calls:    Tool names called this turn (may be empty).
        metadata:      Arbitrary extra data the caller wants to thread through.
    """

    turn: int
    input_tokens: int = 0
    output_tokens: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    cost_usd: float = 0.0
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        """Total tokens this turn (input + output)."""
        return self.input_tokens + self.output_tokens

    @property
    def cumulative_tokens(self) -> int:
        """Cumulative tokens across all turns so far."""
        return self.total_input_tokens + self.total_output_tokens


# ---------------------------------------------------------------------------
# StopReason — why we stopped
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StopReason:
    """Why the agent loop was stopped.

    Attributes:
        code:    Short machine-readable code (e.g. ``"max_turns"``).
        message: Human-readable explanation.
        data:    Optional extra context (e.g. the limit value).
    """

    code: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.message


# ---------------------------------------------------------------------------
# StopResult — outcome of a single check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StopResult:
    """Result of calling :meth:`StopCondition.check`.

    Attributes:
        should_stop: ``True`` if the loop should terminate.
        reason:      :class:`StopReason` when ``should_stop`` is ``True``,
                     ``None`` otherwise.
    """

    should_stop: bool
    reason: StopReason | None = None

    @classmethod
    def stop(cls, code: str, message: str, **data: Any) -> StopResult:
        """Convenience constructor for a stopping result."""
        return cls(
            should_stop=True,
            reason=StopReason(code=code, message=message, data=dict(data)),
        )

    @classmethod
    def continue_(cls) -> StopResult:
        """Convenience constructor for a continue result."""
        return cls(should_stop=False)


_CONTINUE = StopResult.continue_()


# ---------------------------------------------------------------------------
# StopCondition — base class
# ---------------------------------------------------------------------------


class StopCondition(ABC):
    """Abstract base class for all stop conditions.

    Subclass and implement :meth:`check`.  Conditions can be combined with
    :class:`AnyOf`, :class:`AllOf`, and :class:`NoneOf`.
    """

    @abstractmethod
    def check(self, ctx: TurnContext) -> StopResult:
        """Evaluate whether the loop should stop given *ctx*.

        Args:
            ctx: Current turn snapshot.

        Returns:
            :class:`StopResult` indicating whether to stop and why.
        """

    def reset(self) -> None:
        """Reset any internal state (e.g. cumulative counters).

        No-op by default; override when stateful.
        """

    # ------------------------------------------------------------------
    # Operator overloads for ergonomic composition
    # ------------------------------------------------------------------

    def __or__(self, other: StopCondition) -> AnyOf:
        return AnyOf(self, other)

    def __and__(self, other: StopCondition) -> AllOf:
        return AllOf(self, other)

    def __invert__(self) -> NoneOf:
        return NoneOf(self)


# ---------------------------------------------------------------------------
# Built-in conditions
# ---------------------------------------------------------------------------


class MaxTurns(StopCondition):
    """Stop after *max_turns* turns.

    Args:
        max_turns: Maximum number of turns before stopping (inclusive).
    """

    def __init__(self, max_turns: int) -> None:
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        self._max = max_turns

    def check(self, ctx: TurnContext) -> StopResult:
        if ctx.turn >= self._max:
            return StopResult.stop(
                "max_turns",
                f"Reached maximum of {self._max} turns (current: {ctx.turn})",
                limit=self._max,
                turn=ctx.turn,
            )
        return _CONTINUE

    def __repr__(self) -> str:
        return f"MaxTurns({self._max})"


class MaxTokens(StopCondition):
    """Stop when cumulative token usage reaches *max_tokens*.

    Counts ``total_input_tokens + total_output_tokens`` from the context.

    Args:
        max_tokens: Token budget (cumulative, inclusive).
    """

    def __init__(self, max_tokens: int) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        self._max = max_tokens

    def check(self, ctx: TurnContext) -> StopResult:
        total = ctx.cumulative_tokens
        if total >= self._max:
            return StopResult.stop(
                "max_tokens",
                f"Cumulative tokens {total} reached limit {self._max}",
                limit=self._max,
                cumulative_tokens=total,
            )
        return _CONTINUE

    def __repr__(self) -> str:
        return f"MaxTokens({self._max})"


class MaxCost(StopCondition):
    """Stop when cumulative USD cost reaches *max_cost*.

    Args:
        max_cost: USD cost cap (cumulative, inclusive).
    """

    def __init__(self, max_cost: float) -> None:
        if max_cost <= 0:
            raise ValueError(f"max_cost must be > 0, got {max_cost}")
        self._max = max_cost

    def check(self, ctx: TurnContext) -> StopResult:
        if ctx.cost_usd >= self._max:
            return StopResult.stop(
                "max_cost",
                f"Cost ${ctx.cost_usd:.6f} reached limit ${self._max:.6f}",
                limit=self._max,
                cost_usd=ctx.cost_usd,
            )
        return _CONTINUE

    def __repr__(self) -> str:
        return f"MaxCost({self._max})"


class OnToolCall(StopCondition):
    """Stop when any of the specified tool names appear in ``ctx.tool_calls``.

    Args:
        *tool_names: One or more tool names that trigger a stop.
    """

    def __init__(self, *tool_names: str) -> None:
        if not tool_names:
            raise ValueError("At least one tool name is required")
        self._names: frozenset[str] = frozenset(tool_names)

    def check(self, ctx: TurnContext) -> StopResult:
        for name in ctx.tool_calls:
            if name in self._names:
                return StopResult.stop(
                    "on_tool_call",
                    f"Tool '{name}' triggered a stop",
                    tool=name,
                    watched=sorted(self._names),
                )
        return _CONTINUE

    def __repr__(self) -> str:
        names = ", ".join(repr(n) for n in sorted(self._names))
        return f"OnToolCall({names})"


# ---------------------------------------------------------------------------
# Composite conditions
# ---------------------------------------------------------------------------


class AnyOf(StopCondition):
    """Stop when *any* of the child conditions says to stop.

    Args:
        *conditions: One or more :class:`StopCondition` instances.
    """

    def __init__(self, *conditions: StopCondition) -> None:
        if not conditions:
            raise ValueError("AnyOf requires at least one condition")
        self._conditions = list(conditions)

    def check(self, ctx: TurnContext) -> StopResult:
        for cond in self._conditions:
            result = cond.check(ctx)
            if result.should_stop:
                return result
        return _CONTINUE

    def reset(self) -> None:
        for cond in self._conditions:
            cond.reset()

    def __repr__(self) -> str:
        parts = ", ".join(repr(c) for c in self._conditions)
        return f"AnyOf({parts})"


class AllOf(StopCondition):
    """Stop only when *all* child conditions say to stop.

    Returns the reason from the last condition that triggered.

    Args:
        *conditions: One or more :class:`StopCondition` instances.
    """

    def __init__(self, *conditions: StopCondition) -> None:
        if not conditions:
            raise ValueError("AllOf requires at least one condition")
        self._conditions = list(conditions)

    def check(self, ctx: TurnContext) -> StopResult:
        last: StopResult | None = None
        for cond in self._conditions:
            result = cond.check(ctx)
            if not result.should_stop:
                return _CONTINUE
            last = result
        return last if last is not None else _CONTINUE

    def reset(self) -> None:
        for cond in self._conditions:
            cond.reset()

    def __repr__(self) -> str:
        parts = ", ".join(repr(c) for c in self._conditions)
        return f"AllOf({parts})"


class NoneOf(StopCondition):
    """Stop when *none* of the child conditions say to stop.

    Useful for inverting: ``NoneOf(cond)`` stops when *cond* would continue.
    This is primarily useful as a building block for more complex logic.

    Note: Triggers a synthetic stop reason of ``"none_of"`` when no child
    wants to stop (i.e., all children return continue).

    Args:
        *conditions: One or more :class:`StopCondition` instances.
    """

    def __init__(self, *conditions: StopCondition) -> None:
        if not conditions:
            raise ValueError("NoneOf requires at least one condition")
        self._conditions = list(conditions)

    def check(self, ctx: TurnContext) -> StopResult:
        for cond in self._conditions:
            result = cond.check(ctx)
            if result.should_stop:
                # At least one wants to stop -> NoneOf says continue
                return _CONTINUE
        # None of them want to stop -> NoneOf triggers
        return StopResult.stop(
            "none_of",
            "No child condition triggered a stop",
        )

    def reset(self) -> None:
        for cond in self._conditions:
            cond.reset()

    def __repr__(self) -> str:
        parts = ", ".join(repr(c) for c in self._conditions)
        return f"NoneOf({parts})"


class Never(StopCondition):
    """A condition that never stops — useful as a no-op placeholder."""

    def check(self, ctx: TurnContext) -> StopResult:
        return _CONTINUE

    def __repr__(self) -> str:
        return "Never()"
