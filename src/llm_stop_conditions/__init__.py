"""llm-stop-conditions - composable stop conditions for agent loops.

Every agent loop has a few stop conditions: max iterations, max wall
time, max USD, max tokens, no-progress. People roll their own each time.
`StopConditions` is the one-line evaluator that takes a dict of current
state and returns the first condition that trips.

    from llm_stop_conditions import (
        StopConditions, MaxIters, MaxUsd, MaxTokens, MaxSeconds,
        NoProgress, Custom,
    )

    conds = StopConditions(
        MaxIters(50),
        MaxUsd(5.00),
        MaxTokens(input_cap=200_000, output_cap=50_000),
        MaxSeconds(300, started_at_key="started_at_s"),
        NoProgress(window=5, predicate=lambda window: all(
            ev.get("tool_name") == ev.get("prev_tool_name") for ev in window
        )),
        Custom("user_canceled", lambda s: s.get("user_canceled") is True),
    )

    for it in range(10_000):
        state = build_state(...)
        trip = conds.evaluate(state)
        if trip:
            print(f"stopping: {trip.condition_name} ({trip.reason})")
            break

`evaluate()` returns the first `Trip` from the conditions in
registration order, or `None` if none trip. Each condition is a
callable with a `name` attribute and a `check(state) -> Trip | None`
method, so you can write your own.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Iterable

__version__ = "0.1.0"
__all__ = [
    "StopConditions",
    "StopCondition",
    "Trip",
    "MaxIters",
    "MaxUsd",
    "MaxTokens",
    "MaxSeconds",
    "NoProgress",
    "Custom",
    "StopReached",
]


@dataclass(frozen=True)
class Trip:
    """A condition that fired, with its name and the human reason."""

    condition_name: str
    reason: str


class StopReached(RuntimeError):
    """Raise this from your loop when `evaluate()` returns a Trip and you
    want a stack-trace-friendly exit. Carries the Trip on `.trip`.
    """

    def __init__(self, trip: Trip):
        self.trip = trip
        super().__init__(f"{trip.condition_name}: {trip.reason}")


class StopCondition:
    """Base class for stop conditions. Subclasses set `name` and implement
    `check(state)`.

    `name` should be short and stable (it shows up in `Trip.condition_name`).
    """

    name: str = "stop_condition"

    def check(self, state: dict[str, Any]) -> Trip | None:
        raise NotImplementedError


class StopConditions:
    """Ordered set of `StopCondition` objects.

    `evaluate(state)` runs each condition in registration order and returns
    the first `Trip`, or None.
    """

    def __init__(self, *conditions: StopCondition) -> None:
        self._conditions: list[StopCondition] = list(conditions)

    def add(self, condition: StopCondition) -> None:
        self._conditions.append(condition)

    @property
    def conditions(self) -> list[StopCondition]:
        return list(self._conditions)

    def __len__(self) -> int:
        return len(self._conditions)

    def evaluate(self, state: dict[str, Any]) -> Trip | None:
        for c in self._conditions:
            t = c.check(state)
            if t is not None:
                return t
        return None

    def assert_ok(self, state: dict[str, Any]) -> None:
        """`evaluate(state)`, raise `StopReached` if any condition trips."""
        trip = self.evaluate(state)
        if trip is not None:
            raise StopReached(trip)


# ---- built-in conditions --------------------------------------------------


class MaxIters(StopCondition):
    """Trip when `state[iter_key]` reaches `limit`."""

    def __init__(self, limit: int, *, iter_key: str = "iter") -> None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        self.limit = limit
        self.iter_key = iter_key
        self.name = "max_iters"

    def check(self, state: dict[str, Any]) -> Trip | None:
        value = state.get(self.iter_key, 0)
        if isinstance(value, (int, float)) and value >= self.limit:
            return Trip(
                self.name,
                f"iter={value} reached limit={self.limit}",
            )
        return None


class MaxUsd(StopCondition):
    """Trip when `state[usd_key]` reaches `limit`."""

    def __init__(self, limit: float, *, usd_key: str = "usd") -> None:
        if limit <= 0:
            raise ValueError("limit must be > 0")
        self.limit = float(limit)
        self.usd_key = usd_key
        self.name = "max_usd"

    def check(self, state: dict[str, Any]) -> Trip | None:
        value = state.get(self.usd_key, 0)
        if isinstance(value, (int, float)) and value >= self.limit:
            return Trip(
                self.name,
                f"usd={value:.4f} reached limit=${self.limit:.4f}",
            )
        return None


class MaxTokens(StopCondition):
    """Trip when input OR output token totals reach their caps.

    Pass `input_cap=None` to disable the input check, same for `output_cap`.
    """

    def __init__(
        self,
        input_cap: int | None = None,
        output_cap: int | None = None,
        *,
        input_key: str = "input_tokens",
        output_key: str = "output_tokens",
    ) -> None:
        if input_cap is None and output_cap is None:
            raise ValueError("at least one of input_cap, output_cap must be set")
        self.input_cap = input_cap
        self.output_cap = output_cap
        self.input_key = input_key
        self.output_key = output_key
        self.name = "max_tokens"

    def check(self, state: dict[str, Any]) -> Trip | None:
        if self.input_cap is not None:
            v = state.get(self.input_key, 0)
            if isinstance(v, (int, float)) and v >= self.input_cap:
                return Trip(
                    self.name,
                    f"input_tokens={v} reached cap={self.input_cap}",
                )
        if self.output_cap is not None:
            v = state.get(self.output_key, 0)
            if isinstance(v, (int, float)) and v >= self.output_cap:
                return Trip(
                    self.name,
                    f"output_tokens={v} reached cap={self.output_cap}",
                )
        return None


class MaxSeconds(StopCondition):
    """Trip when current time minus `state[started_at_key]` exceeds `seconds`.

    Uses `time.monotonic()` by default; override via `clock=` for tests.
    """

    def __init__(
        self,
        seconds: float,
        *,
        started_at_key: str = "started_at_s",
        clock: Callable[[], float] | None = None,
    ) -> None:
        if seconds <= 0:
            raise ValueError("seconds must be > 0")
        self.seconds = float(seconds)
        self.started_at_key = started_at_key
        import time

        self._clock = clock or time.monotonic
        self.name = "max_seconds"

    def check(self, state: dict[str, Any]) -> Trip | None:
        started = state.get(self.started_at_key)
        if not isinstance(started, (int, float)):
            return None
        elapsed = self._clock() - float(started)
        if elapsed >= self.seconds:
            return Trip(
                self.name,
                f"elapsed={elapsed:.2f}s reached cap={self.seconds:.2f}s",
            )
        return None


class NoProgress(StopCondition):
    """Trip when the last `window` recorded events all fail `predicate`.

    Records are appended via `record(event)` per step. The predicate is
    `(window: list[event]) -> bool` and trips when it returns True.

    Typical use: detect "agent has been calling the same tool every step
    for the last 5 steps."

    Note: this condition has internal state. Construct one per loop.
    """

    def __init__(
        self,
        window: int,
        predicate: Callable[[list[Any]], bool],
        *,
        name: str = "no_progress",
    ) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.predicate = predicate
        self.name = name
        self._buf: deque[Any] = deque(maxlen=window)

    def record(self, event: Any) -> None:
        """Append an event to the rolling window."""
        self._buf.append(event)

    def check(self, state: dict[str, Any]) -> Trip | None:
        if len(self._buf) < self.window:
            return None
        if self.predicate(list(self._buf)):
            return Trip(
                self.name,
                f"no-progress predicate true over window of {self.window}",
            )
        return None


class Custom(StopCondition):
    """Wrap a predicate callable as a stop condition.

    The predicate returns either a string reason (treated as trip) or
    None / False (treated as no trip). Returning a True-y string is the
    canonical "trip with this reason" pattern.
    """

    def __init__(
        self,
        name: str,
        predicate: Callable[[dict[str, Any]], str | bool | None],
    ) -> None:
        self.name = name
        self.predicate = predicate

    def check(self, state: dict[str, Any]) -> Trip | None:
        out = self.predicate(state)
        if out is None or out is False:
            return None
        if isinstance(out, str):
            return Trip(self.name, out)
        if out is True:
            return Trip(self.name, "custom condition tripped")
        return None
