# llm-stop-conditions

[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/llm-stop-conditions.svg)](https://pypi.org/project/llm-stop-conditions/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Composable stop conditions for LLM agent loops.** Max iterations, max USD, max tokens, max seconds, no-progress, custom. Zero deps.

```python
from llm_stop_conditions import (
    StopConditions, StopReached,
    MaxIters, MaxUsd, MaxTokens, MaxSeconds, NoProgress, Custom,
)

conds = StopConditions(
    MaxIters(50),
    MaxUsd(5.00),
    MaxTokens(input_cap=200_000, output_cap=50_000),
    MaxSeconds(300, started_at_key="started_at_s"),
    Custom("user_canceled", lambda s: s.get("user_canceled") is True),
)

import time
state = {"iter": 0, "usd": 0.0, "started_at_s": time.monotonic()}

for it in range(10_000):
    state["iter"] = it
    trip = conds.evaluate(state)
    if trip:
        print(f"stopping: {trip.condition_name} ({trip.reason})")
        break
    state["usd"] = run_one_step(...)
```

Prefer raising? `conds.assert_ok(state)` raises `StopReached(trip)` when anything trips.

## Why

Every agent loop reinvents these checks. Some get them right (the loop stops before the bill grows). Most get them slightly wrong (the loop has fifteen `if iter > N: break` lines and one of them references the wrong counter).

`llm-stop-conditions` is one place to register all your stop reasons, in priority order. `evaluate(state)` runs them all and returns the first `Trip` — a named tuple of `(condition_name, reason)` you can log, surface to the LLM, or raise.

## Built-in conditions

| Condition | Trips when |
|---|---|
| `MaxIters(limit, iter_key="iter")` | `state[iter_key] >= limit` |
| `MaxUsd(limit, usd_key="usd")` | `state[usd_key] >= limit` |
| `MaxTokens(input_cap=…, output_cap=…)` | either cap reached |
| `MaxSeconds(seconds, started_at_key="started_at_s")` | `now - state[started_at_key] >= seconds` |
| `NoProgress(window, predicate)` | last `window` recorded events all match `predicate` |
| `Custom(name, predicate)` | predicate returns a truthy value (string = reason) |

You can also write your own by subclassing `StopCondition` (set `self.name`, implement `check(state) -> Trip | None`).

## Install

```bash
pip install llm-stop-conditions
```

## API

```python
@dataclass(frozen=True)
class Trip:
    condition_name: str
    reason: str

conds = StopConditions(*conditions)
conds.add(condition)
conds.conditions                  # list copy
len(conds)
conds.evaluate(state) -> Trip | None
conds.assert_ok(state)            # raises StopReached if any trip
```

`NoProgress` has internal state — construct one per loop and call `.record(event)` per step.

## Companion libraries

- [`agent-deadline`](https://github.com/MukundaKatta/agent-deadline) — focused wall-clock deadline. Use `MaxSeconds` here to bring it into the unified evaluator.
- [`agentleash`](https://github.com/MukundaKatta/agentleash) — caps + audit. `MaxUsd` here is the lightweight cousin.
- [`tool-loop-guard`](https://github.com/MukundaKatta/tool-loop-guard) — different concern (same-tool-repeat). Compose with `NoProgress` for a fuller picture.

## License

MIT
