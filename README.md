# llm-stop-conditions

Composable stop conditions for LLM agent loops.

Define termination logic once, compose with `|` / `&` / `~` operators, and call `.check(ctx)` each turn.

## Install

```bash
pip install llm-stop-conditions
```

## Usage

```python
from llm_stop_conditions import AnyOf, MaxTurns, MaxTokens, MaxCost, TurnContext

stop = AnyOf(MaxTurns(20), MaxTokens(8000), MaxCost(0.10))

# Inside your agent loop
for turn in range(1, 100):
    response = client.messages.create(...)

    ctx = TurnContext(
        turn=turn,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        cost_usd=running_cost,
        tool_calls=[b.name for b in response.content if b.type == "tool_use"],
    )

    result = stop.check(ctx)
    if result.should_stop:
        print(f"Stopped: {result.reason}")
        break
```

## Operator overloads

```python
# AnyOf — stop when either fires
stop = MaxTurns(20) | MaxTokens(8000)

# AllOf — stop only when both fire simultaneously
stop = MaxTurns(20) & MaxCost(1.0)

# NoneOf (invert) — stop when the condition does NOT fire
stop = ~MaxTurns(100)  # stop when we're still below 100 turns (odd, but valid)
```

## Built-in conditions

| Class | Description |
|-------|-------------|
| `MaxTurns(n)` | Stop after *n* turns (1-based, inclusive). |
| `MaxTokens(n)` | Stop when cumulative `input + output` tokens reach *n*. |
| `MaxCost(usd)` | Stop when cumulative USD cost reaches *usd*. |
| `OnToolCall(*names)` | Stop when any listed tool name appears in the current turn's calls. |
| `Never()` | Never stops — useful as a no-op placeholder. |

## Composite conditions

| Class | Description |
|-------|-------------|
| `AnyOf(*conds)` | Stop when **any** child condition says to stop. |
| `AllOf(*conds)` | Stop only when **all** child conditions say to stop. |
| `NoneOf(*conds)` | Stop when **none** of the children want to stop. |

## Custom condition

```python
from llm_stop_conditions import StopCondition, StopResult, TurnContext

class OnEmptyResponse(StopCondition):
    def check(self, ctx: TurnContext) -> StopResult:
        last = ctx.messages[-1] if ctx.messages else None
        if last and last.get("content") == "":
            return StopResult.stop("empty_response", "Model returned empty content")
        return StopResult.continue_()
```

## TurnContext fields

| Field | Type | Description |
|-------|------|-------------|
| `turn` | `int` | 1-based turn index. |
| `input_tokens` | `int` | Input tokens this turn. |
| `output_tokens` | `int` | Output tokens this turn. |
| `total_input_tokens` | `int` | Cumulative input tokens so far. |
| `total_output_tokens` | `int` | Cumulative output tokens so far. |
| `cost_usd` | `float` | Cumulative USD cost so far. |
| `messages` | `list[dict]` | Current message list. |
| `tool_calls` | `list[str]` | Tool names called this turn. |
| `metadata` | `dict` | Arbitrary extra data. |

## License

MIT
