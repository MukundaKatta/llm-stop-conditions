"""Composable stop conditions for LLM agent loops."""

from __future__ import annotations

from llm_stop_conditions.core import (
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

__all__ = [
    "StopCondition",
    "StopResult",
    "StopReason",
    "TurnContext",
    "MaxTurns",
    "MaxTokens",
    "MaxCost",
    "OnToolCall",
    "AnyOf",
    "AllOf",
    "NoneOf",
    "Never",
]
__version__ = "0.1.0"
