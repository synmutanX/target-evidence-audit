"""Per-run model-call, token and cost budget enforcement."""

from __future__ import annotations

from collections.abc import Mapping
from threading import Lock
from typing import Any

MAX_MODEL_CALLS_REASON = "max_model_calls_per_run"
MAX_TOKENS_REASON = "max_tokens_per_run"
MAX_COST_REASON = "max_cost_usd_per_run"


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _usage_total_tokens(usage: Any) -> int:
    if isinstance(usage, Mapping):
        value = usage.get("total_tokens", 0)
    else:
        value = getattr(usage, "total_tokens", 0)
    return int(value or 0)


def _usage_cost_usd(usage: Any) -> float | None:
    if isinstance(usage, Mapping):
        value = usage.get("cost_usd")
    else:
        value = getattr(usage, "cost_usd", None)
    if value is None:
        return None
    return float(value)


class RunBudget:
    """Thread-safe budget shared by model calls within one run."""

    def __init__(
        self,
        max_model_calls: int | None = None,
        max_tokens: int | None = None,
        max_cost_usd: float | None = None,
    ) -> None:
        self.max_model_calls = max_model_calls
        self.max_tokens = max_tokens
        self.max_cost_usd = max_cost_usd
        self.model_calls = 0
        self.total_tokens = 0
        self.total_cost_usd: float | None = 0.0
        self.stopped = False
        self.stop_reason: str | None = None
        self._lock = Lock()

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> RunBudget:
        """Build a budget from a config mapping, treating missing limits as unlimited."""
        values = config or {}
        return cls(
            max_model_calls=_optional_int(values.get("max_model_calls_per_run")),
            max_tokens=_optional_int(values.get("max_tokens_per_run")),
            max_cost_usd=_optional_float(values.get("max_cost_usd_per_run")),
        )

    def _mark_stopped(self, reason: str) -> str:
        self.stopped = True
        if self.stop_reason is None:
            self.stop_reason = reason
        return self.stop_reason

    def try_begin_call(self) -> str | None:
        """Reserve a model call or return the reason the run must stop."""
        with self._lock:
            if self.stopped:
                return self.stop_reason
            if self.max_model_calls is not None and self.model_calls >= self.max_model_calls:
                return self._mark_stopped(MAX_MODEL_CALLS_REASON)
            if self.max_tokens is not None and self.total_tokens >= self.max_tokens:
                return self._mark_stopped(MAX_TOKENS_REASON)
            self.model_calls += 1
            return None

    def record_usage(self, usage: Any) -> str | None:
        """Record model usage and return a stop reason if a cap is reached."""
        with self._lock:
            self.total_tokens += _usage_total_tokens(usage)
            call_cost = _usage_cost_usd(usage)
            if self.total_cost_usd is None or call_cost is None:
                self.total_cost_usd = None
            else:
                self.total_cost_usd += call_cost

            if self.stopped:
                return self.stop_reason
            if self.max_model_calls is not None and self.model_calls >= self.max_model_calls:
                return self._mark_stopped(MAX_MODEL_CALLS_REASON)
            if self.max_tokens is not None and self.total_tokens >= self.max_tokens:
                return self._mark_stopped(MAX_TOKENS_REASON)
            if (
                self.max_cost_usd is not None
                and self.total_cost_usd is not None
                and self.total_cost_usd >= self.max_cost_usd
            ):
                return self._mark_stopped(MAX_COST_REASON)
            return None

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable view of the budget state."""
        with self._lock:
            return {
                "max_model_calls_per_run": self.max_model_calls,
                "max_tokens_per_run": self.max_tokens,
                "max_cost_usd_per_run": self.max_cost_usd,
                "model_calls": self.model_calls,
                "total_tokens": self.total_tokens,
                "total_cost_usd": self.total_cost_usd,
                "stopped": self.stopped,
                "stop_reason": self.stop_reason,
                "cost_cap_enforced": (
                    self.max_cost_usd is not None and self.total_cost_usd is not None
                ),
            }
