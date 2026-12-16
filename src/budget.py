"""Token cost tracking with deterministic daily budget enforcement."""

from __future__ import annotations

from dataclasses import dataclass


class BudgetExceededError(RuntimeError):
    """Raised when accumulated API cost exceeds DAILY_BUDGET_USD."""


# Approximate per-1M token pricing (USD): (input_rate, output_rate)
LLM_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "command-a-03-2025": (2.50, 10.00),
    "command-r-plus": (2.50, 10.00),
}


@dataclass
class TokenBudgetManager:
    """Tracks exact LLM token usage against a daily USD cap."""

    daily_budget_usd: float = 1.00
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_total_tokens: int = 0
    llm_cost_usd: float = 0.0

    @property
    def total_cost_usd(self) -> float:
        """Return total LLM cost in USD."""
        return round(self.llm_cost_usd, 8)

    def check_budget(self) -> None:
        """Raise BudgetExceededError if total_cost_usd exceeds daily_budget_usd."""
        if self.total_cost_usd > self.daily_budget_usd:
            raise BudgetExceededError(
                f"Daily budget exceeded: ${self.total_cost_usd:.6f} > ${self.daily_budget_usd:.2f}"
            )

    def _resolve_rates(self, model: str) -> tuple[float, float]:
        """Match exact model name or snapshot prefix (e.g., gpt-4o-mini-2024-07-18)."""
        if model in LLM_PRICING_PER_1M:
            return LLM_PRICING_PER_1M[model]
        for prefix, rates in sorted(
            LLM_PRICING_PER_1M.items(), key=lambda kv: len(kv[0]), reverse=True
        ):
            if model.startswith(prefix):
                return rates
        return (0.15, 0.60)

    def record_llm(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Record exact LLM token counts and return incremental cost."""
        in_rate, out_rate = self._resolve_rates(model)
        cost = (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate
        self.llm_input_tokens += input_tokens
        self.llm_output_tokens += output_tokens
        self.llm_total_tokens += input_tokens + output_tokens
        self.llm_cost_usd += cost
        self.check_budget()
        return cost

    def get_summary(self) -> dict[str, float | int]:
        """Return a serializable cost summary matching contracts.md."""
        return {
            "llm_input_tokens": self.llm_input_tokens,
            "llm_output_tokens": self.llm_output_tokens,
            "llm_total_tokens": self.llm_total_tokens,
            "llm_cost_usd": round(self.llm_cost_usd, 6),
            "total_cost_usd": round(self.total_cost_usd, 6),
        }
