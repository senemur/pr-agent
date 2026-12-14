"""Lightweight token-cost estimation table (USD per 1M tokens)."""

# Approximate public API pricing (USD per 1,000,000 tokens): (input_price, output_price).
# Unknown or free-tier models default to (0.0, 0.0).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a single call based on model name and token counts."""
    normalized = model.lower()
    for prefix, (in_rate, out_rate) in MODEL_PRICING_PER_1M.items():
        if prefix in normalized:
            cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000
            return round(cost, 6)
    return 0.0
