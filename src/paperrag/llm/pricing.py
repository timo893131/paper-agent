"""Token cost accounting from pricing.yaml. Unknown models cost None, never a guess."""

from functools import lru_cache
from pathlib import Path

import yaml

from .base import Usage

_PRICING_FILE = Path(__file__).with_name("pricing.yaml")
LOCAL_PROVIDERS = {"ollama", "fake"}


@lru_cache
def load_pricing() -> dict:
    return yaml.safe_load(_PRICING_FILE.read_text())["models"]


def cost_usd(provider: str, model: str, usage: Usage) -> float | None:
    """Cost of one call in USD; 0.0 for local models, None when the price is unknown."""
    if provider in LOCAL_PROVIDERS:
        return 0.0
    entry = load_pricing().get(model)
    if entry is None:
        return None
    total_input = usage.input_tokens + usage.cache_read_tokens
    tier = entry
    long_context = entry.get("long_context")
    if long_context and total_input > long_context["threshold_input_tokens"]:
        tier = long_context
    cached_rate = tier.get("cached_input", tier["input"])
    dollars = (
        usage.input_tokens * tier["input"]
        + usage.cache_read_tokens * cached_rate
        + usage.output_tokens * tier["output"]
    ) / 1_000_000
    return round(dollars, 8)
