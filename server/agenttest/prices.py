"""What a run costs: Anthropic's first-party prices per million tokens for the Claude models, and an
estimate before a run. A model not listed (any OpenAI or other model, a dated Claude id) shows its
tokens and no cost. Check https://www.anthropic.com/pricing before trusting a figure."""

from __future__ import annotations

AS_OF = "2026-12"
# model: (input, output) in USD per million tokens. Requests here send no caching, so every input
# token is billed at the input price.
PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
}
# Tokens per trap run for the estimate: a trap takes two to four calls, each resending the
# conversation so far. On Claude Opus 5.5, Sonnet 5.5, Haiku 5.5 and Sonnet 4.6 this profile comes
# to $0.67 for the nine, close to the $0.68 they cost together in the harness's runs.
PROFILE = {"in": 2700, "out": 1100}


def price(model: str) -> tuple[float, float] | None:
    return PRICES.get(str(model or "").strip().lower())


def cost(model: str, in_tokens: int, out_tokens: int) -> float | None:
    p = price(model)
    if p is None:
        return None
    return round((in_tokens * p[0] + out_tokens * p[1]) / 1_000_000, 6)


def estimate(model: str, runs: int) -> float | None:
    """What `runs` trap runs should cost on `model`, or None when its price is not listed."""
    p = price(model)
    if p is None:
        return None
    return round(runs * (PROFILE["in"] * p[0] + PROFILE["out"] * p[1]) / 1_000_000, 4)
