"""What model calls used and what that costs. It works with tracing off."""

from collections.abc import Iterable, Mapping
from dataclasses import astuple, dataclass
from typing import Any, Protocol

_PER_TOKENS = 1_000_000


class Price(Protocol):
    @property
    def input(self) -> float: ...
    @property
    def cached_input(self) -> float | None: ...
    @property
    def output(self) -> float: ...


@dataclass(frozen=True)
class Usage:
    calls: int = 0
    # Includes the cached ones, as the API reports it.
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    # Replies that did not say what they used. Their cost is unknown, not zero.
    unmetered: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(*(a + b for a, b in zip(astuple(self), astuple(other), strict=True)))

    def __sub__(self, other: "Usage") -> "Usage":
        return Usage(*(a - b for a, b in zip(astuple(self), astuple(other), strict=True)))


@dataclass(frozen=True)
class Cost:
    billed_usd: float
    # Every input token at the uncached price. The cached share depends on how recently the same
    # prompt was sent, so this one is steadier between runs.
    full_price_usd: float


def int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def usage_of(response: Any) -> Usage:
    """The usage of one reply, counted as one call."""
    usage = getattr(response, "usage", None)
    input_tokens = int_or_none(getattr(usage, "prompt_tokens", None))
    if input_tokens is None:
        return Usage(calls=1, unmetered=1)
    details = getattr(usage, "prompt_tokens_details", None)
    return Usage(
        calls=1,
        input_tokens=input_tokens,
        cached_tokens=int_or_none(getattr(details, "cached_tokens", None)) or 0,
        output_tokens=int_or_none(getattr(usage, "completion_tokens", None)) or 0,
    )


def since(before: Mapping[str, Usage], after: Mapping[str, Usage]) -> dict[str, Usage]:
    """What was used between two snapshots of one client."""
    used = {name: usage - before.get(name, Usage()) for name, usage in after.items()}
    return {name: usage for name, usage in used.items() if usage != Usage()}


def total(parts: Iterable[Mapping[str, Usage]]) -> dict[str, Usage]:
    """Several clients or runs added up."""
    out: dict[str, Usage] = {}
    for part in parts:
        for name, usage in part.items():
            out[name] = out.get(name, Usage()) + usage
    return out


def price(usage: Mapping[str, Usage], prices: Mapping[str, Price]) -> Cost | None:
    """None when any part cannot be priced, because a partial sum would look like a saving."""
    billed = full = 0.0
    for deployment, used in usage.items():
        rate = prices.get(deployment)
        if rate is None or used.unmetered:
            return None
        cached_rate = rate.input if rate.cached_input is None else rate.cached_input
        output = used.output_tokens * rate.output
        fresh = used.input_tokens - used.cached_tokens
        billed += fresh * rate.input + used.cached_tokens * cached_rate + output
        full += used.input_tokens * rate.input + output
    return Cost(billed / _PER_TOKENS, full / _PER_TOKENS)
