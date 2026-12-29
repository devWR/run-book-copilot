"""The cost part of a run record, the same for both evals."""

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from core.usage import Price, Usage, price


def cost_entry(usage: Mapping[str, Usage] | None, prices: Mapping[str, Price]) -> dict[str, Any]:
    """`cost` is None when it is not known, for example for a deployment without a price."""
    if usage is None:
        return {"usage": None, "cost": None}
    cost = price(usage, prices)
    return {
        "usage": {name: asdict(used) for name, used in usage.items()},
        "cost": None if cost is None else asdict(cost),
    }


def format_cost(name: str, entry: Mapping[str, Any]) -> str:
    cost = entry["cost"]
    if cost is None:
        return f"{name}: no cost (usage or price missing)"
    return f"{name}: ${cost['billed_usd']:.4f}, ${cost['full_price_usd']:.4f} without cached input"
