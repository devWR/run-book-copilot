import re
from collections.abc import Mapping
from dataclasses import dataclass

_UNITS = {"Ki": 1024, "Mi": 1024**2, "Gi": 1024**3}
_QUANTITY = re.compile(r"^(\d+)(Ki|Mi|Gi)?$")


@dataclass(frozen=True)
class PaymentsSettings:
    processor: str
    processor_timeout_seconds: float
    # None means no bound: an unset or zero PAYMENTS_FRAUD_CACHE_MAX_ENTRIES is the known leak.
    fraud_cache_max_entries: int | None
    memory_limit_bytes: int
    # The fields below tune the demo faults; the corpus does not document them.
    error_rate: float
    processor_latency_seconds: float
    cache_entry_bytes: int
    leak_entry_bytes: int


def _quantity(value: str) -> int:
    match = _QUANTITY.match(value.strip())
    if not match:
        raise ValueError(f"cannot read memory quantity {value!r}")
    return int(match.group(1)) * _UNITS.get(match.group(2), 1)


def load_payments_settings(env: Mapping[str, str]) -> PaymentsSettings:
    processor = env.get("PAYMENTS_PROCESSOR", "primary").strip()
    if processor not in ("primary", "fallback"):
        raise ValueError("PAYMENTS_PROCESSOR must be 'primary' or 'fallback'")
    bound = env.get("PAYMENTS_FRAUD_CACHE_MAX_ENTRIES", "").strip()
    return PaymentsSettings(
        processor=processor,
        processor_timeout_seconds=float(env.get("PAYMENTS_PROCESSOR_TIMEOUT_SECONDS", "1.5")),
        fraud_cache_max_entries=int(bound) or None if bound else None,
        memory_limit_bytes=_quantity(env.get("PAYMENTS_MEMORY_LIMIT", "512Mi")),
        error_rate=float(env.get("PAYMENTS_FAULT_ERROR_RATE", "0.5")),
        processor_latency_seconds=float(env.get("PAYMENTS_PROCESSOR_LATENCY_SECONDS", "0.03")),
        cache_entry_bytes=int(env.get("PAYMENTS_CACHE_ENTRY_BYTES", "1024")),
        leak_entry_bytes=int(env.get("PAYMENTS_LEAK_ENTRY_BYTES", "262144")),
    )
