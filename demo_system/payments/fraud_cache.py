import threading
from collections import OrderedDict


class FraudCache:
    """In-process cache of fraud-rule results, keyed by card fingerprint.

    With a bound it evicts the oldest entry. With no bound, or in leak mode, it only grows: that
    is the memory-leak fault the payments runbooks describe.
    """

    def __init__(self, max_entries: int | None, entry_bytes: int, leak_entry_bytes: int) -> None:
        self._max = max_entries or None
        self._entry_bytes = entry_bytes
        self._leak_entry_bytes = leak_entry_bytes
        self._entries: OrderedDict[str, bytearray] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def bytes_held(self) -> int:
        return sum(len(v) for v in self._entries.values())

    def lookup(self, fingerprint: str, leak: bool) -> bool:
        with self._lock:
            if fingerprint in self._entries:
                self._entries.move_to_end(fingerprint)
                return True
            # A real bytearray, not a counter: the process memory metric must really rise.
            self._entries[fingerprint] = bytearray(
                self._leak_entry_bytes if leak else self._entry_bytes
            )
            if self._max is not None and not leak:
                while len(self._entries) > self._max:
                    self._entries.popitem(last=False)
            return False
