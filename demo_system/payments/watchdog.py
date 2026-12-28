from collections.abc import Callable


class MemoryWatchdog:
    """Reports when process memory nears the container limit.

    A container killed by the kernel writes no last log line, but the runbook tells the engineer
    to look for one. So the service notices first, logs it and exits itself.
    """

    def __init__(
        self,
        limit_bytes: int,
        threshold: float,
        read_rss: Callable[[], int],
        on_breach: Callable[[int], None],
    ) -> None:
        self._limit = limit_bytes
        self._threshold = threshold
        self._read_rss = read_rss
        self._on_breach = on_breach
        self._breached = False

    def check(self) -> bool:
        rss = self._read_rss()
        if rss >= self._limit * self._threshold:
            if not self._breached:
                self._breached = True
                self._on_breach(rss)
            return True
        return False
