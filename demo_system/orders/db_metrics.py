import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from opentelemetry.metrics import CallbackOptions, Meter, Observation

# Include the runbook thresholds (20 ms normal, 200 ms and 500 ms slow) as bucket edges.
_DURATION_BUCKETS_SECONDS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2.5, 5, 10]


class DbMetrics:
    """The database metrics that the SQLAlchemy instrumentation does not emit.

    It exports only `db.client.connection.count`. The pool maximum, the number of callers waiting
    for a connection and the query duration are what the pool-exhaustion and slow-query runbooks
    query, so the service records them itself, under the OpenTelemetry semantic-convention names.
    """

    def __init__(
        self,
        meter: Meter,
        max_connections: int,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._max = max_connections
        self._clock = clock
        self._pending = 0
        self._lock = threading.Lock()
        meter.create_observable_gauge(
            "db.client.connection.max",
            callbacks=[self._observe_max],
            unit="{connection}",
            description="Maximum number of connections the pool allows",
        )
        meter.create_observable_gauge(
            "db.client.connection.pending_requests",
            callbacks=[self._observe_pending],
            unit="{request}",
            description="Requests waiting for a connection from the pool",
        )
        self._duration = meter.create_histogram(
            "db.client.operation.duration",
            unit="s",
            description="Duration of database operations",
            explicit_bucket_boundaries_advisory=_DURATION_BUCKETS_SECONDS,
        )

    def _observe_max(self, _options: CallbackOptions) -> Iterator[Observation]:
        yield Observation(self._max)

    def _observe_pending(self, _options: CallbackOptions) -> Iterator[Observation]:
        yield Observation(self._pending)

    @contextmanager
    def waiting(self) -> Iterator[None]:
        with self._lock:
            self._pending += 1
        try:
            yield
        finally:
            with self._lock:
                self._pending -= 1

    @contextmanager
    def timed_query(self, operation: str, collection: str) -> Iterator[None]:
        start = self._clock()
        try:
            yield
        finally:
            self._duration.record(
                self._clock() - start,
                {"db.operation.name": operation, "db.collection.name": collection},
            )
