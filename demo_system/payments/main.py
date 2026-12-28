import logging
import os
import random
import threading
import time

import psutil

from demo_system.common.faults import FaultSwitch, read_admin_token
from demo_system.common.telemetry import (
    configure_telemetry,
    flush_telemetry,
    load_telemetry_settings,
)
from demo_system.payments.app import FAULTS, create_app
from demo_system.payments.settings import load_payments_settings
from demo_system.payments.watchdog import MemoryWatchdog

# Leaves the final log line and flush room to run before the kernel limit is reached.
_THRESHOLD = 0.9
_POLL_SECONDS = 1.0
logger = logging.getLogger("payments")


def _exit_on_memory_breach(rss: int) -> None:
    logger.error("MemoryError: process memory %d bytes is near the container limit", rss)
    flush_telemetry()
    # Not 0: the container platform must treat this as a crash and restart the replica.
    os._exit(137)


def _watch(dog: MemoryWatchdog) -> None:
    while True:
        dog.check()
        time.sleep(_POLL_SECONDS)


def build():
    settings = load_payments_settings(os.environ)
    switch = FaultSwitch(FAULTS)
    app, _ = create_app(settings, switch, read_admin_token(os.environ), random.Random())
    configure_telemetry(load_telemetry_settings(os.environ), app)
    process = psutil.Process()
    dog = MemoryWatchdog(
        settings.memory_limit_bytes,
        _THRESHOLD,
        lambda: process.memory_info().rss,
        _exit_on_memory_breach,
    )
    threading.Thread(target=_watch, args=(dog,), daemon=True).start()
    return app


app = build()
