import os

import httpx

from demo_system.common.faults import FaultSwitch, read_admin_token
from demo_system.common.telemetry import configure_telemetry, load_telemetry_settings
from demo_system.frontend.app import FAULTS, create_app
from demo_system.frontend.settings import load_frontend_settings


def build():
    settings = load_frontend_settings(os.environ)
    orders = httpx.Client(base_url=settings.orders_url)
    app = create_app(settings, FaultSwitch(FAULTS), read_admin_token(os.environ), orders)
    configure_telemetry(load_telemetry_settings(os.environ), app)
    return app


app = build()
