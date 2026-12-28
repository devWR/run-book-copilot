import os
import sys
from collections.abc import Mapping, Sequence

from mcp_servers.serving import configure_logging, parse_args, run
from mcp_servers.telemetry.backends import ReadOnlyClient
from mcp_servers.telemetry.limits import LimitError, Limits
from mcp_servers.telemetry.server import create_server

URL_VARIABLES = {
    "prometheus": "TELEMETRY_PROMETHEUS_URL",
    "loki": "TELEMETRY_LOKI_URL",
    "tempo": "TELEMETRY_TEMPO_URL",
}


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv, prog="python -m mcp_servers.telemetry")
    env = os.environ if env is None else env
    try:
        limits = Limits.from_env(env)
    except LimitError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    missing = [name for name in URL_VARIABLES.values() if not env.get(name)]
    if missing:
        print(f"missing environment variables: {', '.join(missing)}", file=sys.stderr)
        return 2
    client = ReadOnlyClient(
        {backend: env[name] for backend, name in URL_VARIABLES.items()},  # type: ignore[misc]
        limits.backend_timeout_s,
    )
    try:
        run(create_server(client, limits), args)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
