# Build from the repository root: docker build -f mcp_servers/telemetry/Dockerfile -t mcp-telemetry .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
# No dev or demo group, but the full runtime dependency set is installed (see D46).
RUN uv sync --frozen --no-install-project --no-default-groups

COPY mcp_servers/__init__.py mcp_servers/serving.py ./mcp_servers/
COPY mcp_servers/telemetry ./mcp_servers/telemetry
COPY core/__init__.py core/redact.py core/tracing.py ./core/
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --system --no-create-home app
USER app
EXPOSE 8000
ENTRYPOINT ["python", "-m", "mcp_servers.telemetry"]
# Binding all interfaces is needed inside a container; the server's own default stays 127.0.0.1.
CMD ["--transport", "http", "--host", "0.0.0.0"]
