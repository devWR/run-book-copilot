# Build from the repository root: docker build -f mcp_servers/runbook_search/Dockerfile -t mcp-runbook-search .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
# No dev or demo group: this server needs only the shared dependencies.
RUN uv sync --frozen --no-install-project --no-default-groups

COPY mcp_servers/__init__.py mcp_servers/serving.py ./mcp_servers/
COPY mcp_servers/runbook_search ./mcp_servers/runbook_search
COPY core ./core
COPY adapters ./adapters
# Settings are read from config/settings.toml relative to the working directory.
COPY config ./config
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --system --no-create-home app
USER app
EXPOSE 8000
ENTRYPOINT ["python", "-m", "mcp_servers.runbook_search"]
# Binding all interfaces is needed inside a container; the server's own default stays 127.0.0.1.
CMD ["--transport", "http", "--host", "0.0.0.0"]
