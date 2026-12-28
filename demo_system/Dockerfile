# Build from the repository root: docker compose does this through `context: ..`.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
# The copilot's own packages are not installed; only the demo group and the shared dependencies.
RUN uv sync --frozen --no-install-project --no-default-groups --group demo

COPY demo_system ./demo_system
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --system --no-create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "demo_system.orders.main:app", "--host", "0.0.0.0", "--port", "8000"]
