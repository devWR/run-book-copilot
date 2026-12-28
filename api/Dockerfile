# Build from the repository root: docker build -f api/Dockerfile -t api .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
# No dev or demo group, so RAGAS and DeepEval (default group) stay out of the image.
RUN uv sync --frozen --no-install-project --no-default-groups

COPY api ./api
COPY core ./core
COPY adapters ./adapters
COPY rag ./rag
# Settings are read from config/settings.toml relative to the working directory.
COPY config ./config
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --system --no-create-home app
USER app
EXPOSE 8000
# Binding all interfaces is needed inside a container.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
