# Build from the repository root: docker build -f ingestion/Dockerfile -t ingestion .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
# No dev or demo group, so RAGAS and DeepEval (default group) stay out of the image.
RUN uv sync --frozen --no-install-project --no-default-groups

COPY ingestion ./ingestion
COPY core ./core
COPY adapters ./adapters
COPY config ./config
# Baked in so a job run needs no storage mount; re-ingest means rebuilding the image.
COPY corpus/docs ./corpus/docs
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --system --no-create-home app
USER app
ENTRYPOINT ["python", "-m", "ingestion"]
