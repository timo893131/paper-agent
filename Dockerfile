# syntax=docker/dockerfile:1
# One image for the API and the UI; docker compose picks the command.
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir uv==0.11.32

WORKDIR /app
# Dependencies first, so code changes don't invalidate the cached layer.
COPY pyproject.toml uv.lock .python-version README.md ./
# The uv cache lives in a BuildKit cache mount, not in the image (it was ~2 GB of the layer).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra ui --no-install-project

COPY src ./src
COPY ui ./ui
# Committed evaluation results: the UI's Evaluation and Traces pages read them.
COPY results ./results
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra ui

# /data holds downloaded PDFs and the Hugging Face model cache (a named volume in compose,
# so models are downloaded once, not on every container start).
ENV DATA_DIR=/data \
    HF_HOME=/data/hf
RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown app:app /data
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "paperrag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
