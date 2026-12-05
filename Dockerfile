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
RUN uv sync --frozen --no-dev --extra ui --no-install-project

COPY src ./src
COPY ui ./ui
RUN uv sync --frozen --no-dev --extra ui

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "paperrag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
