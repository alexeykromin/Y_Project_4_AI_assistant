FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-install-project

ENV PYTHONPATH=/app/src

EXPOSE 8000

CMD [\"uv\", \"run\", \"--no-sync\", \"uvicorn\", \"ai_assistant.main:app\", \"--host\", \"0.0.0.0\", \"--port\", \"8000\"]
