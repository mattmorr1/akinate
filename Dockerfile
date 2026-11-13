# A-02 serving image. The bundle is not baked in: Cloud Run mounts gs://<bucket> at /bundles (make deploy).
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH=/app/.venv/bin:$PATH
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src src
COPY configs/serving.yaml configs/serving.yaml
RUN uv sync --frozen --no-default-groups && useradd -r -u 10001 app
USER app
CMD ["sh", "-c", "exec uvicorn --factory aki.app.server:from_env --host 0.0.0.0 --port ${PORT:-8080}"]
