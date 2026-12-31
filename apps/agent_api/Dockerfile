FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.15
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY weavefe_api ./weavefe_api
COPY migrations ./migrations
COPY alembic.ini ./
RUN groupadd --system api && useradd --system --gid api --home-dir /app api
USER api
EXPOSE 8000
CMD ["/app/.venv/bin/python", "-m", "uvicorn", "weavefe_api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
