# ---- builder ----
FROM python:3.11-slim AS builder
ENV POETRY_VERSION=2.4.1 POETRY_VIRTUALENVS_IN_PROJECT=true
RUN pip install --no-cache-dir "poetry==2.4.1"
WORKDIR /app
COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root

# ---- runtime ----
FROM python:3.11-slim AS runtime
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"
COPY src ./src
ENV PYTHONPATH=/app/src
COPY scripts ./scripts
COPY configs ./configs
COPY params.yaml dvc.yaml ./
CMD ["python", "scripts/train.py"]
