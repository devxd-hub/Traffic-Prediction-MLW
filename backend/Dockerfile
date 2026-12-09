# Build context: repository root (.)
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ROADGUARD_ENV=production \
    ROADGUARD_HOST=0.0.0.0 \
    ROADGUARD_PORT=8000

WORKDIR /app

# Install minimal runtime tools (libpq for psycopg2, libgomp1 for XGBoost/ONNX/scikit-learn, curl for HEALTHCHECK)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Non-root service user
RUN groupadd --system roadguard && useradd --system --gid roadguard --create-home roadguard

# Install Python dependencies from pyproject.toml first for layer caching
COPY pyproject.toml README.md ./
RUN python -m pip install --upgrade pip && pip install .

# Copy backend, training inference helpers (read-only inference helpers used by tools/scenarios), alembic & configs
COPY backend/ ./backend/
COPY training/__init__.py ./training/__init__.py
COPY training/ml_runner.py ./training/ml_runner.py
COPY main.py ./main.py

# Ensure writable mount points exist for mounted volumes without baking secrets or large artifacts into layers
RUN mkdir -p /app/models /app/datasets/processed /app/data/knowledge /app/backups \
    && chown -R roadguard:roadguard /app

USER roadguard
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/v1/health || exit 1

CMD ["sh", "-c", "alembic -c backend/alembic.ini upgrade head && uvicorn backend.app.main:app --host 0.0.0.0 --port 8000"]
