FROM docker.io/library/python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    DATA_DIR=/data \
    RESULTS_DIR=/results \
    DB_DIR=/db \
    DB_URL=http://db:8000 \
    MILVUS_URI=http://localhost:19530

RUN pip install --no-cache-dir uv==0.11.25

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY scripts/ /app/scripts/

RUN printf '#!/bin/sh\nexec python /app/scripts/db.py "$@"\n' > /usr/local/bin/db \
 && chmod +x /usr/local/bin/db

ENTRYPOINT []
CMD ["db", "--help"]
