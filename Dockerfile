FROM python:3.10-slim

ARG INSTALL_YOLO=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    LOST_FOUND_DB_PATH=/app/data/lost_items.sqlite3 \
    LOST_FOUND_UPLOAD_DIR=/app/storage/uploads \
    PORT=8000

WORKDIR /app

RUN addgroup --system app && adduser --system --ingroup app app

RUN if [ "$INSTALL_YOLO" = "1" ]; then \
        apt-get update \
        && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
        && rm -rf /var/lib/apt/lists/*; \
    fi

COPY requirements.txt requirements-yolo.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && if [ "$INSTALL_YOLO" = "1" ]; then pip install --no-cache-dir -r requirements-yolo.txt; fi

COPY . .
RUN mkdir -p /app/data /app/storage/uploads \
    && chown -R app:app /app/data /app/storage

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/readyz', timeout=3)"

CMD ["sh", "-c", "uvicorn src.web:app --host 0.0.0.0 --port ${PORT:-8000}"]
