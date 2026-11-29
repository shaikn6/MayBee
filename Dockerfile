FROM node:22-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    MAYBEE_DATA_DIR=/data \
    MAYBEE_ENV=prod \
    MAYBEE_STATIC_DIR=/app/static

COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN --mount=type=bind,source=backend/app/models/intent_head.json,target=/app/app/models/intent_head.json \
    --mount=type=bind,source=backend/ml/prefetch_embeddings.py,target=/app/ml/prefetch_embeddings.py \
    python /app/ml/prefetch_embeddings.py
ENV HF_HUB_OFFLINE=1

COPY backend/app ./app

COPY --from=frontend /build/dist ./static
RUN groupadd --gid 10001 maybee \
    && useradd --uid 10001 --gid 10001 --no-create-home maybee \
    && install -d -o maybee -g maybee /data
USER 10001:10001
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/readyz', timeout=3).close()"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
