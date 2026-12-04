# Image de l'API d'inférence SmartDoc (FastAPI, puis ONNX Runtime).
# Contexte de build : le dossier api/  ->  docker build -t smartdoc-api api/

# ---------- Étape 1 : construction de l'environnement Python ----------
FROM python:3.12-slim AS builder

# uv installe exactement les versions figées dans uv.lock
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /build
COPY pyproject.toml uv.lock ./
# Dépendances de production uniquement (pas pytest ni httpx)
RUN uv sync --frozen --no-dev --no-install-project

# ---------- Étape 2 : image d'exécution minimale ----------
FROM python:3.12-slim AS runtime

# Version et commit injectés par la CI (visibles via GET /version)
ARG APP_VERSION=dev
ARG GIT_SHA=local

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_VERSION=${APP_VERSION} \
    GIT_SHA=${GIT_SHA} \
    PORT=8000

# Utilisateur non root
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home app

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
# Code de l'API (+ dossier models/ quand le fichier ONNX y sera ajouté) ; voir .dockerignore
COPY --chown=app:app . .

USER 10001:10001
EXPOSE 8000

# python:3.12-slim n'a pas curl : on interroge /health avec la bibliothèque standard
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=2)"]

CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
