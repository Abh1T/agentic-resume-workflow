FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FLASK_HOST=0.0.0.0 \
    FLASK_PORT=8080 \
    A2A_HOST=0.0.0.0 \
    A2A_PORT=8081

RUN apt-get update && apt-get install -y --no-install-recommends \
    texlive-latex-base \
    texlive-latex-extra \
    texlive-fonts-recommended \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md* ./
COPY src ./src

RUN pip install --upgrade pip \
    && pip install --no-cache-dir ".[gcp]"

RUN groupadd --system appuser \
    && useradd --system --gid appuser --create-home appuser \
    && mkdir -p /app/data /app/artifacts \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8080 8081

CMD ["resume-agent", "serve"]
