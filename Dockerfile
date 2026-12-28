FROM python:3.11-slim AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python -m venv /app/.venv && /app/.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
ENV PATH="/app/.venv/bin:$PATH"

FROM base AS final

# Non-root user for security
RUN useradd -m -u 1000 knight
USER knight

WORKDIR /home/knight/app

COPY --chown=knight:knight . .

RUN mkdir -p workspaces memory/skills memory/sessions memory/patterns

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
