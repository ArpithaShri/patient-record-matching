FROM python:3.14.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/artifacts/models /app/artifacts/state /app/artifacts/evaluation \
    && chown -R appuser:appuser /app/artifacts

COPY --chown=appuser:appuser api ./api
COPY --chown=appuser:appuser blocking.py classifier.py entity_index.py features.py incremental_linker.py matcher.py normalise.py ./
COPY --chown=appuser:appuser evaluation ./evaluation
COPY --chown=appuser:appuser db ./db
COPY --chown=appuser:appuser scripts ./scripts
ARG GIT_COMMIT_SHA=
ENV GIT_COMMIT_SHA=${GIT_COMMIT_SHA}

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
