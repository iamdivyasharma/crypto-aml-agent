# API image: serves risk scores, SHAP reasons and agent reports from a finished pipeline run.
#   docker build -t crypto-aml-agent .
#   docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" crypto-aml-agent
# Artifacts are mounted, not baked in: the image stays small and a retrained model needs no rebuild.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CRYPTOAML_ARTIFACTS=/app/artifacts
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[llm]" \
    && useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')" || exit 1
CMD ["uvicorn", "cryptoaml.api:app", "--host", "0.0.0.0", "--port", "8000"]
