FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ENV APP_MODULE=app.main:app

WORKDIR /srv

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt docker/constraints.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt \
    mlflow pandas scikit-learn numpy joblib -c constraints.txt

COPY app/ app/
COPY prompts/ prompts/
COPY src/ src/
COPY params.yaml .

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fs http://localhost:5000/health || exit 1

# 1 worker + threads: prometheus_client metrics are per-process
CMD ["sh", "-c", "gunicorn -b 0.0.0.0:5000 -w 1 --threads 8 --timeout 120 ${APP_MODULE}"]