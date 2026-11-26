# Two images from one file.
#
#   pipeline  full requirements; runs the tests, or any pipeline stage with data mounted
#   serve     the API with one trained model track (the default target)
#
# Serve image (run `make all` and `make bundle` first so dist/models exists):
#   docker build -t student-support .
#   docker run -p 8000:8000 student-support
#   docker build --build-arg MODEL_TRACK=science -t student-support:science .
#
# Pipeline image:
#   docker build --target pipeline -t student-support-pipeline .
#   docker run --rm student-support-pipeline                      # 15 tests
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" -v "$PWD/reports:/app/reports" \
#       student-support-pipeline python -m src.models.train --config configs/config.yaml

ARG PYTHON_IMAGE=python:3.13-slim

# ---------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS pipeline
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 MPLBACKEND=Agg
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install -r requirements.txt
COPY configs configs
COPY src src
COPY tests tests
CMD ["python", "-m", "pytest", "-q"]

# ---------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS serve
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# Dependencies first, so code changes do not reinstall them
COPY requirements-serve.txt .
RUN python -m pip install -r requirements-serve.txt

COPY configs configs
COPY src src
COPY dist/models models

# maths (default), common (2025-ready, shared questions only) or science
ARG MODEL_TRACK=maths
ENV MODELS_DIR=/app/models/${MODEL_TRACK} PORT=8000 WORKERS=1

# Run as an unprivileged user; the app only reads files
USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=4)"

# sh -c so that PORT and WORKERS can be changed at run time (AWS services set PORT)
CMD ["sh", "-c", "exec uvicorn src.serve.app:app --host 0.0.0.0 --port ${PORT} --workers ${WORKERS}"]
