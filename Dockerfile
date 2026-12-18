# syntax=docker/dockerfile:1
#
# GraphRAG Paper Explorer. See README ("Running with Docker"); compose.yaml is the normal way to run it.
#
# Build args:
#   TORCH=cpu (default)  torch 2.15.0+cpu from the PyTorch CPU index, no CUDA runtime (image 2.3 GB unpacked,
#                        0.65 GB to download, against 6.9 GB / 3.4 GB for cuda)
#   TORCH=cuda           torch exactly as in requirements/lock-linux.txt (PyPI wheel with the CUDA 13 runtime);
#                        needs the NVIDIA Container Toolkit on the host, see compose.gpu.yaml
#   APP_UID / APP_GID    uid/gid of the non-root user (default 1000): match the owner of ./data and ./.env on the
#                        host, so files the container writes stay yours and .env (mode 600) stays readable
#
# Targets: runtime (default, the app) and dev (runtime + pytest + chromium + node, runs the whole test suite).

# python:3.14.10-slim-trixie, pinned by digest (multi-arch index); the same Python as requirements/lock-linux.txt
ARG PYTHON_IMAGE=python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604


FROM ${PYTHON_IMAGE} AS runtime

ARG TORCH=cpu
ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HF_HOME=/home/app/.cache/huggingface \
    SERVER_HOST=0.0.0.0 \
    SERVER_PORT=8000 \
    SERVER_OPEN_BROWSER=0

RUN groupadd --gid "${APP_GID}" app \
 && useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /usr/sbin/nologin app

# The exact versions the test suite passed with. --no-deps installs the lock and nothing else; pip check then
# confirms it is complete. For cpu, torch comes from the CPU index (same version as the lock) and the CUDA-only
# packages (triton, nvidia-*, cuda-*) are left out.
COPY requirements/lock-linux.txt /tmp/lock-linux.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    set -eu; \
    case "${TORCH}" in \
      cpu) \
        torch_version="$(sed -n 's/^torch==//p' /tmp/lock-linux.txt)"; \
        test -n "${torch_version}"; \
        pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==${torch_version}+cpu"; \
        grep -Ev '^(torch==|triton==|nvidia-|cuda-)' /tmp/lock-linux.txt > /tmp/lock.txt ;; \
      cuda) \
        cp /tmp/lock-linux.txt /tmp/lock.txt ;; \
      *) \
        echo "TORCH must be cpu or cuda (got: ${TORCH})" >&2; exit 1 ;; \
    esac; \
    pip install --no-deps -r /tmp/lock.txt; \
    pip check; \
    rm -f /tmp/lock-linux.txt /tmp/lock.txt

WORKDIR /app

# Code only (.dockerignore is an allow-list: no .env, data/, backups/, docs/, .git or .venv). Owned by root, so the
# app cannot change its own code. The writable places are the ones compose mounts: data/, backups/, eval/ and the
# model cache; they exist here too, owned by the app user, so a fresh named volume on the cache starts writable.
COPY . .
RUN mkdir -p data/raw data/processed backups "${HF_HOME}" \
 && chown -R app:app data backups eval /home/app/.cache

USER app

EXPOSE 8000

# GET / is served from memory once the engine is loaded; torch + bge-m3 take up to a few minutes on a slow CPU.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --start-interval=5s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/' % os.environ.get('SERVER_PORT', '8000'), timeout=4)"]

CMD ["python", "server.py"]


FROM runtime AS dev

USER root
# chromium: tests/test_frontend_browser.py; nodejs: the XSS test that runs renderMarkdown (tests/test_frontend.py)
RUN apt-get update \
 && apt-get install -y --no-install-recommends chromium nodejs \
 && rm -rf /var/lib/apt/lists/*
# pytest and its own dependencies at the versions of the local venv (httpx, packaging, Pygments are in the lock)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps pytest==9.2.0 pluggy==1.7.0 iniconfig==2.3.1 \
 && pip check
ENV CHROME_PATH=/usr/bin/chromium
USER app

CMD ["python", "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]
