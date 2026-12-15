# Stage 1: Build React 19 + Vite + Tailwind v4 frontend on Node 26 LTS
FROM node:26-slim AS web-builder
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# Stage 2: Debian 13 (OpenSSL 3.5 LTS PQC) + Python 3.15.3 + locked provider CLIs/SDKs
FROM debian:trixie-slim AS runtime
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends curl ca-certificates git openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /bin/bash boats \
    && mkdir -p /app /data \
    && chown -R boats:boats /app /data

USER boats
WORKDIR /app
ENV PATH="/home/boats/.local/bin:${PATH}"

RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && uv python install 3.15.3 \
    && uv tool install --python 3.15.3 --with keyrings.alt==5.0.2 google-colab-cli==0.8.1 \
    && uv tool install --python 3.15.3 compshare-cli==0.5.9 \
    && uv tool install --python 3.15.3 kaggle==2.2.5 \
    && uv venv --python 3.15.3 /home/boats/.local/modal-venv \
    && uv pip install --python /home/boats/.local/modal-venv/bin/python modal==1.7.0

COPY --chown=boats:boats pyproject.toml uv.lock README.md PROJECT_PLAN.md ./
COPY --chown=boats:boats src ./src
COPY --chown=boats:boats templates ./templates
COPY --chown=boats:boats --from=web-builder /build/web/dist ./web/dist

RUN uv sync --python 3.15.3 --locked --no-dev

ENV GPU_BOATS_DATA_DIR=/data
ENV GPU_BOATS_RUN_ROOT=/dev/shm/gpu-boats-run
ENV GPU_BOATS_HOST=0.0.0.0
ENV GPU_BOATS_PORT=8000
ENV GPU_BOATS_MODAL_PYTHON_BIN=/home/boats/.local/modal-venv/bin/python

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["curl", "-fsS", "http://127.0.0.1:8000/healthz"]
CMD ["/app/.venv/bin/granian", "--interface", "asgi", "--workers", "1", "--host", "0.0.0.0", "--port", "8000", "gpu_boats.app:app"]
