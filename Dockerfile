# Stage 1: Build React 19 + Vite + Tailwind v4 frontend on Node 26 LTS
FROM node:26-slim AS web-builder
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# Stage 2: Debian 13 (OpenSSL 3.5 LTS PQC) + Python 3.15.3 + google-colab-cli 0.8.1
FROM debian:trixie-slim AS runtime
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends curl ca-certificates git openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /bin/bash casa \
    && mkdir -p /app /data \
    && chown -R casa:casa /app /data

USER casa
WORKDIR /app
ENV PATH="/home/casa/.local/bin:${PATH}"

RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && uv python install 3.15.3 \
    && uv tool install --python 3.15.3 --with keyrings.alt==5.0.2 google-colab-cli==0.8.1

COPY --chown=casa:casa pyproject.toml uv.lock README.md PROJECT_PLAN.md ./
COPY --chown=casa:casa src ./src
COPY --chown=casa:casa templates ./templates
COPY --chown=casa:casa --from=web-builder /build/web/dist ./web/dist

RUN uv sync --python 3.15.3 --locked --no-dev

ENV COLAB_CASA_DATA_DIR=/data
ENV COLAB_CASA_RUN_ROOT=/dev/shm/colab-casa-run
ENV COLAB_CASA_HOST=0.0.0.0
ENV COLAB_CASA_PORT=8000

EXPOSE 8000
CMD ["uv", "run", "granian", "--interface", "asgi", "--workers", "1", "--host", "0.0.0.0", "--port", "8000", "colab_casa.app:app"]
