# ── Stage 1: build ────────────────────────────────────────────────────────────
# Uses the official uv image so we can leverage uv's fast resolver & installer.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app

# Let uv write compiled bytecode and use copy mode (avoids hardlink issues
# when the cache and target are on different filesystems in CI).
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install dependencies before copying source so this layer is cached as long
# as pyproject.toml / uv.lock don't change.
RUN --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --group server

# Copy source and install the project itself.
COPY s2s/        ./s2s/
COPY s2s_server/ ./s2s_server/
COPY pyproject.toml uv.lock ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --group server

# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.12-slim-bookworm AS runtime

WORKDIR /app

# Copy the venv and source from the builder.
COPY --from=builder /app/.venv      ./.venv
COPY --from=builder /app/s2s        ./s2s
COPY --from=builder /app/s2s_server ./s2s_server

# Put the venv on PATH; tell Python where to find our packages.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# Liveness probe: curl is present in the slim image.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c \
        "import urllib.request, os; \
         urllib.request.urlopen('http://localhost:' + os.getenv('S2S_PORT','8000') + '/health')" \
    || exit 1

# Default: single worker, config from environment variables.
# Override S2S_* env vars at runtime (see .env.example).
CMD ["s2s-server"]
