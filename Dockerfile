# Build and runtime use the same immutable, multi-platform Python base.
# This line alone sets the exact Python release: the test workflow reads it, so a
# Dependabot update of the base image needs no other change.
FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS base


# ----- Build stage -----------------------------------------------------------
FROM base AS builder

# uv is only needed to install the lock; it is not copied into the runtime.
# Install the uv locked in the `uv` dependency group, as CI does, and let pip
# verify the wheel against the hashes recorded in uv.lock.
COPY uv.lock scripts/uv_requirement.py /tmp/uv/
RUN python /tmp/uv/uv_requirement.py /tmp/uv/uv.lock > /tmp/uv/requirement.txt \
    && python -m pip install --no-cache-dir --disable-pip-version-check \
        --root-user-action=ignore --require-hashes --no-deps --only-binary=:all: \
        -r /tmp/uv/requirement.txt \
    && rm -r /tmp/uv

# Use the base image's Python, install into an isolated virtual environment,
# copy files instead of hard-linking from the uv cache, and precompile
# bytecode because the runtime user cannot write to /opt/venv.
ENV UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /build

COPY pyproject.toml uv.lock README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src ./src

# Install exactly the locked runtime dependencies (no development groups or
# optional extras) and the application itself as a regular, non-editable package.
RUN uv sync --locked --no-default-groups --no-editable


# ----- Runtime stage ---------------------------------------------------------
FROM base AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Create an unprivileged user for running the application.
RUN useradd --create-home --uid 10001 appuser

# Copy only the installed application and its dependencies.
COPY --from=builder /opt/venv /opt/venv

# Copy only files actually needed at runtime.
COPY streamlit_app.py ./
COPY .streamlit ./.streamlit

# Streamlit's wheel has no licence file, but its licence must accompany copies.
COPY licenses ./licenses

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1

ENTRYPOINT ["python", "-m", "streamlit", "run", "streamlit_app.py", \
            "--server.address=0.0.0.0", "--server.port=8501"]
