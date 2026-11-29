FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

RUN pip install --no-cache-dir uv==0.11.32

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY config ./config
# EXTRAS="--extra ml" builds the CLI image with the local-model dependencies.
ARG EXTRAS=""
RUN uv sync --frozen --no-dev ${EXTRAS}

RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000
CMD ["uvicorn", "eka.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
