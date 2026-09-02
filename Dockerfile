# ---- builder -------------------------------------------------------------
FROM python:3.11-slim AS builder
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .

# ---- runtime -------------------------------------------------------------
# Only the installed package crosses over — no build toolchain, no source tree,
# no pip cache. The application code lives in /usr/local, so nothing on the
# import path is writable by the runtime user.
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --create-home --uid 10001 app
COPY --from=builder /install /usr/local
WORKDIR /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["uvicorn", "agentic_router.api:app", "--host", "0.0.0.0", "--port", "8000"]
