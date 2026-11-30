FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only torch keeps the image a few GB smaller than the default CUDA wheel.
COPY requirements.txt .
RUN grep -v '^torch==' requirements.txt > requirements-docker.txt \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-docker.txt

COPY src ./src
COPY frontend ./frontend

# Uploaded documents, the Chroma index and the downloaded embedding/reranker
# models live in volumes so they survive container rebuilds.
RUN useradd --create-home app && mkdir -p data vector_store && chown -R app:app /app
USER app
VOLUME ["/app/data", "/app/vector_store", "/home/app/.cache/huggingface"]

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
