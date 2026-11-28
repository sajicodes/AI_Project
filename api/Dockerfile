# CampusAsk RAG API — deploy on Railway / Render / Fly
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only PyTorch first: Railway/Render have no GPU, and the default Linux
# wheel pulls ~2.5 GB of CUDA libraries. requirements.txt then sees torch
# already satisfied and keeps this build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model and the re-ranker into the image so the first
# request doesn't download ~180 MB from Hugging Face. Keep these names in sync
# with EMBEDDING_MODEL / RERANK_MODEL in src/config.py.
ENV HF_HOME=/app/.hf-cache
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY src ./src
COPY api ./api
COPY indexes ./indexes
COPY data ./data
COPY assets ./assets

ENV PYTHONUNBUFFERED=1
ENV PORT=8000

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
