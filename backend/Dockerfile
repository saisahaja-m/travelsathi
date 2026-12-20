FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
WORKDIR /app

# CPU-only PyTorch (the default PyPI wheel bundles CUDA and is ~2 GB larger; this host has no GPU).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Build the FAISS index AT IMAGE BUILD TIME with the real embedding model. This also downloads and bakes the
# model into the image (HF_HOME), so a cold start never waits on a download and no index has to be committed.
RUN python -m scripts.build_index

# Render injects $PORT; default for local runs.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
