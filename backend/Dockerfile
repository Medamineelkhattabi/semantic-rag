FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Semantica pulls in scientific/vision wheels that need a toolchain on slim.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential curl libgomp1 libglib2.0-0 libgl1 \
 && rm -rf /var/lib/apt/lists/*

# Install the CPU build of PyTorch first: no GPU is used, and the default Linux
# wheels add several gigabytes of CUDA libraries. Its dependencies come from PyPI
# in the next step, because the PyTorch index only carries a few of them.
COPY requirements.txt constraints.txt ./
RUN pip install --upgrade pip \
 && pip install "$(grep '^torch==' constraints.txt)" --no-deps \
      --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt -c constraints.txt \
 && pip check

COPY app ./app
COPY data ./data
COPY pytest.ini .
COPY tests ./tests

RUN mkdir -p /app/cache

EXPOSE 8000

# /api/status answers from memory. /api/health also calls the model gateway, so a
# slow or missing model would mark a working container unhealthy.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
  CMD curl -fsS http://localhost:8000/api/status || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
