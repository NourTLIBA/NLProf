# Build from the repository root: docker build -f services/rag/Dockerfile .
FROM python:3.13-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY services/rag/requirements.txt services/rag/requirements-model.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt -r /tmp/requirements-model.txt torch
COPY services/__init__.py services/request_check.py services/
COPY services/rag services/rag
ENV RAG_WORKSPACE=/data/nlprof PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "services.rag.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
