FROM python:3.13-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-model.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt -r /tmp/requirements-model.txt torch
COPY . /app/services/rag
ENV RAG_WORKSPACE=/data/nlprof PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "services.rag.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
