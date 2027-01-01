# Build from the repository root: docker build -f services/moe/Dockerfile .
# Runs on a CPU with a small model. For the 4B model use a machine with a GPU.
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir "transformers==4.57.6" "accelerate==1.16.0" "peft==0.22.0" \
    "fastapi>=0.115" "uvicorn>=0.30" "jsonschema>=4.26.0" "referencing>=0.35" "PyYAML==6.0.3" "numpy>=1.26"
COPY services/__init__.py services/request_check.py services/
COPY services/moe services/moe
COPY contracts contracts
ENV HF_HOME=/models PYTHONUNBUFFERED=1
VOLUME /models
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=60 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "services.moe.app:app", "--host", "0.0.0.0", "--port", "8000"]
