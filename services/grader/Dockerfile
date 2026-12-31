# Build from the repository root: docker build -f services/grader/Dockerfile .
# The container has no Docker inside, so answers that need the code sandbox get a 503.
FROM python:3.11-slim
WORKDIR /app
COPY services/grader/requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY services/__init__.py services/
COPY services/grader services/grader
COPY contracts contracts
COPY data/split_v1 data/split_v1
RUN rm data/split_v1/test* && useradd app
USER app
ENV NLPROF_GRADER_HOST=0.0.0.0 NLPROF_GRADER_PORT=8000 PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python", "services/grader/app.py"]
