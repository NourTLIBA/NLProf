# Build from the repository root: docker build -f services/frontend/Dockerfile .
FROM python:3.11-slim
WORKDIR /app
COPY services/frontend/requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY services/__init__.py services/
COPY services/frontend services/frontend
COPY .streamlit .streamlit
COPY data/split_v1 data/split_v1
COPY data/qa/quizzes_fall2025.jsonl data/qa/
COPY data/rubrics/quizzes_fall2025.jsonl data/rubrics/
# The frozen test questions have no place on the website.
RUN rm data/split_v1/test* && useradd app && mkdir /store && chown app /store
USER app
ENV NLPROF_GRADEBOOK=/store/gradebook.db PYTHONUNBUFFERED=1
VOLUME /store
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "services/frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
