FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 PRISM_ARTIFACT_DIR=/artifacts
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 prism
COPY serving/ serving/
COPY prism.py phase2.py phase3.py phase4.py .
USER prism
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn","serving.api:app","--host","0.0.0.0","--port","8000","--no-access-log"]
