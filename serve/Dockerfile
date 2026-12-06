FROM python:3.12-slim

WORKDIR /app

COPY serve/requirements.in /app/requirements.in
RUN pip install --no-cache-dir -r /app/requirements.in

COPY serve /app/serve

ENV MODEL_PATH=/models/model.onnx \
    OMP_NUM_THREADS=4 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
