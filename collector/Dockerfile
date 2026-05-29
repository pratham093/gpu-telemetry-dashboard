FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY gpu_collector.py .

ENV GPU_BACKEND=simulate GPU_METRICS_PORT=9400

EXPOSE 9400
ENTRYPOINT ["python", "gpu_collector.py"]
