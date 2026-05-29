FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY anomaly_detector.py .

ENV PROMETHEUS_URL=http://prometheus:9090 ANOMALY_PORT=9500

EXPOSE 9500
ENTRYPOINT ["python", "anomaly_detector.py"]
