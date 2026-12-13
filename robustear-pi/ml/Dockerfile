# Laufzeit-Image: Live-Erkennung, MQTT->Influx-Bridge, SenseHat, Aufnahme, Evaluation
FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY robustear ./robustear
ENV DATA_DIR=/data MODELS_DIR=/models RESULTS_DIR=/results
CMD ["python", "-m", "robustear.live"]
