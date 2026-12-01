FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY detect_vehicles.py beacon_detector.py video_app.py vehicle_reid.py ./
RUN python -c "from detect_vehicles import download_model; download_model('nano'); download_model('medium')"
ENV HF_HUB_OFFLINE=1

WORKDIR /data
ENTRYPOINT ["python", "/app/detect_vehicles.py"]
CMD ["--help"]
