FROM python:3.12-slim-bookworm AS runtime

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
COPY models/weights_openvino_model/weights.xml models/weights_openvino_model/weights.bin ./models/weights_openvino_model/
COPY models/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx ./models/vehicle-reid-0001/
RUN python -c "from detect_vehicles import download_model; download_model('nano')"

FROM runtime AS web
RUN pip install --no-cache-dir 'gunicorn>=23,<26' \
    && useradd --create-home --uid 10001 kafelki
COPY web_api.py ./
ENV HF_HUB_OFFLINE=1
USER kafelki
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "8", "web_api:app"]

FROM runtime AS cli
RUN python -c "from detect_vehicles import download_model; download_model('medium')"
ENV HF_HUB_OFFLINE=1

WORKDIR /data
ENTRYPOINT ["python", "/app/detect_vehicles.py"]
CMD ["--help"]
