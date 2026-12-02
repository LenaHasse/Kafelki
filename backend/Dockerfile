# Intel DL Streamer: OpenVINO with CPU, GPU (iGPU) and NPU plugins, the matching GPU/NPU runtimes,
# the VA media driver for hardware decoding and the gva* GStreamer elements.
FROM intel/dlstreamer:2026.2.0-ubuntu24 AS runtime

USER root
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# The venv sees the image's own OpenVINO, NumPy and GStreamer bindings, so pip does not
# install a second OpenVINO that could clash with the one DL Streamer loads.
WORKDIR /app
COPY requirements.txt .
RUN python3 -m venv --system-site-packages "$VIRTUAL_ENV" \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY detect_vehicles.py beacon_detector.py video_app.py vehicle_reid.py diagnose.py \
     dlstreamer_pipeline.py kafelki_gva.py test_emergency_lights.py ./
COPY models/weights_openvino_model/weights.xml models/weights_openvino_model/weights.bin ./models/weights_openvino_model/
COPY models/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx ./models/vehicle-reid-0001/
RUN python -c "from detect_vehicles import download_model; download_model('nano')" \
    && chmod -R a+rX "$HF_HOME"

FROM runtime AS web
RUN pip install --no-cache-dir 'gunicorn>=23,<26'
COPY web_api.py ./
ENV HF_HUB_OFFLINE=1
# The image's own user; it is in the `video` group. Compose adds the host's `render` group for the GPU and NPU.
USER dlstreamer
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "8", "web_api:app"]

FROM runtime AS cli
RUN python -c "from detect_vehicles import download_model; download_model('medium')" \
    && chmod -R a+rX "$HF_HOME"
ENV HF_HUB_OFFLINE=1
USER dlstreamer
WORKDIR /data
ENTRYPOINT ["python", "/app/detect_vehicles.py"]
CMD ["--help"]
