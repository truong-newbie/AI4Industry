ARG BASE_IMAGE=vllm/vllm-openai:v0.6.6.post1
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    DO_NOT_TRACK=1 \
    TOKENIZERS_PARALLELISM=false \
    AI4I_DATA_DIR=/app/data \
    AI4I_MODEL_DIR=/app/models \
    MODEL_PROFILE=16gb_safe

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip3 install --no-cache-dir -r /app/requirements.txt

# Heavy static layers first so app code changes rebuild in < 2 minutes
COPY models/ /app/models/
COPY index/ /app/index/
COPY data/ /app/data/
COPY cards/ /app/cards/

COPY pyproject.toml config.yaml run_inference.py ui_app.py entrypoint.sh /app/
COPY agent/ /app/agent/
COPY scripts/ /app/scripts/

RUN pip3 install --no-cache-dir --no-deps --no-build-isolation -e /app && \
    chmod +x /app/entrypoint.sh && \
    useradd -m -u 10001 ai4i && \
    chown -R ai4i:ai4i /app

USER ai4i
EXPOSE 8080

ENTRYPOINT ["./entrypoint.sh"]
CMD ["python3", "run_inference.py", "--mode", "api", "--host", "0.0.0.0", "--port", "8080"]
