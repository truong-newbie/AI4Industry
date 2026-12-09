ARG BASE_IMAGE=vllm/vllm-openai:v0.8.5
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    DO_NOT_TRACK=1 \
    TOKENIZERS_PARALLELISM=false \
    USE_TF=0 \
    USE_FLAX=0 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    AI4I_DATA_DIR=/app/data \
    AI4I_MODEL_DIR=/app/models \
    MODEL_PROFILE=16gb_safe

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN python3 -c "import importlib.metadata as m, pathlib; installed = {d.metadata['Name'].lower(): d.version for d in m.distributions() if d.metadata and d.metadata.get('Name')}; lines = [f'{p}=={installed[p]}' for p in ('torch', 'transformers', 'vllm') if p in installed]; pathlib.Path('/tmp/base-constraints.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))" && \
    pip3 install --no-cache-dir -c /tmp/base-constraints.txt -r /app/requirements.txt && \
    useradd -m -u 10001 ai4i

# Heavy static layers first so app code changes rebuild in < 2 minutes
COPY --chown=ai4i:ai4i models/ /app/models/
COPY --chown=ai4i:ai4i index/ /app/index/
COPY --chown=ai4i:ai4i data/ /app/data/
COPY --chown=ai4i:ai4i cards/ /app/cards/

COPY --chown=ai4i:ai4i pyproject.toml config.yaml run_inference.py ui_app.py entrypoint.sh /app/
COPY --chown=ai4i:ai4i agent/ /app/agent/
COPY --chown=ai4i:ai4i scripts/ /app/scripts/

RUN pip3 install --no-cache-dir --no-deps --no-build-isolation -e /app && \
    chmod +x /app/entrypoint.sh

USER ai4i
EXPOSE 8080

ENTRYPOINT ["./entrypoint.sh"]
CMD ["python3", "run_inference.py", "--mode", "api", "--host", "0.0.0.0", "--port", "8080"]
