FROM pytorch/pytorch:2.5.1-cuda12.4-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    PAPIFY_HOST=0.0.0.0 \
    PAPIFY_PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY papify ./papify
COPY app.py api.py cli.py ./

RUN pip install --no-cache-dir -e ".[ui,api]"

EXPOSE 7860 8000

CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "7860"]
