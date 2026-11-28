FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN uv pip install --system --no-cache --exclude-newer "7 days" \
    boto3 \
    "fsspec==2025.10.0" \
    "s3fs==2025.10.0" \
    "zarr>=3.0,<3.2" \
    scikit-learn \
    safetensors \
    matplotlib \
    opencv-python-headless \
    pillow

WORKDIR /workspace
COPY code/ /workspace/code/

ENTRYPOINT ["python3"]
