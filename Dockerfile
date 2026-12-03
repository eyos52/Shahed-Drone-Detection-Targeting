FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    USE_SLURM=0

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-hosting.txt ./
COPY dashboard/requirements.txt ./dashboard/requirements.txt
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-hosting.txt

COPY dashboard/ ./dashboard/
COPY models/shahed_n_fall26/weights/shahed_n_fall26.pt ./models/shahed_n_fall26/weights/shahed_n_fall26.pt

CMD ["sh", "-c", "exec gunicorn --chdir dashboard server:app --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 2 --timeout 300 --access-logfile - --error-logfile -"]
