FROM python:3.10-slim

# ------------------------------
# Base environment configuration
# ------------------------------
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV TRANSFORMERS_CACHE=/models
ENV HF_HOME=/models
ENV TORCH_HOME=/models
ENV GIT_LFS_SKIP_SMUDGE=0

WORKDIR /app

# ---------------------------------------------------------
# Install system dependencies
# ---------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    ca-certificates \
    git \
    git-lfs \
    libsentencepiece-dev \
    libprotobuf-dev \
    protobuf-compiler \
  && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------
# Copy application code
# ---------------------------------------------------------
COPY app/ /app

# ---------------------------------------------------------
# Install Python dependencies
# ---------------------------------------------------------
RUN python -m pip install --upgrade pip \
 && python -m pip install --no-cache-dir torch torchvision torchaudio \
 && python -m pip install --no-cache-dir -r /app/requirements.txt

# ---------------------------------------------------------
# Create non-root user and model directory
# ---------------------------------------------------------
RUN useradd -m appuser || true \
 && mkdir -p /models \
 && chown -R appuser:appuser /models /app

USER appuser

# ---------------------------------------------------------
# Initialize git-lfs for THIS user
# ---------------------------------------------------------
RUN git lfs install --skip-repo

ENV PATH="/home/appuser/.local/bin:${PATH}"

VOLUME ["/models"]
EXPOSE 5100

# ---------------------------------------------------------
# Start: download models, then launch service
# ---------------------------------------------------------
CMD ["bash", "-c", "python download_models.py && gunicorn --bind 0.0.0.0:5100 translate_service:app --workers 1 --threads 4"]







