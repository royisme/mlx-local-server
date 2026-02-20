# GCP T4 GPU build
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

# System deps: ffmpeg for MP3 encoding
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps before copying source (better layer caching)
COPY pyproject.toml .
RUN pip install --no-cache-dir -e "." && \
    pip install --no-cache-dir "uvicorn[standard]>=0.27"

# Copy source
COPY . .

# HuggingFace model cache (mount a volume here in production)
ENV VOICESERVER_CACHE_DIR=/cache/models
VOLUME ["/cache"]

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
