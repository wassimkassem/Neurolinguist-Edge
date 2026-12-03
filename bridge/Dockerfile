# Build context is the repo root (see docker-compose.yml).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY bridge/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the Whisper model into the image so the first session does not download it.
ARG ASR_MODEL=small.en
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('${ASR_MODEL}', device='cpu', compute_type='int8')"

# The CHAT cleaner that built the classifier's training data (loaded by cleaner.py).
COPY classifier/scripts/preprocess_transcripts /app/classifier/scripts/preprocess_transcripts
ENV CLASSIFIER_DIR=/app/classifier

COPY bridge/*.py /app/
EXPOSE 5000
CMD ["python", "server.py"]
