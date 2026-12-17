# Hugging Face Space (Docker SDK, CPU Basic) for the TrialMatch-RAG live demo.
# Built by scripts/deploy_space.py, which copies src/, prompts/, frontend/ and
# this folder into the Space repo. Data (trials.db + both indexes, ~4.7 GB) is
# NOT in the image: start.sh downloads it from a HF dataset at boot.
FROM python:3.12-slim

# pyserini's BM25 runs on Lucene, which needs a JVM.
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-21-jdk-headless \
    && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONPATH=/home/user/app \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only torch first (the project lock pins a CUDA build, several GB of
# NVIDIA wheels this CPU host can't use), then everything else.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user src/ src/
COPY --chown=user prompts/ prompts/
COPY --chown=user frontend/ frontend/
COPY --chown=user start.sh .

ENV DEMO_FRONTEND_DIR=frontend
EXPOSE 7860
CMD ["bash", "start.sh"]
